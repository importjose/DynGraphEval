"""
TGATModel: wrapper around the TPNet TGAT implementing the DynGraphEval BaseModel interface.

TGAT (Temporal Graph Attention Network) has NO memory bank — node state is not
carried between edges. Each query attends over the K most recent neighbors using
a TRAINABLE time encoder (Fourier features with learnable weights), so it can
learn that recent neighbors matter more than distant ones.

Differences from GraphMixerModel:
  - TimeEncoder is trainable (parameter_requires_grad=True)
  - Aggregation uses MultiHeadAttention instead of MLP-Mixer
  - Needs num_heads parameter

Differences from TPNetTGN:
  - warmup() only builds NeighborSampler; no memory replay needed
  - evaluate() has no memory-update step after each batch
  - compute_src_dst_node_temporal_embeddings() has no edges_are_positive / edge_ids args
"""

import os
import time
import numpy as np
import torch
from tqdm import tqdm
from torch_geometric.data import TemporalData

from src.TGB_TPNet.utils.tgat_scoring import joint_embeddings, scoring_mode
from ..base import BaseModel
from ..tgn.tpnet_components import NeighborSampler, LinkPredictor
from .tgat_components import TGAT


class TGATModel(BaseModel):
    """
    Wrapper for the TPNet-style TGAT implementing the DynGraphEval BaseModel interface.

    Parameters
    ----------
    checkpoint_path : str      path to .pkl checkpoint from TPNet training
    num_nodes       : int      total number of nodes (0-indexed in PyG; +1 for 1-indexed format)
    msg_dim         : int      edge feature dimension
    train_data      : TemporalData
    val_data        : TemporalData
    test_data       : TemporalData
    device          : torch.device
    output_dim      : int      node embedding dimension (default 100)
    time_feat_dim   : int      time encoding dimension (default 100)
    num_layers      : int      attention layers (default 2)
    num_heads       : int      attention heads per layer (default 2)
    num_neighbors   : int      temporal neighbors per node (default 20)
    batch_size      : int      edges per evaluation batch (default 20)
    dropout         : float    dropout rate (default 0.1)
    """

    def __init__(
        self,
        checkpoint_path: str,
        num_nodes: int,
        msg_dim: int,
        train_data: TemporalData,
        val_data: TemporalData,
        test_data: TemporalData,
        device: torch.device,
        output_dim: int = 100,
        time_feat_dim: int = 100,
        num_layers: int = 2,
        num_heads: int = 2,
        num_neighbors: int = 20,
        batch_size: int = 20,
        dropout: float = 0.1,
    ):
        self.device        = device
        self.batch_size    = batch_size
        self.num_neighbors = num_neighbors
        self.ckpt_path     = checkpoint_path
        self.score_cache = None
        self.scoring_mode = scoring_mode()
        self.reuse_source = True

        self.train_data = train_data
        self.val_data   = val_data
        self.test_data  = test_data

        num_train = train_data.num_events
        num_val   = val_data.num_events
        num_test  = test_data.num_events
        num_edges = num_train + num_val + num_test

        # ── Edge features: 1-indexed, index 0 = zero padding ──────────────────
        all_msgs = torch.cat([train_data.msg, val_data.msg, test_data.msg], dim=0).numpy()
        edge_raw_features = np.zeros((num_edges + 1, msg_dim), dtype=np.float32)
        edge_raw_features[1:] = all_msgs

        # ── Node features: tgbl-wiki has none → zeros ──────────────────────────
        node_raw_features = np.zeros((num_nodes + 1, 1), dtype=np.float32)

        # ── 1-indexed edge ID ranges per split ────────────────────────────────
        self._train_eids = np.arange(1,                       num_train + 1)
        self._val_eids   = np.arange(num_train + 1,           num_train + num_val + 1)
        self._test_eids  = np.arange(num_train + num_val + 1, num_edges + 1)

        # ── Build initial NeighborSampler (train only; replaced in warmup) ─────
        init_sampler = self._build_neighbor_sampler(
            [train_data], [self._train_eids], num_nodes
        )

        # ── Model components ───────────────────────────────────────────────────
        self.backbone = TGAT(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=init_sampler,
            time_feat_dim=time_feat_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            device=str(device),
        ).to(device)

        self.link_predictor = LinkPredictor(
            input_dim=output_dim,
            hidden_dim=output_dim,
        ).to(device)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _build_neighbor_sampler(self, tdata_list, eid_list, num_nodes):
        if os.environ.get("TGAT_RECENT_INDEX") == "1":
            from src.TGB_TPNet.utils.recent_index import RecentIndex
            return RecentIndex(
                np.concatenate([d.src.numpy() for d in tdata_list]) + 1,
                np.concatenate([d.dst.numpy() for d in tdata_list]) + 1,
                np.concatenate(eid_list), np.concatenate([d.t.numpy() for d in tdata_list]),
                size=num_nodes + 1)
        adj_list = [[] for _ in range(num_nodes + 1)]
        for tdata, eids in zip(tdata_list, eid_list):
            srcs  = tdata.src.numpy() + 1
            dsts  = tdata.dst.numpy() + 1
            times = tdata.t.numpy().astype(np.float64)
            for src, dst, eid, t in zip(srcs, dsts, eids, times):
                adj_list[src].append((dst, int(eid), t))
                adj_list[dst].append((src, int(eid), t))
        return NeighborSampler(adj_list=adj_list, sample_neighbor_strategy="recent", seed=0)

    def _to_numpy(self, tdata, eids):
        return (
            tdata.src.numpy() + 1,
            tdata.dst.numpy() + 1,
            tdata.t.numpy().astype(np.float64),
            eids,
        )

    # ── BaseModel interface ───────────────────────────────────────────────────

    def load_checkpoint(self, path: str = None) -> None:
        path = path or self.ckpt_path
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        # TPNet saves {'model': state_dict, 'args': ..., 'message': ...}
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        backbone_sd = {k[2:]: v for k, v in state_dict.items() if k.startswith("0.")}
        lp_sd       = {k[2:]: v for k, v in state_dict.items() if k.startswith("1.")}

        self.backbone.load_state_dict(backbone_sd)
        self.link_predictor.load_state_dict(lp_sd)

    def warmup(self, train_data=None, val_data=None) -> None:
        """
        Build the full NeighborSampler over train+val+test.

        TGAT has no memory bank so no replay is needed — just ensure the
        neighbor sampler has access to the complete temporal graph so
        historical neighbor queries during test evaluation are accurate.
        """
        num_nodes = self.backbone.node_raw_features.shape[0] - 1

        full_sampler = self._build_neighbor_sampler(
            [self.train_data, self.val_data, self.test_data],
            [self._train_eids, self._val_eids, self._test_eids],
            num_nodes,
        )
        self.backbone.set_neighbor_sampler(full_sampler)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate(
        self, eval_data: TemporalData, neg_sampler, split_mode: str, evaluator
    ) -> float:
        """
        Evaluate on eval_data and return mean MRR.

        TGAT has no memory so there is no memory-update step after each
        batch — we simply score every (positive, negatives) tuple independently.
        """
        self.backbone.eval()
        self.link_predictor.eval()

        srcs, dsts, times, _ = self._to_numpy(eval_data, self._test_eids)
        n         = len(srcs)
        perf_list = []
        n_batches = (n + self.batch_size - 1) // self.batch_size
        t0        = time.time()

        pbar = tqdm(
            range(0, n, self.batch_size),
            total=n_batches,
            desc="  scoring",
            ncols=100,
            unit="batch",
        )

        for start in pbar:
            end = min(start + self.batch_size, n)

            batch_src   = srcs[start:end]
            batch_dst   = dsts[start:end]
            batch_times = times[start:end]

            pos_src_torch = eval_data.src[start:end]
            pos_dst_torch = eval_data.dst[start:end]
            pos_t_torch   = eval_data.t[start:end]

            neg_batch_list = neg_sampler.query_batch(
                pos_src_torch, pos_dst_torch, pos_t_torch, split_mode=split_mode
            )

            for idx, neg_batch in enumerate(neg_batch_list):
                neg_dsts = np.array([int(d) + 1 for d in neg_batch], dtype=np.int64)
                if len(neg_dsts) == 0:
                    continue

                cache = self.score_cache
                if cache is not None:
                    key = cache.key(batch_src[idx], batch_dst[idx], batch_times[idx], neg_dsts)
                    saved = cache.get(key, len(neg_dsts))
                else:
                    saved = None
                if saved is not None:
                    pos_score, neg_scores = saved
                else:
                    pos_score, neg_scores = self._score_query(
                        batch_src[idx], batch_dst[idx], batch_times[idx], neg_dsts)
                    if cache is not None:
                        cache.put(key, pos_score, neg_scores)

                input_dict = {
                    "y_pred_pos":  np.array([pos_score]),
                    "y_pred_neg":  neg_scores,
                    "eval_metric": ["mrr"],
                }
                perf_list.append(evaluator.eval(input_dict)["mrr"])

            if self.score_cache is not None:
                self.score_cache.flush()
            running_mrr = float(np.mean(perf_list)) if perf_list else 0.0
            pbar.set_postfix(mrr=f"{running_mrr:.4f}", elapsed=f"{time.time()-t0:.0f}s")

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return float(np.mean(perf_list)) if perf_list else 0.0

    def _score_query(self, src, dst, timestamp, negatives):
        times = np.array([timestamp])
        if self.scoring_mode == "joint":
            sources, destinations = joint_embeddings(
                self.backbone, np.array([src]), np.array([dst]), times,
                negatives, self.num_neighbors, self.reuse_source)
            scores = self.link_predictor(sources, destinations).squeeze(-1).cpu().numpy()
            return float(scores[0]), scores[1:]

        # Exact legacy execution for the ongoing CPU study.

        source, destination = self.backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=np.array([src]), dst_node_ids=np.array([dst]),
            node_interact_times=times, num_neighbors=self.num_neighbors)
        positive = self.link_predictor(source, destination).squeeze(-1).item()
        negative_times = np.repeat(times, len(negatives))
        if self.reuse_source:
            # The sampler uses deterministic recent neighbors and TGAT is stateless.
            sources = source.expand(len(negatives), -1)
            destinations = self.backbone.compute_node_temporal_embeddings(
                node_ids=negatives, node_interact_times=negative_times,
                current_layer_num=self.backbone.num_layers, num_neighbors=self.num_neighbors)
        else:
            sources, destinations = self.backbone.compute_src_dst_node_temporal_embeddings(
                src_node_ids=np.full(len(negatives), src, dtype=np.int64),
                dst_node_ids=negatives, node_interact_times=negative_times,
                num_neighbors=self.num_neighbors)
        scores = self.link_predictor(sources, destinations).squeeze(-1).cpu().numpy()
        return positive, scores
