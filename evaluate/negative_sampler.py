"""
Recency negative sampling for temporal graph evaluation.

Why recency negatives?
----------------------
TGB's standard 'hist_rnd' negatives are sampled from a source node's *entire*
training history — some of those links may be months or years old. A static
snapshot model that memorizes the graph structure can rank these just as well
as a continuous model, because "this link has existed historically" is enough
information.

Recency negatives are harder: for each positive edge (u, v, t), we use the
most recent unique destinations that u visited at timestamps strictly before t.
To correctly rank v above these candidates, the model must understand that
u has *moved on* from those recently-visited pages, which requires genuine
temporal reasoning. Static models cannot make this distinction.

Classes
-------
RecencyNegativeGenerator
    Generates and saves recency negatives to disk as .pkl files.
    Run once per dataset split; results are reloaded on subsequent runs.

NegativeSampler
    Loads pre-generated negatives and serves them batch-by-batch.
    Drop-in compatible with TGB's NegativeEdgeSampler interface.
"""

import os
import json
import hashlib
import numpy as np
from torch_geometric.data import TemporalData
from tgb.utils.utils import save_pkl, load_pkl


RECENCY_GENERATOR_VERSION = 2
RECENCY_POLICIES = ("frozen", "online")


def _generate_recency_candidates(
    historical_edges,
    evaluation_edges,
    num_neg: int,
    history_policy: str,
):
    """Generate strict-past candidates without touching model state.

    ``frozen`` uses only the supplied historical edges. ``online`` adds each
    timestamp group only after every event in that group has been queried, so
    equal-time positives cannot see one another.
    """
    if history_policy not in RECENCY_POLICIES:
        raise ValueError(f"Unknown recency history policy: {history_policy}")

    src_history = {}
    for s, d, t in historical_edges:
        src_history.setdefault(int(s), []).append((float(t), int(d)))
    for history in src_history.values():
        history.sort(key=lambda item: item[0])

    eval_edges = [(int(s), int(d), float(t)) for s, d, t in evaluation_edges]
    if any(eval_edges[i][2] > eval_edges[i + 1][2] for i in range(len(eval_edges) - 1)):
        raise ValueError("Evaluation stream must be sorted by timestamp")

    conflict = {}
    for s, d, t in eval_edges:
        conflict.setdefault((t, s), set()).add(d)

    negatives = {}
    exclusion_reasons = {}
    start = 0
    while start < len(eval_edges):
        timestamp = eval_edges[start][2]
        end = start + 1
        while end < len(eval_edges) and eval_edges[end][2] == timestamp:
            end += 1
        group = eval_edges[start:end]

        for pos_s, pos_d, pos_t in group:
            forbidden = conflict[(pos_t, pos_s)]
            prior = [(t_h, d_h) for t_h, d_h in src_history.get(pos_s, ())
                     if t_h < pos_t]
            recency_dsts = []
            seen = set()
            for _, d_h in reversed(prior):
                if d_h not in forbidden and d_h not in seen:
                    recency_dsts.append(d_h)
                    seen.add(d_h)
                if len(recency_dsts) >= num_neg:
                    break

            key = (pos_s, pos_d, pos_t)
            negatives[key] = np.asarray(recency_dsts, dtype=np.int64)
            if not recency_dsts:
                exclusion_reasons[key] = (
                    "no_prior_source_history" if not prior
                    else "all_prior_destinations_forbidden"
                )

        if history_policy == "online":
            for pos_s, pos_d, pos_t in group:
                src_history.setdefault(pos_s, []).append((pos_t, pos_d))
        start = end

    return negatives, exclusion_reasons


class RecencyNegativeGenerator:
    """
    Generate recency negatives for val/test evaluation and save to disk.

    For each positive edge (u, v, t), collect up to num_neg most-recent unique
    destinations from the selected strict-past history. No random fill is used.
    All positives for the same source and timestamp are excluded together.

    ``frozen`` history contains train+validation only. ``online`` starts with
    train+validation and adds complete, strictly earlier evaluation timestamp
    groups. Versioned payloads include exclusion reasons and a JSON sidecar.

    Parameters
    ----------
    dataset_name  : str   used in the output filename
    num_neg       : int   max negatives per positive edge (last-K, default 999)
    seed          : int   random seed for reproducibility (default 42)
    """

    def __init__(
        self,
        dataset_name: str,
        num_neg: int = 999,
        seed: int = 42,
    ):
        self.dataset_name = dataset_name
        self.num_neg      = num_neg
        self.seed         = seed  # retained in the API; generation is deterministic

    def generate(
        self,
        historical_data,
        eval_data: TemporalData,
        split_mode: str,
        save_dir: str,
        history_policy: str = "frozen",
    ) -> str:
        """
        Generate recency negatives for eval_data and save to disk.

        For each positive edge (u, v, t), collects the last num_neg unique
        destinations u visited before t (reverse-chronological order, no
        random fill). Edges where u has fewer than num_neg historical visits
        simply get fewer negatives.

        Parameters
        ----------
        historical_data : TemporalData  — training edges (builds source history)
        eval_data       : TemporalData  — val or test edges to generate negatives for
        split_mode      : 'val' or 'test'
        save_dir        : str  — directory to save the .pkl file

        Returns
        -------
        str : path to the saved .pkl file
        """
        assert split_mode in ("val", "test"), "split_mode must be 'val' or 'test'"
        if history_policy not in RECENCY_POLICIES:
            raise ValueError(f"history_policy must be one of {RECENCY_POLICIES}")
        os.makedirs(save_dir, exist_ok=True)

        history_parts = (historical_data if isinstance(historical_data, (tuple, list))
                         else (historical_data,))
        digest = hashlib.sha256()
        historical_edges = []
        for part in history_parts:
            arrays = (part.src.cpu().numpy(), part.dst.cpu().numpy(), part.t.cpu().numpy())
            for array in arrays:
                contiguous = np.ascontiguousarray(array)
                digest.update(str((contiguous.dtype.str, contiguous.shape)).encode())
                digest.update(contiguous.tobytes())
            historical_edges.extend(zip(*arrays))
        eval_arrays = (eval_data.src.cpu().numpy(), eval_data.dst.cpu().numpy(),
                       eval_data.t.cpu().numpy())
        for array in eval_arrays:
            contiguous = np.ascontiguousarray(array)
            digest.update(str((contiguous.dtype.str, contiguous.shape)).encode())
            digest.update(contiguous.tobytes())
        data_fingerprint = digest.hexdigest()
        evaluation_edges = list(zip(*eval_arrays))

        filename = os.path.join(
            save_dir,
            f"{self.dataset_name}_{split_mode}_recency_v{RECENCY_GENERATOR_VERSION}_"
            f"{history_policy}_last{self.num_neg}_{data_fingerprint[:12]}_ns.pkl",
        )

        if os.path.exists(filename):
            print(f"[RecencyNegGen] Reusing cached negatives: {filename}")
            return filename

        print(f"[RecencyNegGen] Generating {history_policy} recency negatives "
              f"({split_mode}, last-{self.num_neg})...")

        evaluation_set, exclusion_reasons = _generate_recency_candidates(
            historical_edges=historical_edges,
            evaluation_edges=evaluation_edges,
            num_neg=self.num_neg,
            history_policy=history_policy,
        )
        payload = {
            "schema_version": RECENCY_GENERATOR_VERSION,
            "history_policy": history_policy,
            "num_neg": self.num_neg,
            "data_fingerprint": data_fingerprint,
            "negatives": evaluation_set,
            "exclusion_reasons": exclusion_reasons,
        }
        # Publish complete files atomically. Concurrent jobs may generate the
        # same deterministic cache, but readers must never observe a partial
        # pickle or JSON sidecar.
        tmp_filename = f"{filename}.{os.getpid()}.tmp"
        save_pkl(payload, tmp_filename)
        os.replace(tmp_filename, filename)
        manifest_payload = {
            "schema_version": RECENCY_GENERATOR_VERSION,
            "dataset": self.dataset_name,
            "split": split_mode,
            "history_policy": history_policy,
            "num_neg": self.num_neg,
            "data_fingerprint": data_fingerprint,
            "n_events": len(evaluation_edges),
            "n_eligible": len(evaluation_edges) - len(exclusion_reasons),
            "n_excluded": len(exclusion_reasons),
        }
        manifest_path = f"{filename}.json"
        tmp_manifest_path = f"{manifest_path}.{os.getpid()}.tmp"
        with open(tmp_manifest_path, "w") as manifest_file:
            json.dump(manifest_payload, manifest_file, indent=2)
        os.replace(tmp_manifest_path, manifest_path)
        print(f"[RecencyNegGen] Saved to {filename}")
        return filename


class NegativeSampler:
    """
    Load pre-generated negatives from disk and serve them batch-by-batch.

    Interface is compatible with TGB's NegativeEdgeSampler:
        sampler.load_eval_set(path, split_mode='test')
        neg_list = sampler.query_batch(pos_src, pos_dst, pos_t, split_mode='test')

    This makes it a drop-in replacement in any evaluation loop that
    already handles TGB negatives.

    Parameters
    ----------
    strategy : str  — label used in log messages (e.g., 'recency')
    """

    def __init__(self, strategy: str = "recency"):
        self.strategy = strategy
        # eval_set[split_mode] = dict: (src, dst, t) -> np.array of neg dsts
        self.eval_set: dict = {}
        self.exclusion_reasons: dict = {}
        self.metadata: dict = {}

    def load_eval_set(self, path: str, split_mode: str = "test") -> None:
        """
        Load a .pkl file produced by RecencyNegativeGenerator.generate().

        Parameters
        ----------
        path       : str   — path to the .pkl file
        split_mode : str   — 'val' or 'test'
        """
        assert split_mode in ("val", "test")
        payload = load_pkl(path)
        if isinstance(payload, dict) and payload.get("schema_version") == RECENCY_GENERATOR_VERSION:
            self.eval_set[split_mode] = payload["negatives"]
            self.exclusion_reasons[split_mode] = payload.get("exclusion_reasons", {})
            self.metadata[split_mode] = {
                "schema_version": payload["schema_version"],
                "history_policy": payload["history_policy"],
                "num_neg": payload["num_neg"],
                "data_fingerprint": payload.get("data_fingerprint"),
            }
        else:
            self.eval_set[split_mode] = payload
            self.exclusion_reasons[split_mode] = {}
            self.metadata[split_mode] = {"schema_version": 1, "history_policy": "legacy"}
        print(
            f"[NegativeSampler] Loaded {split_mode} negatives "
            f"(strategy={self.strategy}) from {path}"
        )

    def query_batch(
        self,
        pos_src,
        pos_dst,
        pos_timestamp,
        split_mode: str = "test",
    ) -> list:
        """
        Return negative destinations for a batch of positive edges.

        Parameters
        ----------
        pos_src       : Tensor or array of source node IDs
        pos_dst       : Tensor or array of destination node IDs
        pos_timestamp : Tensor or array of edge timestamps
        split_mode    : 'val' or 'test'

        Returns
        -------
        list[list[int]] : one list of negative dest IDs per positive edge
        """
        import torch

        assert split_mode in ("val", "test")
        if split_mode not in self.eval_set:
            raise ValueError(
                f"No evaluation set loaded for split '{split_mode}'. "
                "Call load_eval_set() first."
            )

        # Convert tensors to numpy for dict lookup
        if isinstance(pos_src, torch.Tensor):
            pos_src = pos_src.detach().cpu().numpy()
        if isinstance(pos_dst, torch.Tensor):
            pos_dst = pos_dst.detach().cpu().numpy()
        if isinstance(pos_timestamp, torch.Tensor):
            pos_timestamp = pos_timestamp.detach().cpu().numpy()

        neg_samples = []
        for s, d, t in zip(pos_src, pos_dst, pos_timestamp):
            key = (int(s), int(d), float(t))
            if key not in self.eval_set[split_mode]:
                raise KeyError(
                    f"Edge {key} not found in the {split_mode} evaluation set. "
                    "Make sure negatives were generated for this exact data split."
                )
            neg_samples.append([int(x) for x in self.eval_set[split_mode][key]])

        return neg_samples

    def exclusion_reason(self, src, dst, timestamp, split_mode: str = "test"):
        """Return the recorded reason an event has no candidates, if any."""
        key = (int(src), int(dst), float(timestamp))
        return self.exclusion_reasons.get(split_mode, {}).get(key)
