"""
Evaluation orchestrator for DynGraphEval.

The Evaluator class runs two evaluation dimensions on any BaseModel:

    1. Standard MRR  — TGB's built-in hist_rnd negatives (all 999).
       Directly comparable with the TGB leaderboard.

    2. Recency MRR   — last-K temporally hard negatives (no random fill),
       reported under frozen train+validation candidate history and online
       history that also includes strictly earlier test timestamp groups.
       It is not on the same scale as Standard MRR because the candidate and
       eligible-positive populations differ.

Both dimensions are further decomposed along two axes:

    Return edges : (u, v) pair appeared in train or val  → tests recall
    Explore edges: (u, v) pair never seen before          → tests generalization

    Recency capped-K curve: Recency MRR at K ∈ [10, 20, 50, 100, 500, 999].
        Negatives are pre-ordered most-recent-first at K=999.
        Slicing neg_scores[:k] gives the k most recent negatives for any k,
        so the full K-curve is computed from a single evaluation pass.

Usage
-----
    from evaluate.evaluator import Evaluator
    from models.tgn.model import TPNetTGN

    model = TPNetTGN(checkpoint_path='...', ...)
    model.load_checkpoint()

    ev = Evaluator(dataset, train_data, val_data, test_data,
                   dataset_name='tgbl-wiki', neg_cache_dir='neg_cache')
    results = ev.run(model)
    # results dict contains: standard_mrr, recency_mrr, recency_k_curve,
    # recency_return, recency_explore, standard_mrr_return, standard_mrr_explore
"""

import json
import time
import hashlib
import numpy as np
import torch
from tgb.linkproppred.evaluate import Evaluator as TGBEvaluator
from torch_geometric.data import TemporalData

from models.base import BaseModel
from .negative_sampler import RecencyNegativeGenerator, NegativeSampler


# K values for the Recency MRR temporal reach curve.
# We score once at K=999 and slice neg_scores[:k] for each k in post-processing.
K_VALUES = [10, 20, 50, 100, 500, 999]


# ── Score collection wrappers ─────────────────────────────────────────────────

class _ScoreCollector:
    """
    Wraps a TGB evaluator, intercepting every eval() call to store raw scores.

    The model calls evaluator.eval(input_dict) once per scored positive edge
    (edges with 0 negatives are skipped by the model and never reach eval()).
    This wrapper stores (pos_score, neg_scores) for each call while returning
    the original result unchanged, so the model's evaluate() is unaffected.

    For recency passes, neg_scores[i] is the model score for the i-th most
    recently visited unique destination (most-recent-first order from
    RecencyNegativeGenerator). Slicing neg_scores[:k] gives the k most recent
    negatives, enabling K-curve computation without re-running the model.
    """

    def __init__(self, base_evaluator):
        self._base   = base_evaluator
        self.records = []  # list of {"pos_score": float, "neg_scores": np.ndarray}

    def eval(self, input_dict: dict) -> dict:
        result = self._base.eval(input_dict)
        self.records.append({
            "pos_score":  float(input_dict["y_pred_pos"][0]),
            "neg_scores": np.array(input_dict["y_pred_neg"], dtype=np.float32),
        })
        return result

    def reset(self):
        self.records = []


class _TrackingNegSampler:
    """
    Wraps any neg_sampler and records which (src, dst, t) edges were scored.

    Models call query_batch() once per batch, then iterate over the returned
    list and skip entries with empty neg lists (no evaluator.eval() call for
    those edges). By recording only the non-empty entries in the same iteration
    order, tracked_edges[i] corresponds exactly to _ScoreCollector.records[i].

    This alignment allows correlating per-edge score records with Return/Explore
    labels after the evaluation pass completes.
    """

    def __init__(self, base_sampler):
        self._base        = base_sampler
        self.scored_edges = []  # list of (src, dst, t) in PyG 0-indexed convention
        self.queried_edges = []
        self.candidate_counts = []
        self.exclusion_reasons = []

    def query_batch(self, pos_src, pos_dst, pos_t, split_mode: str) -> list:
        neg_lists = self._base.query_batch(pos_src, pos_dst, pos_t, split_mode=split_mode)
        # Convert tensors to numpy for dict-key lookups (0-indexed, PyG convention)
        src_np = pos_src.detach().cpu().numpy() if isinstance(pos_src, torch.Tensor) else np.asarray(pos_src)
        dst_np = pos_dst.detach().cpu().numpy() if isinstance(pos_dst, torch.Tensor) else np.asarray(pos_dst)
        t_np   = pos_t.detach().cpu().numpy()   if isinstance(pos_t,   torch.Tensor) else np.asarray(pos_t)
        for i, neg_list in enumerate(neg_lists):
            self.candidate_counts.append(len(neg_list))
            edge = (int(src_np[i]), int(dst_np[i]), float(t_np[i]))
            self.queried_edges.append(edge)
            if len(neg_list) > 0:
                self.scored_edges.append(edge)
                self.exclusion_reasons.append(None)
            else:
                reason_fn = getattr(self._base, "exclusion_reason", None)
                reason = (reason_fn(*edge, split_mode=split_mode) if reason_fn
                          else "no_candidates")
                self.exclusion_reasons.append(reason or "no_candidates")
        return neg_lists

    def reset(self):
        self.scored_edges = []
        self.queried_edges = []
        self.candidate_counts = []
        self.exclusion_reasons = []


class _PassthroughNegSampler:
    """Passes TGB negatives through unchanged (all 999)."""

    def __init__(self, sampler):
        self._sampler = sampler

    def query_batch(self, pos_src, pos_dst, pos_t, split_mode):
        return self._sampler.query_batch(pos_src, pos_dst, pos_t, split_mode=split_mode)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rank_record(record: dict, k: int = None):
    """Return TGB-style rank and reciprocal rank for one score record."""
    pos = record["pos_score"]
    neg = record["neg_scores"][:k] if k is not None else record["neg_scores"]
    if len(neg) == 0:
        return None, None
    optimistic = int((neg > pos).sum()) + 1
    pessimistic = int((neg >= pos).sum()) + 1
    rank = 0.5 * (optimistic + pessimistic)
    return rank, 1.0 / rank


def _compute_mrr(records: list, k: int = None) -> float:
    """
    Compute mean reciprocal rank from a list of per-edge score records.

    Uses the same tie-handling formula as TGB:
        optimistic_rank  = 1 + count(neg > pos)
        pessimistic_rank = 1 + count(neg >= pos)
        rank = 0.5 * (optimistic_rank + pessimistic_rank)
        mrr  = 1 / rank

    Parameters
    ----------
    records : list of {"pos_score": float, "neg_scores": np.ndarray}
              For recency passes, neg_scores are ordered most-recent-first.
    k       : int or None
              If given, use only the first k negatives per edge (the k most
              recent visits). Edges with fewer than k negatives contribute
              with their actual count (no padding). If None, use all.

    Returns
    -------
    float : mean reciprocal rank (0.0 if no scoreable records)
    """
    mrr_values = []
    for record in records:
        _, reciprocal_rank = _rank_record(record, k)
        if reciprocal_rank is not None:
            mrr_values.append(reciprocal_rank)
    return float(np.mean(mrr_values)) if mrr_values else 0.0


def _build_historical_pairs(train_data: TemporalData, val_data: TemporalData) -> set:
    """
    Return the set of (src, dst) pairs that appear in train or val data.

    A test edge is labeled **Return** if its (src, dst) pair is in this set —
    meaning the source node has visited this destination at least once before.
    **Explore** edges are those where the source has never visited the destination.

    Node IDs use PyG 0-indexed convention.
    """
    pairs = set()
    for tdata in (train_data, val_data):
        src_np = tdata.src.cpu().numpy()
        dst_np = tdata.dst.cpu().numpy()
        for s, d in zip(src_np, dst_np):
            pairs.add((int(s), int(d)))
    return pairs


def _k_curve(records: list) -> dict:
    """Compute capped-K Recency MRR at each K in K_VALUES."""
    return {f"k{k}": round(_compute_mrr(records, k), 4) for k in K_VALUES}


def _coverage(candidate_counts: list, exclusion_reasons: list) -> dict:
    """Summarize eligibility and candidate-set saturation for one protocol."""
    counts = np.asarray(candidate_counts, dtype=np.int64)
    eligible = counts[counts > 0]
    reason_counts = {}
    for reason in exclusion_reasons:
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    quantiles = {}
    if len(eligible):
        for label, q in (("min", 0), ("p25", 0.25), ("median", 0.5),
                         ("p75", 0.75), ("max", 1)):
            quantiles[label] = round(float(np.quantile(eligible, q)), 2)
    return {
        "n_test": int(len(counts)),
        "n_eligible": int((counts > 0).sum()),
        "n_excluded": int((counts == 0).sum()),
        "eligibility_fraction": round(float((counts > 0).mean()), 6) if len(counts) else 0.0,
        "exclusion_reasons": reason_counts,
        "candidate_count_quantiles_eligible": quantiles,
        "saturation_fraction_eligible": {
            f"k{k}": round(float((eligible < k).mean()), 6) if len(eligible) else 0.0
            for k in K_VALUES
        },
    }


# ── Evaluator ─────────────────────────────────────────────────────────────────

class Evaluator:
    """
    Runs Standard MRR and Recency MRR on any BaseModel, with Return/Explore
    split and Recency K-curve.

    Parameters
    ----------
    dataset       : PyGLinkPropPredDataset  — TGB dataset object (provides neg sampler)
    train_data    : TemporalData
    val_data      : TemporalData
    test_data     : TemporalData
    dataset_name  : str   used for logging and filenames (default 'tgbl-wiki')
    neg_cache_dir : str   directory to cache generated negatives (default 'neg_cache')
    num_neg       : int   negatives per positive edge for recency pass (default 999)
    seed          : int   random seed for negative generation (default 42)
    first_dst_id  : int   (unused, kept for backwards compat)
    last_dst_id   : int   (unused, kept for backwards compat)
    """

    def __init__(
        self,
        dataset,
        train_data,
        val_data,
        test_data,
        dataset_name: str = "tgbl-wiki",
        neg_cache_dir: str = "neg_cache",
        num_neg: int = 999,
        seed: int = 42,
        first_dst_id: int = None,
        last_dst_id: int = None,
        query_indices=None,
    ):
        self.dataset       = dataset
        self.train_data    = train_data
        self.val_data      = val_data
        self.test_data     = test_data
        # Candidate generation and model history always see the full stream.
        self.query_indices = query_indices
        self.queries = test_data if query_indices is None else test_data[torch.as_tensor(query_indices)]
        self.dataset_name  = dataset_name
        self.neg_cache_dir = neg_cache_dir
        self.num_neg       = num_neg
        self.seed          = seed

        # TGB evaluator: computes MRR from y_pred_pos and y_pred_neg
        self.tgb_evaluator = TGBEvaluator(name=dataset_name)

        # Recency negative generator (generates once, reuses from cache)
        self.recency_gen = RecencyNegativeGenerator(
            dataset_name=dataset_name,
            num_neg=num_neg,
            seed=seed,
        )

    def _run_recency_protocol(self, model, hist_pairs: set, history_policy: str) -> dict:
        """Evaluate one candidate-history policy from a freshly warmed model state."""
        print(f"\n[Recency:{history_policy}] last-{self.num_neg} strict-past candidates")
        started = time.time()
        recency_path = self.recency_gen.generate(
            historical_data=(self.train_data, self.val_data),
            eval_data=self.test_data,
            split_mode="test",
            save_dir=self.neg_cache_dir,
            history_policy=history_policy,
        )
        sampler = NegativeSampler(strategy=f"recency-{history_policy}")
        sampler.load_eval_set(recency_path, split_mode="test")
        cache_digest = hashlib.sha256()
        with open(recency_path, "rb") as cache_file:
            for chunk in iter(lambda: cache_file.read(1024 * 1024), b""):
                cache_digest.update(chunk)
        tracker = _TrackingNegSampler(sampler)
        collector = _ScoreCollector(self.tgb_evaluator)

        print("  warming up memory bank (train + val replay)...")
        model.warmup(self.train_data, self.val_data)
        mrr = model.evaluate(self.queries, tracker, "test", collector)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if len(tracker.scored_edges) != len(collector.records):
            raise RuntimeError("Recency tracker/score alignment failure")
        is_return = [(s, d) in hist_pairs for s, d, _ in tracker.scored_edges]
        ret_records = [r for r, flag in zip(collector.records, is_return) if flag]
        exp_records = [r for r, flag in zip(collector.records, is_return) if not flag]
        coverage = _coverage(tracker.candidate_counts, tracker.exclusion_reasons)
        per_event = []
        scored_index = 0
        for event_index, (edge, count, reason) in enumerate(zip(
                tracker.queried_edges, tracker.candidate_counts,
                tracker.exclusion_reasons)):
            candidates = sampler.eval_set["test"].get(edge, np.asarray([], dtype=np.int64))
            candidate_ids = [int(candidate) for candidate in candidates]
            candidate_sha256 = hashlib.sha256(
                json.dumps(candidate_ids, separators=(",", ":")).encode()
            ).hexdigest()
            event = {
                "event_index": (event_index if self.query_indices is None else int(self.query_indices[event_index])),
                "src": edge[0],
                "dst": edge[1],
                "timestamp": edge[2],
                "history_policy": history_policy,
                "candidate_count": count,
                "candidate_ids": candidate_ids,
                "candidate_sha256": candidate_sha256,
                "eligible": count > 0,
                "exclusion_reason": reason,
                "pretest_stratum": "return" if (edge[0], edge[1]) in hist_pairs else "explore",
            }
            if count > 0:
                rank, reciprocal_rank = _rank_record(collector.records[scored_index])
                event.update({"rank": rank, "reciprocal_rank": reciprocal_rank})
                scored_index += 1
            else:
                event.update({"rank": None, "reciprocal_rank": None})
            per_event.append(event)
        if scored_index != len(collector.records):
            raise RuntimeError("Recency event/score alignment failure")

        result = {
            "history_policy": history_policy,
            "strict_past": True,
            "equal_timestamp_visibility": "grouped_not_visible",
            "mrr": round(mrr, 4),
            "capped_k_curve": _k_curve(collector.records),
            "return": {
                "n": len(ret_records),
                "mrr": round(_compute_mrr(ret_records), 4),
                **_k_curve(ret_records),
            },
            "explore": {
                "n": len(exp_records),
                "mrr": round(_compute_mrr(exp_records), 4),
                **_k_curve(exp_records),
            },
            "coverage": coverage,
            "candidate_set": {
                "cache_path": recency_path,
                "cache_sha256": cache_digest.hexdigest(),
                **sampler.metadata["test"],
            },
            "_per_event": per_event,
        }
        print(f"  MRR={mrr:.4f}; eligible={coverage['n_eligible']:,}/"
              f"{coverage['n_test']:,}; elapsed={time.time()-started:.0f}s")
        return result

    def run(
        self,
        model: BaseModel,
        model_name: str  = "model",
        skip_standard: bool  = False,
        standard_mrr: float  = None,
    ) -> dict:
        """
        Run both evaluation dimensions and return the full results dict.

        The model must already have load_checkpoint() called before run().
        warmup() is called internally before each evaluation pass so that
        the internal state is fresh and reproducible.

        Parameters
        ----------
        model         : BaseModel  — any model implementing the BaseModel interface
        model_name    : str        — used in log output and results dict
        skip_standard : bool       — if True, skip Standard MRR pass (use for
                                     memory-free models whose training Test MRR
                                     equals Standard MRR)
        standard_mrr  : float      — pre-computed Standard MRR to record when
                                     skip_standard=True

        Returns
        -------
        dict with keys:
            standard_mrr          : float
            standard_mrr_return   : float or None (None when skip_standard=True)
            standard_mrr_explore  : float or None
            recency_mrr           : float  (all negatives, backward compat scalar)
            recency_k_curve       : dict   {"k10": ..., "k20": ..., ..., "k999": ...}
            recency_return        : dict   {"n": int, "mrr": float, "k10": ..., ...}
            recency_explore       : dict   {"n": int, "mrr": float, "k10": ..., ...}
            n_scored              : int    test edges with ≥1 recency negative
        """
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name} on {self.dataset_name}")
        print(f"{'='*60}")
        print(f"  test edges        : {len(self.queries.src):,}")
        print(f"  recency neg/edge  : last-{self.num_neg} unique visits (most-recent-first)")
        print(f"  capped-K values   : {K_VALUES}")

        # ── Build Return/Explore labels ───────────────────────────────────────
        # Do this once before any pass since it only depends on train+val history.
        print("\n[0/2] Building Return/Explore labels from train+val history...")
        t_hist = time.time()
        hist_pairs = _build_historical_pairs(self.train_data, self.val_data)
        print(f"  {len(hist_pairs):,} unique (src, dst) pairs  ({time.time()-t_hist:.0f}s)")

        std_collector = None
        std_tracker   = None

        # ── 1. Standard MRR ───────────────────────────────────────────────────
        if skip_standard:
            print(f"\n[1/2] Standard MRR: skipped (using training Test MRR = {standard_mrr})")
        else:
            print("\n[1/2] Standard MRR (TGB supplied negatives)...")
            self.dataset.load_test_ns()

            # Wrap both the neg sampler and TGB evaluator so we can capture per-edge
            # scores for the Return/Explore split without re-running the model.
            passthrough   = _PassthroughNegSampler(self.dataset.negative_sampler)
            std_tracker   = _TrackingNegSampler(passthrough)
            std_collector = _ScoreCollector(self.tgb_evaluator)

            t0 = time.time()
            print("  warming up memory bank (train + val replay)...")
            model.warmup(self.train_data, self.val_data)
            print(f"  warmup done in {time.time()-t0:.0f}s")

            t1 = time.time()
            standard_mrr = model.evaluate(
                self.queries, std_tracker, "test", std_collector
            )
            print(f"  Standard MRR = {standard_mrr:.4f}  ({time.time()-t1:.0f}s)")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ── 2. Recency MRR under both candidate-history protocols ────────────
        # Frozen candidates use train+validation only. Online candidates add
        # strictly earlier test groups after each timestamp. The model retains
        # its standard online test-state behavior in both passes.
        frozen_recency = self._run_recency_protocol(model, hist_pairs, "frozen")
        online_recency = self._run_recency_protocol(model, hist_pairs, "online")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Standard MRR Return/Explore and matched-eligibility comparisons.
        if std_collector is not None:
            if len(std_collector.records) != len(self.queries.src):
                raise RuntimeError("Standard MRR did not score the complete test stream")
            matched_standard = {}
            for policy_name, protocol in (("frozen", frozen_recency),
                                          ("online", online_recency)):
                eligible_mask = [event["eligible"] for event in protocol["_per_event"]]
                matched_records = [record for record, eligible in
                                   zip(std_collector.records, eligible_mask) if eligible]
                matched_standard[policy_name] = {
                    "n": len(matched_records),
                    "mrr": round(_compute_mrr(matched_records), 4),
                }
                for event, standard_record in zip(protocol["_per_event"],
                                                  std_collector.records):
                    rank, reciprocal_rank = _rank_record(standard_record)
                    event["standard_rank"] = rank
                    event["standard_reciprocal_rank"] = reciprocal_rank

            std_is_return = [(s, d) in hist_pairs for s, d, t in std_tracker.scored_edges]
            std_ret = [r for r, flag in zip(std_collector.records, std_is_return) if     flag]
            std_exp = [r for r, flag in zip(std_collector.records, std_is_return) if not flag]
            std_return_mrr  = round(_compute_mrr(std_ret), 4)
            std_explore_mrr = round(_compute_mrr(std_exp), 4)
            n_std_return    = sum(std_is_return)
            n_std_explore   = len(std_is_return) - n_std_return
            print(f"  Standard MRR Return ({n_std_return:,} edges): {std_return_mrr}")
            print(f"  Standard MRR Explore ({n_std_explore:,} edges): {std_explore_mrr}")
        else:
            std_return_mrr  = None
            std_explore_mrr = None
            matched_standard = {"frozen": None, "online": None}

        # ── Compile results ───────────────────────────────────────────────────
        results = {
            "model": model_name,
            "dataset": self.dataset_name,
            "standard_mrr": round(standard_mrr, 4),
            "standard_mrr_return": std_return_mrr,
            "standard_mrr_explore": std_explore_mrr,
            "standard_mrr_matched_recency_eligibility": matched_standard,
            "recency_frozen": frozen_recency,
            "recency_online": online_recency,
            # Backward-compatible aliases point to the primary online protocol.
            "recency_history_policy": "online",
            "recency_mrr": online_recency["mrr"],
            "recency_k_curve": online_recency["capped_k_curve"],
            "recency_return": online_recency["return"],
            "recency_explore": online_recency["explore"],
            "n_test": online_recency["coverage"]["n_test"],
            "n_scored": online_recency["coverage"]["n_eligible"],
            "n_excluded": online_recency["coverage"]["n_excluded"],
        }

        printable = dict(results)
        for protocol_key in ("recency_frozen", "recency_online"):
            printable[protocol_key] = {
                key: value for key, value in results[protocol_key].items()
                if key != "_per_event"
            }
        print(f"\n{'='*60}")
        print("Results summary (per-event records written by the entry point):")
        print(json.dumps(printable, indent=2))
        print(f"{'='*60}\n")

        return results
