"""Paired TGAT study analysis. Run with make analysis from the repository root."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_recency_inactivity import annotate_stream, dataset_arrays, sha256_file
from scripts.analyze_recency_inactivity_scores import GAPS, load_model_evidence, validate_join
from src.TGB_TPNet.utils.tgb_paths import tgb_root

CELLS = list("ABCD")
SEEDS = range(3)
LABELS = ["Under 1 hour", "1 hour to <1 day", "1 day to <1 week", "1 week or more", "No prior activity"]


def require(test, msg):
    if not test:
        raise ValueError(msg)


def locate(data, cell, seed):
    if seed == 2:
        return data / "overnight-cpu" / f"{cell}2" / "metrics.json"
    model = "tgat" if cell in "AC" else "tgat_no_enc"
    base = data / "runs/tgbl-wiki" / model / f"seed{seed}"
    prefix = f"local-full-{cell}-*/"
    paths = list(base.glob(prefix + "metrics.json")) + list(base.glob(prefix + "evaluations/full-*/metrics.json"))
    require(len(paths) == 1, f"Expected one full CPU result for {cell}{seed}, got {paths}")
    return paths[0]


def contrasts(v):
    a, b, c, d = v
    return {"A-B": a-b, "C-D": c-d, "C-A": c-a, "D-B": d-b,
            "interaction": (c-d)-(a-b)}


def load(data):
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    dataset = PyGLinkPropPredDataset(name="tgbl-wiki", root=tgb_root(data / "datasets"))
    rows, _ = annotate_stream(*dataset_arrays(dataset))
    test = {r["split_event_index"]: r for r in rows if r["split"] == "test"}
    retained = sum(r["training_loss_eligible"] for r in rows)
    del rows
    info = pd.DataFrame.from_dict(test, orient="index").sort_index()
    scores = {k: np.empty((4, 3, len(test))) for k in ("standard", "online", "frozen")}
    reference, runs, schedules = {}, [], {}
    for i, cell in enumerate(CELLS):
        for seed in SEEDS:
            name = f"{cell}{seed}"
            path = locate(data, cell, seed)
            m = json.loads(path.read_text())
            ckpt = Path(m["checkpoint_path"])
            if not ckpt.exists():
                ckpt = data / ckpt.relative_to(*ckpt.parts[:ckpt.parts.index("runs")])
            events = path.with_suffix(".per_event.jsonl")
            expected = "nonhistorical_random" if cell in "AB" else "historical"
            require(m["model"] == ("tgat" if cell in "AC" else "tgat_no_enc")
                    and m["dataset"] == "tgbl-wiki" and m["actual_seed"] == m["requested_seed"] == seed
                    and m["training_negative_policy"] == expected and m.get("test_scope", "full") == "full"
                    and m.get("test_device", "cpu") == "cpu" and m.get("tgat_scoring", "legacy") == "legacy"
                    and not any(m["evaluator_config"]["requested_event_limits"].values())
                    and m["evaluator_config"]["num_neg"] == 999, f"{name} protocol mismatch")
            require(sha256_file(ckpt) == m["checkpoint_sha256"] and
                    sha256_file(events) == m["per_event_artifact"]["sha256"], f"{name} corrupt artifact")
            schedule = json.loads(ckpt.with_name("sampling.json").read_text())
            require(len(schedule["epochs"]) == 50 and schedule["seed"] == seed
                    and schedule["policy"] == expected and schedule["validation"]["mode"] == "stratified5"
                    and all(e["mask_sha256"] == m["training_mask_sha256"] and
                            e["retained_events"] == retained for e in schedule["epochs"]), f"{name} schedule")
            schedules[cell, seed] = [e["schedule_sha256"] for e in schedule["epochs"]]
            evidence = load_model_evidence(events)
            validate_join(test, {**reference, name: evidence})
            if not reference:
                reference[name] = evidence
            for policy in ("online", "frozen"):
                records = [evidence[policy, j] for j in range(len(test))]
                if i == seed == 0:
                    info[policy] = [r["eligible"] for r in records]
                    info[policy+"_count"] = [r["candidate_count"] for r in records]
                    info["pretest"] = [r["pretest_stratum"] for r in records]
                rr = np.array([r["reciprocal_rank"] for r in records], dtype=float)
                std = np.array([r["standard_reciprocal_rank"] for r in records])
                require(np.array_equal(np.isfinite(rr), info[policy]) and np.isfinite(std).all()
                        and abs(np.nanmean(rr)-m["recency_"+policy]["mrr"]) <= 0.000051
                        and abs(std.mean()-m["standard_mrr"]) <= 0.000051, f"{name} MRR mismatch")
                scores[policy][i, seed] = rr
                if policy == "frozen":
                    require(np.array_equal(scores["standard"][i, seed], std), f"{name} standard ranks")
                scores["standard"][i, seed] = std
            runs.append(dict(run=name, path=str(path.relative_to(data)), checkpoint=m["checkpoint_sha256"],
                             events=m["per_event_artifact"]["sha256"], mask=m["training_mask_sha256"],
                             validation_indices=schedule["validation"]["indices_sha256"],
                             validation="CPU legacy" if seed < 2 else "MPS joint", test="CPU legacy"))
            print(f"Verified {name}", flush=True)
    require(len({r["mask"] for r in runs}) == len({r["validation_indices"] for r in runs}) == 1,
            "Training mask or validation sample differs")
    for seed in SEEDS:
        for a, b in ("AB", "CD"):
            require(schedules[a, seed] == schedules[b, seed], f"Unpaired schedules {a}{b} seed {seed}")
    return info, scores, runs


def analyze(info, scores):
    cells, effects = [], []
    for policy in ("standard", "online", "frozen"):
        eligible = np.ones(len(info), bool) if policy == "standard" else info[policy].to_numpy()
        for novelty in ("all", "explore", "return"):
            for gap in ("all", *GAPS):
                group = np.ones(len(info), bool)
                if novelty != "all":
                    group &= info.strict_online_stratum.to_numpy() == novelty
                if gap != "all":
                    group &= info.source_gap_category.to_numpy() == gap
                idx = group & eligible
                if not idx.any():
                    continue
                sources = info.src.to_numpy()[idx]
                common = dict(protocol=policy, novelty=novelty, gap=gap, total=int(group.sum()),
                              eligible=int(idx.sum()), sources=len(np.unique(sources)),
                              median_negatives=np.median(info[policy+"_count"][idx]) if policy != "standard" else None)
                block = scores[policy][:, :, idx]
                means = block.mean(axis=2)
                for i, cell in enumerate(CELLS):
                    cells.append(dict(**common, cell=cell, **stats(means[i]),
                                      matched_standard=scores["standard"][i][:, idx].mean()))
                for effect, paired in contrasts(means).items():
                    effects.append(dict(**common, effect=effect, **stats(paired)))
                if policy != "standard":
                    for effect, paired in contrasts(scores["standard"][:, :, idx].mean(axis=2)).items():
                        effects.append(dict(**{**common, "protocol": "standard_on_"+policy},
                                            effect=effect, **stats(paired)))
    return pd.DataFrame(cells), pd.DataFrame(effects)


def stats(x):
    return dict(seed0=x[0], seed1=x[1], seed2=x[2], mean=x.mean(), sd=x.std(ddof=1),
                positive_seeds=int((x > 0).sum()))


def source_bootstrap(info, scores, repetitions=4000):
    """Resample editors together across gaps, after averaging the three seeds."""
    use = (info.online & info.strict_online_stratum.eq("explore")).to_numpy()
    _, ids = np.unique(info.src.to_numpy()[use], return_inverse=True)
    gap = info.source_gap_category.to_numpy()[use]
    paired = contrasts(scores["online"][:, :, use].mean(axis=1))
    masks = np.stack([np.ones(len(ids), bool)] + [gap == g for g in GAPS[:-1]])
    values = np.stack([paired["C-A"], paired["interaction"]])
    # Aggregate each editor's sums and counts before resampling. Each event
    # has equal weight in the estimate, even for multi-event editors.
    totals = np.zeros((ids.max()+1, len(masks), 3))
    for k, mask in enumerate(masks):
        np.add.at(totals[:, k], ids[mask], np.column_stack((values[:, mask].T, np.ones(mask.sum()))))
    rng = np.random.default_rng(2026)
    draws = []
    for start in range(0, repetitions, 100):
        sample = rng.integers(len(totals), size=(min(100, repetitions-start), len(totals)))
        draws.append(totals[sample].sum(axis=1))
    sim = np.concatenate(draws)
    estimate = totals.sum(axis=0)
    require((sim[:, :, 2] > 0).all(), "Empty bootstrap slice")
    sim = sim[:, :, :2] / sim[:, :, 2:]
    estimate = estimate[:, :2] / estimate[:, 2:]
    result = []
    for k, label in enumerate(("all", *GAPS[:-1])):
        for j, effect in enumerate(("C-A", "interaction")):
            low, high = np.quantile(sim[:, k, j], [.025, .975])
            result.append(dict(gap=label, effect=effect, estimate=estimate[k,j], low=low, high=high))
    for j, effect in enumerate(("C-A", "interaction")):
        low, high = np.quantile(sim[:, -1, j]-sim[:, 1, j], [.025, .975])
        result.append(dict(gap="week_minus_under_hour", effect=effect,
                           estimate=estimate[-1,j]-estimate[1,j], low=low, high=high))
    return pd.DataFrame(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    info, scores, runs = load(args.data.resolve())
    cells, effects = analyze(info, scores)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(runs).to_csv(out / "inputs.csv", index=False)
    cells.to_csv(out / "scores.csv", index=False)
    effects.to_csv(out / "contrasts.csv", index=False)
    pd.crosstab(info.pretest, info.strict_online_stratum).to_csv(out / "novelty.csv")
    intervals = source_bootstrap(info, scores)
    intervals.to_csv(out / "source_intervals.csv", index=False)
    from scripts.candidate_size import candidate_analysis
    exact, weights, adjusted = candidate_analysis(info, scores)
    exact.to_csv(out / "candidate_counts.csv", index=False)
    weights.to_csv(out / "candidate_weights.csv")
    adjusted.to_csv(out / "candidate_adjusted.csv", index=False)
    print(adjusted.query("method=='equal' and metric in ['C-A', 'interaction']").round(4).to_string(index=False))
    from scripts.study_report import render
    render(out, cells, effects, intervals, LABELS, adjusted, weights, exact)
    print(intervals.round(4).to_string(index=False))
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
