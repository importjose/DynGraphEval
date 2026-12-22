"""Render a standalone reading view from the Wiki robustness tables."""
import json
from pathlib import Path
import sys

import pandas as pd


def chart(df, mixed):
    """Plot matched contrasts with one common MRR scale per panel."""
    if mixed:
        df = df[df.metric == "C-A"].copy()
        df["x"] = df.method.str.split("_").str[-1].astype(int)
        df["line"] = "C − A"
        caption = "C − A by percentage of familiar negatives (K = 4)"
    else:
        df = df[(df.metric == "C-A") & df.method.isin(["recent", "sampled_standard"])].copy()
        df["x"] = df.k
        df["line"] = df.method
        caption = "C − A by number of negatives, with matched events at each K"
    xs = sorted(df.x.unique())
    if not xs:
        return ""
    bound = max(.01, df["mean"].abs().max() * 1.2)
    def point(x, y):
        return 80 + 610 * xs.index(x) / max(1, len(xs)-1), 120 - y * 82 / bound
    svg = [f'<figure><figcaption>{caption}</figcaption><svg viewBox="0 0 750 238" role="img" aria-label="{caption}">']
    for y in (-bound, 0, bound):
        py = point(xs[0], y)[1]
        svg.append(f'<path d="M65 {py}H710" stroke="#b8c9c5"/><text x="0" y="{py+5}">{y:+.3f}</text>')
    for x in xs:
        svg.append(f'<text x="{point(x,0)[0]}" y="227" text-anchor="middle">{x}{"%" if mixed else ""}</text>')
    for i, (name, group) in enumerate(df.groupby("line")):
        color = ["#00695f", "#a44517"][i]
        pts = [point(row.x, row.mean) for row in group.sort_values("x").itertuples()]
        coords = " ".join(f"{x},{y}" for x, y in pts)
        svg.append(f'<text x="{80+i*180}" y="19" fill="{color}">{name}</text>'
                   f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in pts:
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
    return "".join(svg) + "</svg></figure>"


def report(out):
    settings = json.loads((out / "settings.json").read_text())
    frame = pd.concat([pd.read_csv(out / f"{stage}.csv") for stage in ("statistics", "equal", "mixed")])
    baselines = pd.read_csv(out / "baselines.csv")
    audit = pd.read_csv(out / "replay_audit.csv")
    if len(audit) != 12 or frame.primary.sum() != 3:
        raise ValueError("Missing primary comparison or cache audit. Run make wiki-robustness.")
    primary = frame[frame.primary]
    primary.to_csv(out / "primary.csv", index=False)
    warning = "SMOKE TEST · subset only · do not interpret" if settings["smoke"] else "TGAT · 12 checkpoints"
    def table(df):
        return '<div class="scroll">'+df.to_html(index=False, border=0, na_rep="—",
                                                   float_format=lambda v: f"{v:.4f}")+'</div>'

    def metrics(df, labels):
        view = df.pivot(index="method", columns="metric", values="mean")
        view = view.reindex(labels)
        return table(view[["A", "B", "C", "D", "C-A", "interaction", "unseen_first", "random"]]
                     .reset_index())

    def interval(df):
        return table(df[["method", "metric", "events", "editors", "seed0", "seed1", "seed2", "mean", "low", "high"]])

    panels = []
    for label, title in (("explore", "First-time edits"), ("return", "Repeat edits"), ("all", "All eligible edits")):
        current = frame[frame.slice == label]
        raw = current[(current.family == "original") & (current.cohort == "eligible")]
        equal = current[(current.family == "equal") & (current.cohort == "eligible")]
        mix = current[(current.family == "mixed") & (current.cohort == "eligible") & (current.k == 4)]
        body = f'<h2>{title}</h2><h3>Does the time benefit change with the test list?</h3>'
        body += interval(raw[raw.metric.isin(["C-A", "interaction"])])
        body += '<h3>Same number of alternatives</h3><p>Each row uses the same edits. We compare recent lists with random subsets of the official list and with subsets restricted to previously observed pages (prior_standard). Positive shifts favor C more on recent lists.</p>'
        changes = equal[equal.metric == "C-A"].pivot(index=["k", "events", "editors"],
                                                    columns="method", values="mean")
        body += chart(equal, False) + table(changes.reset_index())
        body += '<h3>Four alternatives, changing the mix</h3><p>The number after familiar is the percentage of familiar negatives. A score of 1 for unseen_first at 100% familiar on first-time edits follows directly from the candidate construction.</p>'
        if len(mix):
            body += chart(mix, True) + metrics(mix, [f"familiar_{i}" for i in (0, 25, 50, 75, 100)])
        body += '<details><summary>Check the same edits at every K</summary>'
        stable = current[(current.cohort == "common") & (current.metric == "C-A")]
        for family in ("equal", "mixed"):
            body += table(stable[stable.family == family].pivot(
                index=["k", "events", "editors"], columns="method", values="mean").reset_index())
        body += '</details>'
        panels.append(body if label == "explore" else f"<details><summary>{title}</summary>{body}</details>")
    changed = int(audit.changed.sum())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wiki robustness checks</title><style>
body{{max-width:1160px;margin:auto;padding:4vw;color:#173633;background:#fafaf5;font:16px/1.55 system-ui}}
h1,h2{{font:normal clamp(30px,4vw,48px)/1.12 Georgia}} h2{{font-size:32px;margin-top:40px}}
h3{{margin-top:30px}} p{{max-width:88ch}}small,summary{{font-weight:650;color:#00695f}}
.scroll{{overflow:auto;background:white;border:1px solid #dce3dc;border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:10px;text-align:right;border-bottom:1px solid #e3ece8;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{background:#e5f3ea}}summary{{cursor:pointer}}
details{{padding:16px 0;border-bottom:1px solid #ceded9}}summary+*{{margin-top:15px}}figure{{max-width:850px;margin:20px 0}}figcaption{{font-weight:600}}svg{{width:100%;font-size:14px}}
</style><body><small>{warning}</small>
<h1>What changes when we control the candidate list?</h1>
<p>A and B train with unfamiliar negatives. C and D train with familiar negatives. A and C use elapsed time.
<strong>C−A</strong> compares training strategies with time on.
<strong>Interaction</strong> measures the additional gain from time with familiar training negatives, (C−D)−(A−B).</p>
<h2>Three planned checks</h2>
<p>All three rows concern first-time edits. The first compares the time interaction across the original protocols.
The second measures the change in C−A at equal list size (four negatives). The third measures C−A with two familiar and two unfamiliar negatives.</p>
{interval(primary)}
<p>Low and high are pointwise 95% intervals from {settings['repetitions']:,} paired editor resamples.
The intervals condition on the fitted models and fixed candidate draws. Secondary comparisons are exploratory.</p>
{''.join(panels)}
<h2>Simple rules on the original online lists</h2>
<p>Explore means first-time, return means a repeat. Popularity counts all prior edits to the page.
Most recent uses the editor’s last edit to that page. All rules use midranks for ties except random,
which uses the expected reciprocal rank of a random permutation.</p>
{table(baselines)}
<h2>Reconstruction check</h2>
<p>We reproduced the original standard ranks from saved CPU scores. Using these same scores on the original online lists changed <strong>{changed:,}</strong> event and model combinations relative to separately scored online lists.
Original contrasts use the saved original ranks. Controlled comparisons use one common score vector per event and checkpoint.</p>
{table(audit)}
<p>See the CSV files alongside this report for full precision, all candidate counts, all five baselines, coverage, and paired differences.</p>
</body></html>"""
    (out / "index.html").write_text(html)
    print("Report:", out / "index.html")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
