"""Standalone reading view and vector figures for the paired TGAT analysis."""
import matplotlib.pyplot as plt
import pandas as pd

INK, TEAL, ORANGE, GRID = "#142c46", "#006e68", "#b54718", "#dce5e7"
GAPS = ["under_1h", "1h_to_1d", "1d_to_1w", "1w_plus"]


def figure(out, name, draw):
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "none",
                         "svg.hashsalt": name, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False}):
        fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        draw(ax)
        f = out / (name+".svg")
        fig.savefig(f, metadata={"Date": None})
        plt.close(fig)
        return f


def render(out, cells, effects, intervals, labels, adjusted, weights, exact):
    def part(df, protocol, novelty="all", gap="all"):
        return df[(df.protocol == protocol) & (df.novelty == novelty) & (df.gap == gap)]

    def value(protocol, novelty, effect, gap="all"):
        return part(effects, protocol, novelty, gap).set_index("effect").loc[effect, "mean"]

    def table(frame):
        return frame.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}")

    def chart(key, title, draw):
        f = figure(out, key, draw)
        svg = "<svg" + f.read_text().split("<svg", 1)[1]
        return f'<figure aria-label="{title}">{svg}</figure>'

    def ranking(ax):
        data = part(cells, "standard").iloc[::-1]
        for i, (_, row) in enumerate(data.iterrows()):
            ax.barh(i, row["mean"], height=.52, color=TEAL if row.cell in "AC" else "#879eae")
            ax.scatter(row[["seed0", "seed1", "seed2"]], [i]*3, s=26, color=INK, zorder=4)
            ax.text(row["mean"]+.026, i, f"{row['mean']:.4f}", va="center", weight="bold")
        ax.set_yticks(range(4), ["D   Familiar · zero", "C   Familiar · time",
                                 "B   Unfamiliar · zero", "A   Unfamiliar · time"])
        ax.set(xlim=(0,.54), xlabel="Standard MRR     /     dots show individual seeds")

    def gain(ax):
        for j, (effect, color, desc) in enumerate([("A-B", INK, "Unfamiliar alternatives"),
                                                    ("C-D", TEAL, "Familiar alternatives")]):
            for k, gap in enumerate(GAPS):
                row = part(effects, "online", "explore", gap).set_index("effect").loc[effect]
                y = 3-k+.14-j*.28
                ax.barh(y, row["mean"], height=.22, color=color, label=desc if k == 0 else None)
                ax.text(row["mean"]+.002, y, f"{row['mean']:+.3f}", va="center", fontsize=10)
        ax.set_yticks(range(4), labels[:4][::-1])
        ax.set(xlim=(0,.12), xlabel="MRR gained from explicit time features")
        ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=2, frameon=False)

    def uncertainty(ax):
        vals = intervals[intervals.effect.eq("interaction")].set_index("gap")
        ax.axvline(0, color=INK, lw=1)
        for k, g in enumerate(["all"]+GAPS):
            r = vals.loc[g]
            color = TEAL if r.low > 0 else ORANGE
            ax.plot([r.low, r.high], [4-k]*2, color=color, lw=3)
            ax.scatter(r.estimate, 4-k, color=color, edgecolors="white", s=90, zorder=3)
        ax.set_yticks(range(5), (["All eligible"]+labels[:4])[::-1])
        ax.set_xlabel("Extra time benefit with familiar training alternatives (MRR)")

    std = part(cells, "standard")
    online = part(cells, "online", "explore")
    new = online.iloc[0]
    a, b, c, d = online["mean"]
    matched = value("standard_on_online", "explore", "C-A")
    overall = std.set_index("cell")["mean"].idxmax()
    first = online.set_index("cell")["mean"].idxmax()
    n_total = int(std.iloc[0].total)
    n_return = int(part(cells, "standard", "return").iloc[0].total)
    trend = intervals.query("gap == 'week_minus_under_hour' and effect == 'interaction'").iloc[0]
    run = std[["cell", "seed0", "seed1", "seed2", "mean", "sd"]].copy()
    run.columns = ["Model", "Seed 0", "Seed 1", "Seed 2", "Mean", "Sample SD"]
    comparisons = []
    for p, n, title in [("standard","all","Standard · all"), ("standard","explore","Standard · first-time"),
                        ("online","explore","Online · first-time"), ("online","return","Online · repeat"),
                        ("frozen","explore","Frozen · first-time"), ("frozen","return","Frozen · repeat")]:
        row = part(cells, p, n)
        comparisons.append([title, int(row.iloc[0].eligible), *row["mean"], value(p,n,"C-A")])
    comparisons.insert(2, ["Standard · online-eligible first-time", int(new.eligible),
                            *online.matched_standard, matched])
    compare = pd.DataFrame(comparisons, columns=["Task", "Events","A","B","C","D","C − A"])
    by_gap = []
    for label, g in zip(labels, GAPS):
        row = part(cells, "online", "explore", g).iloc[0]
        by_gap.append([label, int(row.eligible), int(row.median_negatives),
                       *[value("online","explore",e,g) for e in ("A-B","C-D","interaction","C-A")]])
    gap_table = pd.DataFrame(by_gap, columns=["Inactivity", "Events", "Median alternatives",
                                              "A − B", "C − D", "Extra gain", "C − A"])
    primary = part(effects,"online","explore")[["effect","seed0","seed1","seed2","mean","sd"]].copy()
    primary.columns = ["Paired effect", "Seed 0", "Seed 1", "Seed 2", "Mean", "SD"]
    peak = gap_table.loc[gap_table["Extra gain"].idxmax(), "Inactivity"]
    positives = int(part(effects, "online", "explore").set_index("effect").loc["interaction", "positive_seeds"])
    end = "week_minus_under_hour"
    adj = adjusted.query("method == 'equal' and metric == 'interaction'").set_index("gap")
    methods = adjusted.query("gap == @end and metric == 'interaction'").set_index("method")
    sizes = weights.index[weights.equal > 0]
    total_selected = int(adj.loc[GAPS, "events"].sum())
    eligible_total = int(new.eligible)
    size_table = exact[exact.negatives.isin(sizes)].pivot(index="gap", columns="negatives",
                                                          values="events").loc[GAPS].copy()
    size_table.columns = [f"{n} wrong" for n in sizes]
    size_table.insert(0, "Inactivity", labels[:4])
    comparison = adjusted.query("method == 'equal'").pivot(index="gap",columns="metric",values="mean")
    comparison = comparison.loc[GAPS, ["C-A","A-B","C-D","interaction"]].copy()
    comparison.insert(0, "Inactivity", labels[:4])
    comparison["95% editor interval for extra gain"] = [
        f"{adj.loc[g,'low']:+.4f} to {adj.loc[g,'high']:+.4f}" for g in GAPS]
    comparison.columns = ["Inactivity", "C − A", "A − B", "C − D", "Extra gain", "95% interval for extra gain"]

    def candidate_plot(ax):
        ax.axvline(0, color=INK, lw=1)
        for i, g in enumerate(GAPS):
            r = adj.loc[g]
            raw = value("online", "explore", "interaction", g)
            ax.plot([r.low, r.high], [3-i]*2, color=TEAL, lw=2)
            ax.scatter(r["mean"], 3-i, color=TEAL, edgecolors="white", s=95, zorder=3,
                       label="Equal counts mix · 95% editor interval" if i == 0 else None)
            ax.scatter(raw, 3-i+.18, marker="D", color=ORANGE, s=35, zorder=4,
                       label="Original events" if i == 0 else None)
        ax.set_yticks(range(4), labels[:4][::-1])
        ax.set(ylim=(-.45,3.6), xlabel="Extra time benefit from training against familiar pages (MRR)")
        ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=2, frameon=False)

    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When does time help? · TGAT on Wikipedia</title>
<style>
body{{margin:auto;max-width:980px;padding:4vw;font:17px/1.55 system-ui;color:{INK}}}
h1{{font-size:clamp(32px,5vw,54px);line-height:1.12;margin:.4em 0}} h2{{line-height:1.25}}
header,section{{padding:22px 0;border-bottom:1px solid {GRID}}}
small,b{{color:{TEAL};font-weight:700}}small{{letter-spacing:.1em}}p{{max-width:78ch}}
figure{{margin:24px 0}}svg{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse;font:15px/1.5 system-ui;font-variant-numeric:tabular-nums}}
td,th{{padding:8px;text-align:right;border-bottom:1px solid {GRID}}}td:first-child,th:first-child{{text-align:left}}th{{background:#edf5f4}}div{{overflow:auto}}
details{{margin:16px 0}}summary{{cursor:pointer;color:{TEAL};font-weight:650}}
@media print{{section,figure,table{{break-inside:avoid}}}}
</style><header><small>TGAT / WIKIPEDIA &nbsp; · &nbsp; 12 RUNS &nbsp; · &nbsp; THREE SEEDS</small>
<h1>When does elapsed time help?</h1>
<p>{overall} leads on the full benchmark. {first} leads when an editor visits a page for the first time and the alternatives are pages they have visited before.</p>
<p>MRR is mean reciprocal rank. A correct page in first place earns 1, second earns ½ and third earns ⅓. Higher is better. Each run contributes equally.</p></header>
<section><small>01 / FULL BENCHMARK</small><h2>Most test events are repeat visits</h2>
<p>Of {n_total:,} edits, {n_return:,} are repeat editor–page pairs. A and B trained against pages the editor had never visited. C and D trained against familiar pages. A and C learned elapsed-time features. B and D had zero time output but retained chronological neighborhoods.</p>
{chart("standard","Standard benchmark",ranking)}<div>{table(run)}</div></section>
<section><small>02 / FIRST-TIME PAIRS</small><h2>Changing the alternatives changes the winner</h2>
<p>Online recency compares the correct page with previously visited pages, updating history strictly after each timestamp. Frozen recency fixes the alternative pool before testing. Both supply the correct page. This measures ranking, not discovery from the whole site.</p>
<div>{table(compare)}</div>
<p>Of {int(new.total):,} first-time pairs, {int(new.eligible):,} from {int(new.sources):,} editors have eligible online alternatives.
On those exact events C minus A is <b>{matched:+.4f}</b> under standard scoring and <b>{c-a:+.4f}</b> with online alternatives. The remaining {int(new.total-new.eligible):,} first-time edits lack prior editor history. The candidate lists differ in size and composition. Compare models within each task.</p></section>
<section><small>03 / ELAPSED TIME</small><h2>Familiar alternatives increase the value of time</h2>
<p>On eligible first-time pairs, turning on explicit time features adds {a-b:.4f} MRR with unfamiliar training alternatives and {c-d:.4f} with familiar ones. The difference between these gains is <b>{(c-d)-(a-b):+.4f}</b>. This interaction is positive in {positives} of 3 seeds.</p>
<div>{table(primary)}</div>
<p>Each contrast is calculated within a seed before averaging. C − A measures the change in the time-enabled model. D − B measures the same change with time output disabled.</p></section>
<section><small>04 / INACTIVITY</small><h2>Largest estimated extra gain · {peak}</h2>
{chart("inactivity","Time benefit by inactivity",gain)}
<div>{table(gap_table)}</div>
<p>The gap is time since the editor’s last edit on any page. The median number of alternatives also falls sharply. The extra gain in the longest gap minus the shortest is {trend.estimate:+.4f} (95% editor interval {trend.low:+.4f} to {trend.high:+.4f}). These slices cannot establish that inactivity alone causes the change.</p></section>
<section><small>05 / UNCERTAINTY</small><h2>How stable is the extra benefit?</h2>
{chart("intervals","Editor bootstrap intervals",uncertainty)}
<p>Dots show the interaction. Lines show 95% percentile intervals from 4,000 paired editor resamples, averaging the same three seeds first. Orange intervals include zero. These intervals describe editor variation conditional on the fitted models. Shared page histories may still create dependencies. Three seeds give limited evidence about training variability.</p>
<details><summary>View intervals and the longest minus shortest gap comparison</summary>
<div>{table(intervals)}</div></details>
</section><section><small>06 / CANDIDATE SIZE</small>
<h2>What changes when the number of alternatives is held constant?</h2>
<p>For the first-time online task we grouped edits by the exact number of incorrect pages.
We kept counts with at least 10 distinct editors in every inactivity band. That leaves
<b>{total_selected:,} of {eligible_total:,} edits ({total_selected/eligible_total:.1%})</b>.
Each retained count gets equal weight in every band. We reused the original ranks and
kept every alternative for each included edit.</p>
<div>{table(size_table)}</div>
<p>The comparison now describes short lists. It excludes many more edits from the
shortest inactivity band than from the longest. Differences in editor behaviour
and the identities of candidate pages can still matter.</p>
{chart("candidate_size","Extra time benefit before and after candidate size adjustment",candidate_plot)}
<div>{table(comparison)}</div>
<p>C − A measures whether training on familiar alternatives helps the time-enabled model.
Extra gain measures how much more explicit time helps with familiar alternatives than
with unfamiliar ones. The first question has a clearer answer across the four bands.</p>
<p>The longest minus shortest difference in extra gain is
<b>{adj.loc[end,'mean']:+.4f}</b> (95% editor interval {adj.loc[end,'low']:+.4f} to {adj.loc[end,'high']:+.4f}).
The interval includes zero. The estimates are exploratory and the intervals are pointwise.
The editor bootstrap keeps the target count mix fixed.</p>
<details><summary>Check other ways to weight candidate counts</summary>
<p>Longest minus shortest extra gain in MRR. The restricted estimate retains the observed mix
in each band. Pooled weights use the combined count frequencies on the same restricted sample.
Overlap weights use all shared counts, weighting each by its smallest band frequency.</p>
<div>{table(pd.DataFrame({"Weighting":["Original","Restricted","Equal","Pooled","Overlap"],
"Difference":methods.loc[["raw","restricted","equal","pooled","overlap"],"mean"].to_numpy()}))}</div>
</details></section><section><small>07 / STUDY NOTES</small>
<p>Only edits with both training alternatives available contributed directly to loss. All events stayed in history. All conditions used the same loss eligibility mask and validation sample. Tests used legacy CPU scoring on all seeds. Seed 2 retained checkpoints selected with joint MPS validation. The other seeds used CPU validation. Results apply to this dataset and protocol.</p>
<p>Generated by <code>make analysis</code>. The accompanying CSV files contain full precision and artifact hashes.</p></section></html>"""
    (out / "index.html").write_text(html)
