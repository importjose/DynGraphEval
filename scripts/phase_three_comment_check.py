"""Independent strict recurrence check using first timestamps for directed pairs."""
import numpy as np
import pandas as pd

from scripts.phase_three import DATA, OUT, require


def main():
    df = pd.read_csv(DATA / "phase3/comment.csv", usecols=[0, 1, 2], dtype=np.int64)
    first = df.groupby(["src", "dst"], sort=False).ts.transform("min")
    repeats = (first < df.ts).to_numpy()
    loops = (df.src == df.dst).to_numpy()
    train, valid = np.quantile(df.ts, [.7, .85])
    support = pd.read_csv(OUT / "support.csv")
    results = []
    for label, mask in [("validation", (df.ts > train) & (df.ts <= valid)), ("test", df.ts > valid)]:
        cohort = support[(support.dataset == "comment") & (support.split == label) & support.repeat]
        require(repeats[mask].sum() == cohort.outcomes.item(), "Repeat count mismatch")
        for group, rows in [("all", mask), ("self", mask & loops), ("other", mask & ~loops)]:
            results.append(dict(split=label, group=group, events=int(rows.sum()),
                                returns=int(repeats[rows].sum()), share=repeats[rows].mean()))
    pd.DataFrame(results).to_csv(OUT / "comment_check.csv", index=False)


if __name__ == "__main__":
    main()
