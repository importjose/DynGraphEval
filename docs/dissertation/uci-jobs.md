# Phase 3 UCI jobs

On Athene, create a separate checkout to leave running jobs alone. The launcher stages and checks UCI under ~/dyngrapheval-data by default. Omit --submit to preview.

```bash
cd ~/projects/DynGraphEval &&
git fetch origin master &&
git worktree add --detach ../DynGraphEval-uci origin/master &&
ln -s "$PWD/.venv" ../DynGraphEval-uci/.venv &&
cd ../DynGraphEval-uci &&
.venv/bin/python -m scripts.submit_uci pilot --submit
```

The pilot runs A0 for one epoch on 2,000 training events with 12 validation and 12 test events. Check the printed job ID with sacct. After success, submit the 12 TGAT runs covering A through D and seeds 0 through 2.

```bash
cd ~/projects/DynGraphEval-uci &&
.venv/bin/python -m scripts.submit_uci full --submit
```

The launcher requires a verified UCI pilot. For a selective retry, specify cells after full, e.g. full A1 C1 --submit. Pilot and full time limits default to one and eight hours respectively. Override with UCI_TIME. Cluster runtime remains unverified.

## Analysis checks

The official split contains 41,884 training, 8,975 validation and 8,976 test events. The loader zeros the CSV row index feature. A separate AI review checked role IDs, splits and pilot boundaries. It found 8,959 distinct test triples, so pair results by chronological event index. In 8,224 test events the official list misses at least one eligible familiar alternative. Build controlled lists from strict history and rescore missing candidates from checkpoints. The per-run SQLite cache only covers scored queries. The 8,176 eligible combined events measure coverage alone.
