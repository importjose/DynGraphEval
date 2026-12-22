# Comment TGAT jobs on Athene

The [Phase 3 plan](phase-3-plan.md) uses four conditions and seeds 0, 1 and 2. A and B train against unfamiliar alternatives, C and D against familiar ones. B and D zero the time encoder. The TGAT launcher uses one GPU per job. TGN is a separate experiment.

## Start with one pilot

From the login node, use a separate checkout while the Reviews jobs are active. This reuses the existing CUDA environment. Run these setup commands once.

```bash
cd ~/projects/DynGraphEval
git fetch origin master
git worktree add --detach ../DynGraphEval-comment origin/master
ln -s "$PWD/.venv" ../DynGraphEval-comment/.venv
cd ../DynGraphEval-comment
.venv/bin/python -m scripts.submit_comment pilot --submit
```

Without `--submit` the launcher only prints the plan. With it, the launcher checks Slurm via `sbatch --test-only` and downloads the official TGB archive on the login node if needed (about 1.7 GB compressed, 4.9 GB extracted). Ensure adequate shared quota for processed data, training artifacts and per-event results. The first pilot also builds the full processed cache on a compute node. Avoid changing the checkout while jobs are pending.

The default A0 pilot trains one epoch on 100,000 events and uses 1,000 each for validation and test, extending through equal timestamps. It still loads the full graph and negative sets. Scores from this truncated run are diagnostic only. The shared worker writes a mode marker, metrics, checkpoint, sampling receipt and local MLflow store per job. The launcher prints a batch directory containing jobs.tsv and Slurm logs. Inspect the job ID reported there.

```bash
sacct -j JOB_ID -o JobID,State,Elapsed,MaxRSS,ExitCode
cat ~/dyngrapheval-data/runs/tgbl-comment/tgat/seed0/JOB_ID/status
```

## Scale up after measuring resources

Defaults are longq7-mri, one V100, four CPUs, 128 GB host memory and four hours for the pilot or 24 hours for production. These are unverified starting requests. Override with COMMENT_PARTITION, COMMENT_GPU, COMMENT_ACCOUNT, COMMENT_MEM, COMMENT_TIME and DATA_DIR. Check partition limits, elapsed time per training batch, validation cost, MaxRSS and scratch space. A 31-million-event training split with up to 50 epochs and patience 5 may exceed a single allocation. Pilot success alone does not establish full runtime. Consider one full cell before scaling.

```bash
cd ~/projects/DynGraphEval-comment
# Choose one command. The grid includes A0.
.venv/bin/python -m scripts.submit_comment full A0 --submit
.venv/bin/python -m scripts.submit_comment full --submit
```

Production requires a completed pilot with verified outputs and processed cache files. Full training validates one intact batch per 20 and scores the whole test split. Submissions are independent. If submission stops or a job times out, check jobs.tsv and squeue before retrying only the missing cells, e.g. `full B1 D2 --submit`. The launcher does not deduplicate against previous submissions.

The official py-tgb Comment reader takes fields four and five from the six-column CSV as features, scaling the fourth by 5,000. Those headers are subreddit and num_words. Keep this standard loader consistent across architectures and avoid interpreting these as word count and score. Training and evaluation both use the package loader.

## Verification

Run `make test` for simulated queue checks. With the local Comment audit CSV, `bash scripts/comment_cpu_check.sh` exercises training and evaluation in a temporary directory with the first 3,000 rows, adjusted fixture counts and synthetic alternatives. It does not verify Athene resources or official negative files. An independent simulated AI review flagged concurrent cache writers and premature full submissions. Pilot jobs now use a shared lock and the launcher checks successful pilot status, identity, event counts and the per-event digest.
