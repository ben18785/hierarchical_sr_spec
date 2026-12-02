#!/usr/bin/env bash
# Order the mtimes of downloaded datatest files as the Snakemake DAG (upstream first),
# so that --rerun-triggers=mtime treats every downloaded output as up to date.
set -u
groups=(
  "results/datatest/cfg.json"
  "results/datatest/raw/manifest.json results/datatest/r_spec.json"
  "hsr/data/datatest/datasets.csv"
  "results/datatest/design.json hsr/data/datatest/manifest.json"
  "results/datatest/pysr/raw_* results/datatest/priors/*/*"
  "results/datatest/pysr/keys_*"
  "results/datatest/candidates.json.xz"
  "results/datatest/evidence/* results/datatest/scores/* results/datatest/subscores/*/*/* results/datatest/invariant.json"
)
for g in "${groups[@]}"; do
  for f in $g; do [ -e "$f" ] && touch "$f"; done
  sleep 1
done
true
