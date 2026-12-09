#!/bin/bash
# usage: rundir.sh <worktree> <venv-python> <outdir> <testpath...>
# env: EXTRA_ENV (extra VAR=value pairs), DIR_TIMEOUT (secs per dir, default 900)
wt=$1; py=$2; out=$3; shift 3
for d in "$@"; do
  tag=$(echo "$d" | tr '/' '_')
  if [ ! -e "$wt/$d" ]; then echo "$d MISSING" > "$out/$tag.sum"; continue; fi
  start=$(date +%s)
  # shellcheck disable=SC2086
  ( cd "$wt" && env PYTHONPATH=python $EXTRA_ENV timeout "${DIR_TIMEOUT:-900}" "$py" -m pytest "$d" -q -rfE --no-header -p no:cacheprovider \
      --continue-on-collection-errors --timeout 120 --junitxml="$out/$tag.xml" > "$out/$tag.log" 2>&1 )
  rc=$?
  echo "$d rc=$rc secs=$(( $(date +%s) - start )) :: $(grep -E '^(=+ )?[0-9]+ (passed|failed|error|skipped)|no tests ran|^=+ .* in [0-9.]+s' "$out/$tag.log" | tail -1)" > "$out/$tag.sum"
done
