#!/bin/bash
# Run test dirs on CPU and compare failing test ids against baseline junit dirs.
set -u
usage() {
  cat <<USAGE
usage: $0 [-b BASELINE_DIR]... [-o OUTDIR] [-p PYTHON] [-j JOBS] [-c] TESTPATH...
  -b  baseline junit dir (repeatable; later dirs take precedence); none = every test must pass
  -o  output dir (default /tmp/phala-cpu-check/<HEAD short sha>)
  -p  python (default \$PHALA_PYTHON or ~/.venvs/sglang-cpu-next/bin/python)
  -j  test paths run in parallel (default 4)
  -c  set SGLANG_USE_CPU_ENGINE=1
TESTPATH is relative to the repo root; a path missing there is tried under test/registered/.
USAGE
  exit 2
}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
bases=""; out=""; py=${PHALA_PYTHON:-$HOME/.venvs/sglang-cpu-next/bin/python}; jobs=4
while getopts "b:o:p:j:ch" o; do
  case $o in
    b) bases="$bases:$(cd "$OPTARG" && pwd)" || exit 2 ;;
    o) out=$OPTARG ;;
    p) py=$OPTARG ;;
    j) jobs=$OPTARG ;;
    c) export EXTRA_ENV="${EXTRA_ENV:-} SGLANG_USE_CPU_ENGINE=1" ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] || usage
out=${out:-/tmp/phala-cpu-check/$(git -C "$repo" rev-parse --short HEAD)}
mkdir -p "$out" && out=$(cd "$out" && pwd)
paths=()
for p in "$@"; do
  p=${p%/}
  [ -e "$repo/$p" ] || [ ! -e "$repo/test/registered/$p" ] || p=test/registered/$p
  paths+=("$p")
  rm -f "$out/$(echo "$p" | tr '/' '_').xml"
done
echo "repo=$repo head=$(git -C "$repo" rev-parse --short HEAD) out=$out"
printf '%s\n' "${paths[@]}" | xargs -P "$jobs" -I{} "$here/rundir.sh" "$repo" "$py" "$out" {}
for p in "${paths[@]}"; do cat "$out/$(echo "$p" | tr '/' '_').sum"; done
"$py" "$here/compare.py" "$out" "$bases" "${paths[@]}"
