# Run `bash docker/phala/glm-5.4/qualify.sh` from a committed Linux/amd64 checkout.
# Release CI supplies the already published manifest digest as its single argument.
set -euo pipefail
recipe=docker/phala/glm-5.4
rev=$(git rev-parse 'HEAD^{commit}')
base=$(python3 "$recipe/image.py" base)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
docker image inspect "$base" >/dev/null 2>&1 || docker pull --quiet --platform linux/amd64 "$base"
if (( $# == 0 )); then
  mkdir "$tmp/context"
  python3 "$recipe/image.py" context "$tmp/context"
  docker build --platform linux/amd64 --network=none --pull=false --provenance=false \
    --build-arg "SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD)" --iidfile "$tmp/iid" "$tmp/context"
  image=$(cat "$tmp/iid")
else
  [[ $# == 1 && $1 =~ ^ghcr\.io/phala-network/sglang@sha256:[a-f0-9]{64}$ ]]
  image=$1
fi
python3 "$recipe/image.py" verify "$image" | tee -a "$summary"
# CPU imports of CUDA-linked vendor extensions need the shipped user-space library.
vendor_ld_path=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$base" | sed -n 's/^LD_LIBRARY_PATH=//p')
run=(docker run --rm --runtime=runc --network=none --pull=never --cpus=4 --memory=12g --pids-limit=1024
     -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e RAYON_NUM_THREADS=2
     -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1
     -e SGLANG_RUST_BUILD_MODE=never -e "LD_LIBRARY_PATH=/usr/local/cuda/compat${vendor_ld_path:+:$vendor_ld_path}")
"${run[@]}" -i --entrypoint python "$image" - <<'PYTHON' | tee -a "$summary"
from importlib.metadata import version

for name, expected in {
    "flashinfer-python": "0.7.8",
    "torch": "2.15.0+cu134",
    "transformers": "5.26.0",
    "xgrammar": "0.2.9",
}.items():
    assert version(name) == expected, (name, version(name))
    print(name, expected)
PYTHON
"${run[@]}" --entrypoint python "$image" -c "import sglang.srt.entrypoints.http_server" >/dev/null
# Capture both file descriptors of the isolated interpreter, including C++ warnings.
if ! "${run[@]}" -i --entrypoint python "$image" - >"$tmp/native.log" 2>&1 <<'PYTHON'
import json

import xgrammar as xgr
from llguidance import LLMatcher, grammar_from
from outlines_core.fsm.json_schema import build_regex_from_schema

marker = "private_native_f98cc5"
compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(list("abc" + marker), stop_token_ids=[2]))
for regex in ("^a$|^b$", "^a$|^b$" + marker):
    compiler.compile_regex(regex)
regex = "a(?=" + marker + ")"
schema = json.dumps({"type": "string", "$ref": "https://example.invalid/" + marker})
grammar_from("regex", regex)
build_regex_from_schema(json.dumps({"type": "string", "pattern": regex}))
for call, value in (
    (compiler.compile_regex, regex),
    (compiler.compile_json_schema, schema),
    (compiler.compile_grammar, "root ::= " + marker),
    (LLMatcher.grammar_from_json_schema, schema),
):
    try:
        call(value)
    except (ValueError, RuntimeError):
        pass
PYTHON
then
  echo "Native grammar privacy probe failed" >&2
  exit 1
fi
test ! -s "$tmp/native.log" || { echo "Unexpected native grammar diagnostics" >&2; exit 1; }
# Mount only Git-exported tests. Runtime imports must come from the image.
unit=test/registered/unit
mapfile -t tests < <(git show "$rev:$recipe/tests.txt" | grep -v '^#')
git archive "$rev" "$unit" docs examples/chat_template | tar -x -C "$tmp"
"${run[@]}" -i -v "$tmp:/repo:ro" -w "/repo/$unit" --entrypoint bash "$image" -s "${tests[@]}" <<'TESTS' | tee -a "$summary"
# Each file gets its own interpreter: several publish process-global configuration.
check() {
  log=$(mktemp)
  eval "args=($1)"
  if python -m pytest -q -rs -p no:cacheprovider "${args[@]}" >"$log" 2>&1; then
    printf '%s: %s\n' "${args[0]}" "$(tail -n 1 "$log")"
  else
    cat "$log"
    return 1
  fi
}
export -f check
printf '%s\0' "$@" | xargs -0 -n 1 -P 3 bash -c 'check "$0"'
TESTS
printf 'Installed image `%s` passed Linux CPU qualification for `%s`.\n' "$image" "$rev" | tee -a "$summary"
printf 'Not covered here: GPU serving, graph capture, LoRA loading and throughput.\n' | tee -a "$summary"
