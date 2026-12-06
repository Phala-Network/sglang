# Run from a committed Linux/amd64 checkout. All qualification runs in Docker.
set -euo pipefail
shared=docker/phala/v1.0.0
recipe=docker/phala/v1.0.0-qwen3.8
rev=$(git rev-parse 'HEAD^{commit}')
base=$(python3 "$shared/image.py" base)
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

docker image inspect "$base" >/dev/null 2>&1 || docker pull --platform linux/amd64 "$base"
if (( $# == 0 )); then
  mkdir "$tmp/context"
  python3 "$shared/image.py" --qwen38 context "$tmp/context"
  docker build --platform linux/amd64 --network=none --pull=false --provenance=false \
    --build-arg "SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD)" --iidfile "$tmp/iid" "$tmp/context"
  image=$(cat "$tmp/iid")
else
  [[ $# == 1 && $1 =~ ^ghcr\.io/kingsleydon/sglang@sha256:[a-f0-9]{64}$ ]]
  image=$1
  docker pull --platform linux/amd64 "$image"
fi
python3 "$shared/image.py" --qwen38 verify "$image" | tee -a "$summary"

mkdir -p "$tmp/fixtures/model" "$tmp/fixtures/adapter"
fetch() {
  local path=$1 digest=$2 url=$3
  curl --fail --silent --show-error --location --retry 2 --max-time 60 "$url" -o "$tmp/fixtures/$path"
  printf '%s  %s\n' "$digest" "$tmp/fixtures/$path" | sha256sum --check --status
}
fetch model/config.json 74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc \
  https://huggingface.co/Qwen/Qwen3.8-27B-FP8/resolve/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a/config.json
fetch adapter/adapter_config.json d716fa478316e84ed9d08875db621c84ec377145297bbb834a338ac5ae0de285 \
  https://huggingface.co/PhalaCloud/Qwen3.8-27B-Uncensored-LoRA/resolve/588752bc181b999247f0e7df578bbc55d2b920e9/adapter_config.json

git archive "$rev" "$recipe/qualify.sh" test/registered/unit | tar -x -C "$tmp"
vendor_ld_path=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$base" | sed -n 's/^LD_LIBRARY_PATH=//p')
docker run --rm --runtime=runc --network=none --pull=never --cpus=2 --memory=6g --pids-limit=384 \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e RAYON_NUM_THREADS=2 \
  -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
  -e SGLANG_USE_CPU_ENGINE=1 -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  -e "LD_LIBRARY_PATH=/usr/local/cuda/compat${vendor_ld_path:+:$vendor_ld_path}" \
  -v "$tmp/fixtures:/fixtures:ro" -v "$tmp/test/registered/unit:/checks:ro" \
  -v "$tmp/$recipe/qualify.sh:/qualify.sh:ro" -w /checks --entrypoint bash "$image" /qualify.sh | tee -a "$summary"
printf 'SGLang Qwen3.8 CPU qualification passed for `%s` from `%s`.\n' "$image" "$rev" | tee -a "$summary"
