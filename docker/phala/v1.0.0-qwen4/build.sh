# Run from a committed Linux/amd64 checkout. All qualification runs in Docker.
set -euo pipefail
shared=docker/phala/v1.0.0
recipe=docker/phala/v1.0.0-qwen4
rev=$(git rev-parse 'HEAD^{commit}')
base=$(python3 "$shared/image.py" base)
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

docker image inspect "$base" >/dev/null 2>&1 || docker pull --platform linux/amd64 "$base"
if (( $# == 0 )); then
  mkdir "$tmp/context"
  python3 "$shared/image.py" --qwen4 context "$tmp/context"
  docker build --platform linux/amd64 --network=none --pull=false --provenance=false \
    --build-arg "SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD)" --iidfile "$tmp/iid" "$tmp/context"
  image=$(cat "$tmp/iid")
else
  [[ $# == 1 && $1 =~ ^ghcr\.io/kingsleydon/sglang@sha256:[a-f0-9]{64}$ ]]
  image=$1
  docker pull --platform linux/amd64 "$image"
fi
python3 "$shared/image.py" --qwen4 verify "$image" | tee -a "$summary"

git archive "$rev" "$recipe/qualify.sh" test/registered/unit | tar -x -C "$tmp"
vendor_ld_path=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$base" | sed -n 's/^LD_LIBRARY_PATH=//p')
docker run --rm --runtime=runc --network=none --pull=never --cpus=2 --memory=6g --pids-limit=384 \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e RAYON_NUM_THREADS=2 \
  -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
  -e SGLANG_USE_CPU_ENGINE=1 \
  -e "LD_LIBRARY_PATH=/usr/local/cuda/compat${vendor_ld_path:+:$vendor_ld_path}" \
  -v "$tmp/test/registered/unit:/checks:ro" \
  -v "$tmp/$recipe/qualify.sh:/qualify.sh:ro" -w /checks --entrypoint bash "$image" /qualify.sh | tee -a "$summary"
printf 'SGLang Qwen4 CPU qualification passed for `%s` from `%s`.\n' "$image" "$rev" | tee -a "$summary"
