#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
recipe=docker/phala/k31/upstream-20261217
context=$(mktemp -d "$recipe/context.XXXXXXXX")
trap 'rm -rf -- "$context"' EXIT
upstream=f9a30d615561d3471e2cd4f1a43de3cdd1f64f61
image4=308921ab7f196ce41e866b878aa6c8565a982033

git archive "$upstream" | tar -x -C "$context"
sed -i \
    -e 's/cudnn-devel-ubuntu24.04 AS/cudnn-devel-ubuntu24.04@sha256:4862208a2c62238d7b8dd26e525293d5fce4b35c4b3ae90407e75057d669346c AS/g' \
    -e 's/uv:${UV_VERSION} AS/uv@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9 AS/' \
    "$context/docker/Dockerfile"
docker build --platform linux/amd64 --target framework_final --build-arg BRANCH_TYPE=local \
    --build-arg ENABLE_SGL_NVIDIA_MEGA=0 --build-arg SGLANG_BUILD_COMMIT="$upstream" \
    -t k31-upstream:build-20261217 -f "$context/docker/Dockerfile" "$context"
git archive "$image4" python/sglang/srt/multimodal/kimi_k31_hf \
    python/sglang/srt/utils/hf_transformers/kimi_k31.py \
    docker/phala/k31/{install_native.py,native-client.json,check_fastsafetensors.py,fastsafetensors-requirements.txt} \
    test/registered/unit/mem_cache/test_mooncake_store_config.py | tar -x -C "$context"
mv "$context/python/sglang/srt/"{utils/hf_transformers,hf_transformers}/kimi_k31.py
for change in "$recipe"/*.patch; do
    patch --batch --forward --fuzz=0 -d "$context" -p1 < "$change"
done
cp "$recipe"/{test_*.py,qualify_installed.py} "$context/docker/phala/k31/"
gh release download phala-v0.3.13.post1-k31-client-1 -R Phala-Network/Mooncake \
    -p native-client.tar.gz -p cpu_smoke.py -D "$context/native"
docker build --platform linux/amd64 -t k31-upstream:candidate-20261217 \
    -f "$recipe/Dockerfile" "$context"
docker run --rm -i --network none --runtime=runc -e NVIDIA_VISIBLE_DEVICES=void \
    -v "$PWD/$recipe/native-lock.json:/lock.json:ro" --entrypoint python \
    k31-upstream:candidate-20261217 - /lock.json < "$recipe/native_lock.py"
