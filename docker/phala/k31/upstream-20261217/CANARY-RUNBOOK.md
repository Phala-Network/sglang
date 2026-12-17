# Kimi K3.1 Pro RC1 on one 8×B300 CVM

Use one isolated test allocation, one operator shell and two successive deployments. A is image4. B is the [published RC1](https://github.com/Phala-Network/sglang/pull/157). The last 15 minutes are reserved for teardown. Plan 90 minutes for A startup and cache population, 20 for A measurements, 90 for B startup including JIT and 25 for B measurements. This assumes a warm model cache or enough throughput to stage about 1.56 TB and load A by minute 90. If either deadline expires, collect the partial record and go straight to teardown. A cold download can exceed this budget.

## 1. Prepare before allocation

Run Bash from this recipe directory on a Linux CPU evaluator with Docker, Git, OpenSSL, GNU timeout, authenticated Phala CLI and the phala-models-compose checkout. Set MODELS to that checkout, NODE_ID to the approved 8-GPU node, and DSTACK_IMAGE to its supported GPU OS image. Keep the private run directory outside Git. Disable shell tracing.

The checked-in canary-compose.yaml is the production template with compose.diff applied. **Deploy only A.yaml and B.yaml generated below.** The template references bare-metal networking, RDMA, the production Mooncake master and host certificates. This renderer reuses the pinned phase-1 CVM downloaders, GPU runtime, private network, health check and authenticated HAProxy gateway. Both arms use local KV, a shared persistent HF snapshot cache and separate /jit mounts. Both keep SGLANG_K3_AR_FUSION=0 and SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND=1. Shared-cache and RDMA acceptance remain separate production-topology gates.

~~~bash
set -euo pipefail
set +x
umask 077
: "${MODELS:?}" "${NODE_ID:?}" "${DSTACK_IMAGE:?}"
RUN=$(mktemp -d /var/tmp/k31-canary.XXXXXXXX)
cp canary-compose.yaml "$RUN/"
git -C "$MODELS" show 0620f580d17cc36e86f213b44615fe56f534529e:research/kimi-k31-pro-uncensored/phase1/docker-compose.yml > "$RUN/phase1.yaml"
cd "$RUN"
RC1='ghcr.io/kingsleydon/sglang:kimi-k31-upstream-20261217-rc1@sha256:e4b13d596cdb3ffe3be5b1dbe819515840a8516c5fbfd6715ce2fe8b6c7e2337'
docker pull "$RC1"
printf 'Private receipts in %s\n' "$RUN"
cpu=(docker run --rm -i --runtime=runc -e NVIDIA_VISIBLE_DEVICES=void --user "$(id -u):$(id -g)" -v "$PWD:/data" -w /data)
"${cpu[@]}" --network none --entrypoint python "$RC1" - <<'PY'
from pathlib import Path
import yaml
base = yaml.safe_load(Path('canary-compose.yaml').read_text())
root = '/var/volatile/dstack/persistent/.cache'
for arm in ('A', 'B'):
    phase = yaml.safe_load(Path('phase1.yaml').read_text())
    image = phase['x-sglang-image'] if arm == 'A' else base['x-sglang-image']
    services = phase['services']
    names = ['model-downloader-k31', 'draft-downloader-k31']
    for name in names:
        services[name]['image'] = image
    engine = services['sglang-k31']
    source = base['services']['sglang-kimi-k3-1-pro']
    args = source['command'].copy()
    del args[args.index('--enable-hierarchical-cache'):args.index('--load-format')]
    del args[args.index('--numa-node'):args.index('--reasoning-parser')]
    args[args.index('--host')+1] = '0.0.0.0'
    args[args.index('--port')+1] = '30000'
    args = [arg.replace('/opt/phala/hf/', '/root/.cache/huggingface/') for arg in args]
    env = {k: v for k, v in source['environment'].items()
           if not k.startswith(('MOONCAKE_', 'MC_', 'HF_', 'SGLANG_NUMA_', 'SGLANG_CRASH_ON_NUMA'))}
    env.update(HF_HOME='/root/.cache/huggingface', HF_HUB_OFFLINE='1',
               HF_MODULES_CACHE='/jit/huggingface/modules', NVIDIA_VISIBLE_DEVICES='all',
               NVIDIA_DRIVER_CAPABILITIES='compute,utility')
    jit = 'jit-image4' if arm == 'A' else 'jit-upstream-20261217'
    engine.update(image=image, entrypoint=[], command=args, environment=env,
                  depends_on={name: {'condition': 'service_completed_successfully'} for name in names},
                  volumes=[root+'/huggingface:/root/.cache/huggingface:ro', root+'/'+jit+':/jit'])
    proxy = services['haproxy-k31']
    proxy['environment']['HAPROXY_CONFIG_REV'] = 'k31-' + arm
    config = phase['configs']['haproxy-config-k31']['content']
    config = config[:config.index('\nbackend status_backend')] + config[config.index('\nresolvers docker'):]
    config = '\n'.join(line for line in config.splitlines() if 'use_backend status_backend' not in line)
    config = config.replace('    default_backend sglang_backend',
                            f'    http-response set-header X-K31-Arm {arm}\n    default_backend sglang_backend')
    assert 'X-K31-Arm' in config
    doc = dict(services={k: services[k] for k in names + ['sglang-k31','haproxy-k31']},
               networks=phase['networks'], configs={'haproxy-config-k31': {'content':config+'\n'}})
    Path(arm+'.yaml').write_text(yaml.safe_dump(doc, sort_keys=False))
PY
for spec in canary-compose.yaml A.yaml B.yaml; do
  "${cpu[@]}" --network none -e TOKEN=validation-only --entrypoint docker docker:29-cli compose -f "$spec" config --quiet
done
"${cpu[@]}" --network none --entrypoint ffmpeg "$RC1" -hide_banner -loglevel error -f lavfi -i color=red:s=320x240:r=8:d=2 -f lavfi -i color=blue:s=320x240:r=8:d=2 -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0' -c:v libx264 -pix_fmt yuv420p clip.mp4
~~~

## 2. Prepare a repeatable client

This follows the [phase-2 performance probe](https://github.com/Phala-Network/phala-models-compose/blob/0620f580d17cc36e86f213b44615fe56f534529e/research/kimi-k31-pro-uncensored/phase2/probe.py) with 16 warm-ups and three fixed 64-request windows at concurrency 16. Native generation exposes the DFLASH verification counts. Use the same evaluator, clip and prompts for both arms. Run all commands in this shell.

~~~bash
cat > check.py <<'PY'
import base64
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import requests

arm = sys.argv[1]
origin = os.environ['ORIGIN'].rstrip('/')
assert arm in ('A', 'B') and origin.startswith('https://')
model = 'moonshotai/kimi-k3.1-pro'
headers = {'Authorization': 'Bearer ' + os.environ['TOKEN']}


def call(path, body=None, timeout=180):
    response = requests.request('GET' if body is None else 'POST', origin + path,
                                headers=headers, json=body, timeout=timeout, allow_redirects=False)
    response.raise_for_status()
    assert response.status_code == 200 and response.headers.get('X-K31-Arm') == arm, path
    return response


def ready():
    call('/ready', timeout=10)
    info = call('/server_info', timeout=15).json()
    assert info['tp_size'] == 8 and info['max_running_requests'] == 16
    assert info['speculative_algorithm'] == 'DFLASH' and info['speculative_dflash_block_size'] == 4
    assert info['model_path'].endswith('6d0a0202956796543364d666ab19c6ad1a494ee1')
    assert info['speculative_draft_model_path'].endswith('d0d8bc2e3c6d0a195d2e00a49017e71ca8d881f1')
    assert any(row['id'] == model for row in call('/v1/models').json()['data'])


while time.time() < int(os.environ['READY_BY']):
    try:
        ready()
        break
    except (requests.RequestException, AssertionError, KeyError):
        time.sleep(15)
else:
    raise SystemExit('Readiness deadline exceeded')
print(arm, 'ready', time.time(), flush=True)


def generate(prompt, length, scores=False):
    body = dict(text=prompt, sampling_params=dict(temperature=0, max_new_tokens=length,
                                                ignore_eos=True), return_logprob=scores)
    data = call('/generate', body).json()
    meta = data['meta_info']
    assert meta['completion_tokens'] == length and meta['finish_reason']['type'] == 'length'
    return data


def chat(content, **extra):
    body = dict(model=model, messages=[dict(role='user', content=content)], temperature=0,
                max_tokens=1024, chat_template_kwargs=dict(thinking=False), **extra)
    result = call('/v1/chat/completions', body).json()
    assert result['choices'][0]['finish_reason'] in ('stop','tool_calls')
    return result


prompts = [f'Question {i}: What is {i} plus 5? Answer with only a number. Answer:'
           for i in range(1, 33)]
greedy = []
for prompt in prompts:
    meta = generate(prompt, 1, True)['meta_info']
    score, token = meta['output_token_logprobs'][0][:2]
    assert math.isfinite(score)
    greedy.append([token, score])

schema = dict(type='object', properties={'city':dict(type='string')}, required=['city'])
tool = dict(type='function', function=dict(name='weather', description='Get weather', parameters=schema))
for city in ['Paris', 'Tokyo', 'Seattle']:
    response = chat('Call weather once for '+city+'. Use the exact city name.',
                    tools=[tool], tool_choice='required')
    calls = response['choices'][0]['message']['tool_calls']
    assert len(calls) == 1 and calls[0]['function']['name'] == 'weather'
    assert json.loads(calls[0]['function']['arguments']) == {'city':city}

clip = Path('clip.mp4').read_bytes()
url = 'data:video/mp4;base64,' + base64.b64encode(clip).decode()
video = chat([dict(type='text', text='Name the two screen colors in chronological order.'),
              dict(type='video_url', video_url=dict(url=url, fps=1, max_frames=4))])
colors = video['choices'][0]['message']['content'].lower()
assert 0 <= colors.find('red') < colors.find('blue')
needle = 'Verification code is 972614.'
long_prompt = needle + ' garden' * 70000 + ' What was the verification code? Answer with digits only.'
long_result = chat(long_prompt)
size = long_result['usage']['prompt_tokens']
assert size >= 65536 and '972614' in long_result['choices'][0]['message']['content']


def request(i):
    start = time.monotonic()
    prompt = f'Example {i}. Write a detailed guide to measuring ocean temperature.\n'
    meta = generate(prompt, 256)['meta_info']
    assert meta['spec_verify_ct'] > 0
    return time.monotonic() - start, meta['spec_verify_ct']


windows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
    list(pool.map(request, range(16)))
    for window in range(3):
        offset = 16 + window * 64
        start = time.monotonic()
        rows = list(pool.map(request, range(offset, offset + 64)))
        elapsed = time.monotonic() - start
        seconds, verifies = zip(*rows)
        windows.append(dict(tps=64*256/elapsed, p95=sorted(seconds)[60],
                            acceptance=64*256/sum(verifies)))
        print(arm, windows[-1], flush=True)
ready()
summary = {key: statistics.median(row[key] for row in windows) for key in windows[0]}
record = dict(greedy=greedy, windows=windows, summary=summary, context=size,
              clip=hashlib.sha256(clip).hexdigest(), tools=3, video='red-blue', end=time.time())
Path(arm+'.json').write_text(json.dumps(record, indent=2))
assert 1 < summary['acceptance'] <= 4.1
if arm == 'B':
    baseline = json.loads(Path('A.json').read_text())
    assert record['clip'] == baseline['clip'] and size == baseline['context']
    for i, ((ta, sa), (tb, sb)) in enumerate(zip(baseline['greedy'], greedy, strict=True)):
        assert ta == tb and abs(sa-sb) <= 0.1, ('greedy', i)
    prior = baseline['summary']
    assert summary['acceptance'] >= 0.95 * prior['acceptance']
    assert summary['tps'] >= 0.95 * prior['tps']
    assert summary['p95'] <= 1.10 * prior['p95']
print(arm, 'PASS', summary)
PY
sha256sum A.yaml B.yaml check.py clip.mp4 > inputs.sha256
~~~

## 3. Deploy image4 and revoke grants immediately

Generate one random gateway credential for the pair. Keep the credentials and raw deployment receipts private. Never print the interpolated Compose. Start a separate four-hour operator timer now. On failure, use section 6 even if the shell exits.

~~~bash
TOKEN=$(openssl rand -hex 32)
export TOKEN
printf 'TOKEN=%s\n' "$TOKEN" > node.env
START=$(date +%s)
echo "$START" > start.epoch
phala deploy --profile phala --name kimi-k31-ab-$(date +%s) --instance-type b300.8g --node-id "$NODE_ID" \
  --image "$DSTACK_IMAGE" --fs zfs --kms phala --disk-size 4096G --no-public-logs --no-public-sysinfo --no-listed \
  -c A.yaml -e node.env --json > deploy-A.json
read -rp 'New test CVM ID from the deployment receipt or Cloud dashboard: ' CVM
: "${CVM:?}"
echo "$CVM" > cvm.id
clear_grants() {
  phala ssh-keys show "$CVM"
  while read -rp 'Granted user nickname (empty only when no grants remain): ' GRANTED_USER; do
    if [[ -z "$GRANTED_USER" ]]; then break; fi
    phala ssh-keys revoke "$CVM" "$GRANTED_USER"
    phala ssh-keys show "$CVM"
  done
  phala ssh-keys show "$CVM"
  read -rp 'Confirm the listing has zero grants by typing zero: ' confirmation
  [[ "$confirmation" == zero ]]
}
clear_grants
phala cvms get "$CVM" --json > cvm-A.json
~~~

Confirm the ID, node and eight B300s against the deployment receipt. Revoke every automatic grant before the next boot. If a grant remains, stop here and resolve it before any restart. Obtain the HTTPS gateway origin for port 8000 from this CVM's Cloud networking view. Enter the exact trusted origin without /v1. Authentication is through the gateway only.

## 4. Ready checks and paired runs

The client polls /ready, /server_info and /v1/models every 15 seconds and requires the matching gateway arm header, both pinned weight revisions, TP8, running 16 and DFLASH block 4. Confirm the dashboard shows the requested deployment completed before each measurement. Keep the same CVM and persistent disk on update.

~~~bash
read -rp 'HTTPS gateway origin for this test CVM on port 8000: ' ORIGIN
export ORIGIN
run_arm() {
  local arm=$1 ready_min=$2 end_min=$3
  local remaining=$((START + end_min * 60 - $(date +%s)))
  (( remaining > 0 )) || return 1
  sha256sum -c inputs.sha256
  timeout --kill-after=30s "${remaining}s" "${cpu[@]}" --entrypoint python -e TOKEN -e ORIGIN \
    -e READY_BY=$((START + ready_min * 60)) "$RC1" check.py "$arm" | tee "$arm.log"
}
run_arm A 90 110
clear_grants
phala deploy --cvm-id "$CVM" -c B.yaml -e node.env --json > deploy-B.json
clear_grants
phala cvms get "$CVM" --json > cvm-B.json
run_arm B 200 225
~~~

## 5. Pass gates and evidence

These are proposed screening thresholds for this single A/B. Require both PASS lines and all gates. Treat any HTTP failure during measurement, engine restart, OOM, missing metric or timeout as a failed or incomplete run. Preserve every window.

| Check | Threshold |
| --- | --- |
| Greedy | All 32 first-token IDs match at temperature zero. Absolute selected-token log probability difference ≤0.10 for each prompt. |
| Tools | Three of three responses each contain exactly one weather call with the expected city and valid JSON. |
| Video | Same four-second synthetic MP4, 1 fps, four-frame cap. Both identify red before blue. |
| Long context | At least 65,536 reported input tokens, identical count and correct code recall on both arms. |
| DFLASH | Every measured request has positive verify count. Median window tokens per verify exceeds 1 and reaches at least 95% of A. |
| Throughput | 192 measured responses per arm, 256 generated tokens each. Median output tokens/s ≥95% of A and median window p95 latency ≤110% of A. |

Record both image digests, node and OS, driver, cold/warm status, activation and readiness times in Pacific time, any fallback or restart, deployment IDs, hashes, A.json, B.json and both logs in the private test record. Report the ratios and first failed assertion. The full [GPU plan](GPU-QUALIFICATION.md) covers rollout, cache pressure, longer context, flag experiments and rollback.

## 6. Teardown on success, timeout or failure

Return to the private run directory if the shell exited. Verify the test CVM ID against deploy-A.json and its dashboard entry before deletion. If creation timed out, look up the unique allocation before retrying. Keep the evidence and remove the temporary credential.

~~~bash
CVM=$(cat cvm.id)
phala cvms get "$CVM" --json > cvm-final.json
phala cvms stop "$CVM"
phala cvms delete "$CVM"
unset TOKEN
rm -- node.env
TZ=America/Los_Angeles date > stopped.txt
~~~

Confirm the dashboard shows the allocation released and record billed time. If deletion fails, keep it stopped and complete deletion for the same ID.
