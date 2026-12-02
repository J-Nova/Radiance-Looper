# Radiance Looper

Radiance Looper runs [alesha-pro's Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
adapter on [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.4.1, the C++/HIP inference server for AMD GPUs,
with [StillDeadcode's IQR-V4 container](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) of
Qwen3.8-Flash-Next. The adapter (268 MB) makes the model run its core layers 16-31 more than once per token
("T passes"). The container is not modified, the adapter stays a separate file, and T=1 is exactly the stock model.
This repository is a branch of Radiance (releases on `main`, tagged `baseline-N`); it is not affiliated with or endorsed by the Radiance
authors, alesha-pro or Qwen.

## What works

Every cell is from a recorded test on 4x Radeon AI PRO R9700; nothing here is claimed beyond what was measured.
**Tested OK**: tested and correct. **Tested, see note**: tested with a limit, see the notes below the table.
**Not tested**: may work, unknown. **Not supported**: cannot work on this hardware.

| Capability | T=1 | T=2 | T=3 | How it was tested |
|---|---|---|---|---|
| Text chat | Tested OK | Tested OK | Tested OK | T=1: token ids identical to stock Radiance (8 prompts, TP2 and TP4). T=2/T=3: the loop's values match a Python reference of alesha's model within 1 bf16 unit; fluent, correct answers |
| Reasoning effort `medium` | Tested OK | Tested OK | Tested OK | The accuracy runs below (GPQA + AIME, TP2) |
| Reasoning effort `xhigh` | pending | pending | pending | Stage 9 (AIME + LiveCodeBench at 24K, TP4) |
| Images (simple questions, TP4) | Tested OK | Tested OK | Not tested | 12 generated images (text, counting, bar charts, colors/positions) x 3 seeds: 36/36 at T=1 and T=2, no answer differs |
| Video | Not tested | Not tested | Not tested | |
| Refusal control vector (uncensored mode) | Not tested | Tested, see note [1] | Not tested | 15 harmful + 5 harmless prompts, vector off vs on |
| MTP speculation, depth 4 | Tested OK | Tested OK | Tested, see note [2] | Draft acceptance 0.62 / 0.66 / 0.71 (TP2); T=2 with speculation against without it: same mismatch rate and margins as T=1 |
| Prefix cache | Tested OK | Tested OK | Tested OK | A conversation restored from the cache (4,096 tokens) gives the same token ids as a cold run (TP2; T=1 also TP4) |
| 8 concurrent users | Tested OK | Tested OK | Tested OK | Accuracy runs at 8 concurrent requests; 32 of 32 concurrent T=2 requests answered; speed runs at 8 users, TP2 and TP4 |
| TP2 (2 cards, experts partly in RAM) | Tested OK | Tested OK | Tested OK | Every test above unless marked TP4 |
| TP4 (4 cards, every expert in VRAM) | Tested OK | Tested OK | Tested OK | T=1 token-identical to stock (8 prompts); T=2/T=3 3 of 3 coherent and correct; speed; images. Accuracy: stage 9 (pending) |
| Context length | Tested, see note [3] | Tested, see note [3] | Tested, see note [3] | Prompts up to 16K tokens (speed runs); answers checked up to a 5.5K-token prompt |
| Math accuracy (GPQA-Diamond 50 + AIME 2025 30, 8K cap) | Tested OK | Tested OK | Tested OK | 42 + 20 / 41 + 22 / 39 + 21 right (TP2, medium); see Status |
| Code (LiveCodeBench) | pending | pending | pending | Stage 9 (40 problems, 24K cap, TP4) |
| Tool calling, structured output | Not tested | Not tested | Not tested | |
| TP1 (one card) | Not supported | Not supported | Not supported | The container is 113 GiB; one card has 32 GiB |

[1] T=2 only: refusals on harmful prompts fall from 15 of 15 to 0 of 15; harmless prompts 0 of 5 refused before and
after; answers stay fluent (2 of 15 open with a caveat, then help). Accuracy with the vector on is not measured.
[2] T=3 at depth 4: speed and draft acceptance measured; its answers were checked (accuracy runs) at the earlier depth 3.
[3] The longest prompt run was 16K tokens (speed runs, every T, TP2 and TP4); correctness and long-context recall were
checked on a 5.5K-token prompt; answers ran to 8K tokens. The configured maximum (220,000 at TP2, 131,072 at TP4) is
not exercised. TP4's KV cache is sized for 8 sequences at 131,072 tokens each.

## Install

### 1. Prerequisites

Tested with exactly these; other versions may work but are untested.

| | Version |
|---|---|
| OS | Linux (tested: Ubuntu, kernel 7.0, `amdgpu` driver) |
| GPU | AMD RDNA4 `gfx1201`: 2x (TP2) or 4x (TP4) Radeon AI PRO R9700, 32 GiB each |
| Host RAM | 121 GiB tested with TP2 (experts that do not fit in VRAM are served from RAM) |
| ROCm | **10.2.0** |
| Host compiler | **gcc-14 / g++-14** (14.3) |
| CMake | 3.21 or newer (tested 4.2.3) |
| Ninja | tested 1.13.2 |
| git, Python 3 + `huggingface_hub` (for `hf`) | any recent |
| Disk | 114 GiB free for the container and the adapter |

Firmware: enable **Above 4G Decoding** and **Resizable BAR**.

```sh
pip install -U "huggingface_hub[cli]"      # provides the hf command
```

### 2. Clone

Clone the full history (no `--depth`): the separation check needs the Radiance 2.4.1 base commit.

```sh
git clone https://github.com/adamczhang/Radiance-Looper.git
cd Radiance-Looper
git checkout main
```

### 3. Configure and build

Set `ROCM` to your ROCm 10.2 install (commonly `/opt/rocm-10.2` or `/opt/rocm`):

```sh
export ROCM=/opt/rocm-10.2
export PATH=$ROCM/bin:$PATH ROCM_PATH=$ROCM

cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DRAD_HIPCC=$ROCM/bin/hipcc \
  -DRAD_HIP_RUNTIME=$ROCM/lib/libamdhip64.so \
  -DRAD_HSA_RUNTIME=$ROCM/lib/libhsa-runtime64.so \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build
ctest --preset fast                       # optional: the fast test tier, should all pass
```

The build puts the binary in `build/bin/radiance` and the plugins in `build/radiance_home`, including
`architectures/qwen4exp_fp8.so` (with the loop) and `kernels/loopk.so` (the loop's kernels).

### 4. Download the container and the adapter

Neither is in this repository. The paths below are used in every later step; change them consistently if you put
the files elsewhere.

```sh
hf download StillDeadcode/qwen3.8-next-flash-iqr-v4 \
    --local-dir ~/models/qwen3.8-next-flash-iqr-v4            # 113 GiB
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
    --local-dir ~/models/Looped-Qwen3.8-Flash-Next             # 268 MB
```

### 5. Make the model folder

A folder of its own, outside the clone, with a symlink to the container. The downloaded folder stays untouched.

```sh
mkdir -p ~/models/qfn-looper
ln -s ~/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad ~/models/qfn-looper/
```

Optional, the refusal control vector (Radiance ships it; it is loaded but off until a request asks for it). Run from
the clone:

```sh
cp data/vectors/qwen4exp-control-vector.gguf ~/models/qfn-looper/qwen3.8-next-flash-iqr-v4.control-vector.gguf
cp data/vectors/qwen4exp-control-vector.json ~/models/qfn-looper/qwen3.8-next-flash-iqr-v4.control-vector.json
cp data/vectors/LICENSE.qwen-community-1.0.txt ~/models/qfn-looper/
```

### 6. Write the config

These are the configs every number in this README was measured with; only the port, the served name, the model path
and the card numbers are local. Save as `~/models/qfn-looper/qfn-tp2.yaml` and replace `YOU` with your user name (give
`model:` as an absolute path).
`cards: [0, 1]` are the first two GPUs; list the two you want. Check the server's startup lines
(`card 0000:xx:00.0  rank N`) to see which cards it serves on. Radiance's offline modes (`diagnose`, KL scoring,
calibration) ignore `cards:` and take the first visible cards. For those, choose the cards with
`ROCR_VISIBLE_DEVICES` (for example `ROCR_VISIBLE_DEVICES=0,2`, or GPU UUIDs from `rocminfo`).

```yaml
server:
  host: "127.0.0.1"
  port: 8000
cards: [0, 1]
memory:
  gpu-headroom-mib: 96
models:
  qfn-looper:
    model: "/home/YOU/models/qfn-looper/qwen3.8-next-flash-iqr-v4.rad"
    # control-vector: off          # optional, only with the sidecar from step 5 (not in the measured runs)
    tp: 2
    tp-wire: wht6
    max-num-seqs: 8
    max-model-len: 220000
    placement: expert_tiered
    ngram-placement: ram
    vision-tower-placement: ram
    host-pool-mib: 12288
    kv-cache-dtype: i8
    prefix-cache-mib: 16384
    prefix-cache-ttl: 0
    checkpoint-policy: geometric-backoff
    checkpoint-slots: 40
    draft-window: adaptive
    max-num-batched-tokens: 2048
    draft-coupling: on
    reasoning-effort: medium
    reasoning-effort-map: high=xhigh
    temp: 0.7
    top-k: 20
    top-p: 0.95
    min-p: 0.05
    num-speculative-tokens: 4
```

For **TP4 with every expert in VRAM** (four 32 GiB cards), save this as `~/models/qfn-looper/qfn-tp4.yaml`. It
differs from TP2 in `cards`, `scheduler`, `tp`, `max-model-len`, `placement` and `host-pool-mib`:

```yaml
server:
  host: "127.0.0.1"
  port: 8000
cards: [0, 1, 2, 3]
memory:
  gpu-headroom-mib: 96
scheduler:
  load-timeout: 900s
models:
  qfn-looper:
    model: "/home/YOU/models/qfn-looper/qwen3.8-next-flash-iqr-v4.rad"
    # control-vector: off          # optional, only with the sidecar from step 5 (not in the measured runs)
    tp: 4
    tp-wire: wht6
    max-num-seqs: 8
    max-model-len: 131072
    placement: all_vram
    ngram-placement: ram
    vision-tower-placement: ram
    host-pool-mib: 4096
    kv-cache-dtype: i8
    prefix-cache-mib: 16384
    prefix-cache-ttl: 0
    checkpoint-policy: geometric-backoff
    checkpoint-slots: 40
    draft-window: adaptive
    max-num-batched-tokens: 2048
    draft-coupling: on
    reasoning-effort: medium
    reasoning-effort-map: high=xhigh
    temp: 0.7
    top-k: 20
    top-p: 0.95
    min-p: 0.05
    num-speculative-tokens: 4
```

### Default settings explained

Each key's meaning is from Radiance's own option help (`core/config.cpp`) and `docs/GUIDE.md`; the reasons are from
this project's measurements.

| Key | TP2 | TP4 | What it does, and why this value |
|---|---|---|---|
| `server.host` | `127.0.0.1` | same | Listen address. Loopback only: other machines cannot reach the server until you change it. |
| `server.port` | `8000` | same | Listen port. |
| `cards` | `[0, 1]` | `[0, 1, 2, 3]` | The GPUs to serve on, by index. The TP2 numbers were measured on two cards on PCIe 5.0 x8 links; TP4 adds two cards on x4 links. |
| `memory.gpu-headroom-mib` | `96` | same | VRAM left unclaimed on every card (Radiance's default). |
| `scheduler.load-timeout` | (default 300 s) | `900s` | How long the server waits for a model to load. The TP4 config gives the four-card load more room than the default. |
| `models.qfn-looper` | | | The served model name: clients send it as `"model"`. |
| `model` | | | Path of the container, the symlink in the model folder (the control-vector sidecar, if any, sits beside it). |
| `control-vector` | not set | not set | Unset (`disabled`) loads nothing. `off` loads the sidecar and a request turns it on with `"control_vector": true`. Left out of the measured runs. |
| `tp` | `2` | `4` | Tensor-parallel ranks, one a card. |
| `tp-wire` | `wht6` | same | The cross-card all-reduce payload: `wht6` is a lossy, smaller wire (rotated 6-bit at 2 ranks, tiered int8 at 4) instead of the exact default. Every test here, the T=1 identity to stock included, ran with it. |
| `max-num-seqs` | `8` | same | The most sequences one step carries: 8 users at once (the "8 users" speed column). |
| `max-model-len` | `220000` | `131072` | Context bound per sequence. TP2's 220,000 is carried over from the stock TP2 config; not exercised beyond 16K. TP4 uses 131,072 so the KV cache for 8 sequences at that length fits beside every expert: 7.8 GiB a card. Only 16K has been exercised (see What works). |
| `placement` | `expert_tiered` | `all_vram` | TP2's 64 GiB of VRAM cannot hold the 113 GiB container: routed experts spill to pinned host RAM and hot ones move into VRAM by use. TP4's 128 GiB holds every weight in VRAM, so nothing streams. |
| `ngram-placement` | `ram` | same | The 47.7 GiB n-gram embedding table is copied into pinned host memory at load, which the cards read, keeping VRAM for weights and KV. |
| `vision-tower-placement` | `ram` | same | The vision tower lives in pinned host memory and is read over the link once an image; its VRAM goes to the KV cache. The image test ran this way. |
| `host-pool-mib` | `12288` | `4096` | Pinned host memory for weights, split evenly across the ranks. TP2: holds the experts that do not fit in VRAM. TP4: holds only the token embedding and the vision tower (1.16 GiB a rank used). |
| `kv-cache-dtype` | `i8` | same | K and V stored as int8 with one scale per token and head: half of bf16's memory per token of context. |
| `prefix-cache-mib` | `16384` | same | Finished conversations' KV is copied to host memory (up to 16 GiB), so a returning conversation is restored instead of re-read. Tested: restored and cold runs give the same tokens. |
| `prefix-cache-ttl` | `0` | same | Keep cached conversations until the memory is needed (the default drops them after 3,600 s unused). |
| `checkpoint-policy` | `geometric-backoff` | same | Which snapshots of the linear-attention state a session keeps (Radiance's default policy). |
| `checkpoint-slots` | `40` | same | How many such snapshots the server holds in all, in pinned host memory (default: sized automatically). |
| `max-num-batched-tokens` | `2048` | same | The most tokens one step carries: long prompts are read in chunks of 2,048. |
| `num-speculative-tokens` | `4` | same | Speculative decoding with the container's MTP draft head: up to 4 drafted tokens a step. Depth 4 beat 3 in stage 8 (T=2 single stream +5%). |
| `draft-window` | `adaptive` | same | With `adaptive` the 4 is a ceiling: each sequence drafts as many as its acceptance and the measured step cost justify (the default `fixed` always drafts 4). |
| `draft-coupling` | `on` | same | The sampler couples its draw to the drafter's proposal: more drafts accepted on sampled (temperature > 0) requests, with the same output distribution; a fixed seed gives other tokens than with it off. |
| `reasoning-effort` | `medium` | same | Effort for requests that send none. Qwen3.8's template defaults to `xhigh`, which can spend a short task's whole budget thinking. The accuracy results here are at `medium`. |
| `reasoning-effort-map` | `high=xhigh` | same | A client that sends OpenAI's `high` gets Qwen3.8's top level, `xhigh`. |
| `temp`, `top-k`, `top-p`, `min-p` | `0.7`, `20`, `0.95`, `0.05` | same | Sampling for requests that set none (overriding the container's defaults). The accuracy runs sent the model card's sampling in each request instead: temperature 1.0, top_p 0.95, top_k 20, min_p 0. |

The loop itself is set by three environment variables of the server process (step 7):

| Variable | Value | What it does, and why |
|---|---|---|
| `RADIANCE_HOME` | the clone's `build/radiance_home` | Radiance's plugin home: the `qwen4exp_fp8.so` with the loop and `kernels/loopk.so`. |
| `RADIANCE_LOOP_ADAPTER` | path of `ckpt_final.safetensors` | The adapter (with `ckpt_final.json` beside it). Unset or `off`: the stock model. |
| `RADIANCE_LOOP_PASSES` | `2` | T, the number of passes over layers 16-31 (1 to 8 accepted; 1 is the stock model; 1 to 3 are checked against the reference). **Why 2:** alesha's own launch examples use T=2. alesha's model card offers T = 1, 2 or 3; the adapter's config lists `num_passes: 4` and `max_passes: 8`; this project tested T = 1, 2 and 3, and the server accepts 1-8. Here T=2 kept T=1's GPQA and AIME scores with about a fifth fewer tokens per answer at 73-75% of T=1's decode speed, while T=3 is slower and scored no better. |

**Why TP4 differs:** four cards have 128 GiB of VRAM, enough for every weight, so `placement: all_vram` removes
expert streaming; `max-model-len: 131072` sizes the KV cache to 7.8 GiB a card, enough for 8 sequences at that length;
the host pool shrinks to 4096 MiB because only the embedding and the vision tower live there; and the load gets
`load-timeout: 900s`.

### 7. Start the server

The loop is set by environment variables of the server process:

| Variable | Value |
|---|---|
| `RADIANCE_HOME` | the clone's `build/radiance_home` |
| `RADIANCE_LOOP_ADAPTER` | path of `ckpt_final.safetensors` (`ckpt_final.json` must sit beside it); `off`: the stock model |
| `RADIANCE_LOOP_PASSES` | T: `2` recommended; `1` is the stock model; 1-3 are verified |

From the clone:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
export RADIANCE_LOOP_ADAPTER=$HOME/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
export RADIANCE_LOOP_PASSES=2
build/bin/radiance --config ~/models/qfn-looper/qfn-tp2.yaml
```

Loading takes a few minutes. Look for one line per card that says the loop is on:

```
radiance: qwen4exp loop: rank 0: adapter ..., T=2, layers [16, 32) + coda [32, 40), ...
```

No such line means the stock model is running: check `RADIANCE_LOOP_ADAPTER`.

### 8. Smoke test

In a second terminal:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qfn-looper","messages":[{"role":"user","content":"What is 17 * 23? Answer with the number."}],"max_tokens":1024}'
```

Expected: a JSON chat completion whose `choices[0].message.content` ends with **391**, usually after a reasoning
section. To try the refusal vector on one request, add `"control_vector": true` to the body (needs the sidecar and
`control-vector: off` in the YAML).

More settings (the vector's per-pass mode, debug switches, memory costs, tests): [`docs/LOOP.md`](../docs/LOOP.md).

## Status (as of stage 8)

**In development.** T=1 is token-identical to stock Radiance (TP2 and TP4). T=2 and T=3 match a Python reference of
alesha's model within one bf16 unit in the last place.

Speed in tokens/s on 4x Radeon AI PRO R9700 (BetterBench quick config, the configs of step 6). Decode: one user's
generation speed (weighted); 1 user and 8 users: generation speed with 1 or 8 concurrent requests (8 users is the
total); prefill: prompt reading speed at 8K and 16K tokens. In brackets: the change against T=1. TP4's prefill is below
TP2's because two of its four cards sit on x4 links.

**TP2** (two cards on PCIe 5.0 x8 links)

| | Decode | 1 user | 8 users | Prefill 8K | Prefill 16K |
|---|---|---|---|---|---|
| T=1 | 301.0 | 297.2 | 679.6 | 8,113 | 8,000 |
| **T=2** | 220.7 (−27%) | 220.7 (−26%) | 500.7 (−26%) | 5,596 (−31%) | 5,516 (−31%) |
| T=3 | 177.3 (−41%) | 181.1 (−39%) | 406.8 (−40%) | 4,313 (−47%) | 4,247 (−47%) |

**TP4** (adds two cards on x4 links; every expert in VRAM)

| | Decode | 1 user | 8 users | Prefill 8K | Prefill 16K |
|---|---|---|---|---|---|
| T=1 | 351.5 | 355.8 | 893.4 | 7,411 | 7,318 |
| **T=2** | 262.0 (−25%) | 270.0 (−24%) | 667.8 (−25%) | 5,180 (−30%) | 5,121 (−30%) |
| T=3 | 204.3 (−42%) | 211.2 (−41%) | 543.3 (−39%) | 4,015 (−46%) | 3,973 (−46%) |

<!-- Stage 8 finals, out/speed/results.tsv looped-qfn-s8-final-tp{2,4}-T{1,2,3}, build 6a22b2a6, 2026-12-02. -->

### Performance vs alesha's results

Score (mean tokens per answer) on the same problems: our 30 AIME 2025 questions and our 40 LiveCodeBench v6 problems
(a stratified draw from alesha's 175). alesha's numbers are their published per-problem results restricted to these
items; their reasoning effort is not published, so the same alesha numbers stand beside both of our effort rows.

| Suite | Our effort | alesha T=1 | alesha T=2 | Ours T=1 | Ours T=2 | Ours T=3 |
|---|---|---|---|---|---|---|
| AIME 2025 (30) | medium | 29/30 (19,059) | 28/30 (12,790) | pending | pending | pending |
| AIME 2025 (30) | xhigh | 29/30 (19,059) | 28/30 (12,790) | pending | pending | pending |
| LiveCodeBench (40) | medium | 34/40 (25,162) | 36/40 (16,510) | pending | pending | pending |
| LiveCodeBench (40) | xhigh | 34/40 (25,162) | 36/40 (16,510) | pending | pending | pending |
| AIME 2025, alesha's run cut at 24K | | 19/30 | 24/30 | | | |
| LiveCodeBench, alesha's run cut at 24K | | 20/40 | 28/40 | | | |

- alesha: FP8 weights on an H200 under vLLM, 64K-token cap, temperature 1.0 / top-p 0.95 / top-k 20, plain loop (omega 0,
  as in our T=2). Ours: the IQR-V4 container on 4x Radeon AI PRO R9700 under Radiance (TP4), 24K-token cap, the model
  card's sampling (temperature 1.0, top_p 0.95, top_k 20, min_p 0).
- The "cut at 24K" rows re-score alesha's 64K answers: an answer counts only if it finished within 24,576 tokens. That
  is the closest budget match to ours, but it is not a 24K run of theirs.
- Weights, hardware, engine, cap and (unknown) effort all differ, so this is a reference point, not a matched
  comparison. T=3 has no alesha counterpart here.

Accuracy: on 50 GPQA-Diamond + 30 AIME 2025 questions (8K-token cap), T=2 scores the same as T=1 (41 vs 42 and
22 vs 20) with about a fifth fewer tokens per answer; **no accuracy gain is shown yet**, and LiveCodeBench, where
alesha reports the adapter's main gain, has not been run here yet (results pending; stage 9 is running).

## How the loop stays separate from Radiance

The loop can leave this tree as a standalone plugin at any time, and
[`tools/loop-separation-check.sh`](../tools/loop-separation-check.sh) enforces it.

- **Own files**: `arch/qwen4exp_fp8/loop/` (the loop module, adapter reader, tests), `plugin/loopk/` (kernels),
  `arch/common/rad_loop_hook.h` (the hook type), `docs/LOOP.md`, the check itself and this README.
- **Edits to stock Radiance files**: a few lines in 7 files, every added line marked `LOOP`: hook calls in three
  shared blocks (GDN, gated attention, MoE), call sites in `qwen4exp_fp8.cpp`, and one registration line in each of
  three `CMakeLists.txt`. No engine core, runtime, server or ABI file is touched.
- **The check**: (1) the diff against v2.4.1 touches only those paths and every stock edit is marked
  (`tools/loop-separation-check.sh`, no card needed); (2) with `--overlay`, this build's `qwen4exp_fp8.so` and
  `loopk.so`, dropped into a copy of an unmodified v2.4.1 home and run by the unmodified v2.4.1 binary, load and
  serve.

## Credits

- **[Radiance](https://codeberg.org/StillDeadcode/radiance)** by Deadcode (StillDeadcode) and the contributors listed
  in [`NOTICE`](../NOTICE): the engine and the `qwen4exp` plugin this work extends. Radiance's own README:
  [`../README.md`](../README.md).
- **StillDeadcode**: the [IQR-V4 container](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4).
- **alesha-pro**: the [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
  adapter, its vLLM reference implementation and the
  [Strata](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) engine's loop, which this port follows,
  and the evaluation slice. alesha's work builds on jasontitus's
  [loopedqwen](https://github.com/jasontitus/loopedqwen) and Niko1221's [Strata](https://github.com/Niko1221/Strata).
- **Cudecnik**: the [refusal-direction vector](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection)
  that Radiance ships.
- **Qwen**: [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).

## License

- **Code**: Apache-2.0, as Radiance's. [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE) are Radiance's, unchanged;
  keep both with any copy or derivative. The loop's own files are under the same license.
- **Not in this repository** (download from their authors, under their own licenses): the IQR-V4 container (Qwen
  Community License 1.0, the base model's) and the loop adapter (MIT, alesha-pro).
- **The refusal vector** (`data/vectors/qwen4exp-control-vector.*`, shipped by Radiance, unchanged) is under the
  Qwen Community License 1.0 ([`LICENSE.qwen-community-1.0.txt`](../data/vectors/LICENSE.qwen-community-1.0.txt)),
  not Apache-2.0. Keep that license with every copy.
- The Qwen Community License requires a separate license from Qwen before commercial use as a Model-as-a-Service or
  AI work assistant business. Read it before serving this model to others.
- Radiance's `NOTICE` lists other third-party material in the tree with its own terms.
