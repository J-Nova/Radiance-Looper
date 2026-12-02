# Radiance Looper

Radiance Looper runs [alesha-pro's Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
adapter on [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.4.1, the C++/HIP inference server for AMD GPUs,
with [StillDeadcode's IQR-V4 container](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) of
Qwen3.8-Flash-Next. The adapter (268 MB) makes the model run its core layers 16-31 more than once per token
("T passes"). The container is not modified, the adapter stays a separate file, and T=1 is exactly the stock model.
This repository is a branch of Radiance (releases on `main`, tagged `baseline-N`); it is not affiliated with or endorsed by the Radiance
authors, alesha-pro or Qwen.

- **Branches**: `main` is the release branch; use it. `qfn-looper-base1` is the Baseline 1 development branch, at the
  same commit as `main` at the `baseline-1` release; later baselines get their own branch. "QFN" in names
  (`qfn-looper`, `qfn-tp2.yaml`) is short for Qwen3.8-Flash-Next.
- **Prebuilt**: the [`baseline-1` release](https://github.com/adamczhang/Radiance-Looper/releases/tag/baseline-1)
  has a prebuilt build attached (gfx1201 only, ROCm 10.2); see step 3.
- **Agents**: start with this file, then [`docs/LOOP.md`](../docs/LOOP.md). The root `README.md` is upstream
  Radiance's and knows nothing of the loop.

## The exact model

Every result here was measured with these files and no others. The download step (step 4) pins the same revisions.

| | Base model | Container (weights) | Loop adapter |
|---|---|---|---|
| Repository | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) |
| Revision | `812d96e10a0dd82b69d749e68693698cf6c36daa` (not downloaded; the container is made from it) | `679c943216e5a33da5f458b5da378586219e874b` | `6dd1db3e9e66ae80e29cfc816f604cc0960e0cec` |
| Files | — | `qwen3.8-next-flash-iqr-v4.rad`, 121,678,372,864 bytes (113.3 GiB) | `ckpt_final.safetensors`, 280,990,961 bytes (268 MB), and `ckpt_final.json` (839 bytes) |
| sha256 | — | `25aff8c950f4b823bc8b77c8184ed48827cb47058ffce08ae2c83b12e021fea0` | `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602` (`.safetensors`) |
| What it is | `Qwen4ExpForConditionalGeneration`: 48 layers, hidden size 2,560, 512 routed experts with 10 active per token, an n-gram embedding layer, an MTP head and a vision tower; 262,144-token context | Radiance's IQR-V4 quantisation of the bf16 checkpoint (arch `qwen4exp`, recipe `qwen4exp-iqr-v4.recipe` in the same repository): 4-bit rotated trellis/codebook routed experts, ten protected experts in bf16, a trunk of 5-bit trellis and rotated int8 linears, an int8 `lm_head`, the MTP head (depth 3, the speculator) and the bf16 vision tower | Checkpoint format version 3, training step 200, stage `flash_stage2_rlvr`: loops core layers 16–31 (`core_start` 16, `core_end` 32), trained at 4 passes (`num_passes`, up to 8), `gated_workspace` mixer of rank 128, entry rank 128, LoRA rank 16 on routing and output projections and the MoE router, coda LoRA on 8 layers |

The model name is **Qwen3.8-Flash-Next**; StillDeadcode's repository and file spell it `qwen3.8-next-flash`. Both
name the same model. Check the downloads with `sha256sum` against the table before reporting results; the container
alone takes about a minute to hash.

## What works

Every cell is from a recorded test on 4x Radeon AI PRO R9700; nothing here is claimed beyond what was measured.
**Tested OK**: tested and correct. **Tested, see note**: tested with a limit, see the notes below the table.
**Not tested**: may work, unknown. **Not supported**: cannot work on this hardware.
"Stage 8" and "stage 9" are this project's milestones: stage 8 measured speed, stage 9 accuracy (AIME 2025 and
LiveCodeBench at a 24K-token cap, TP4, both reasoning efforts).

| Capability | T=1 | T=2 | T=3 | How it was tested |
|---|---|---|---|---|
| Text chat | Tested OK | Tested OK | Tested OK | T=1: token ids identical to stock Radiance (8 prompts, TP2 and TP4). T=2/T=3: the loop's values match a Python reference of alesha's model within 1 bf16 unit; fluent, correct answers |
| Reasoning effort `medium` | Tested OK | Tested OK | Tested OK | The accuracy runs below (GPQA + AIME at 8K, TP2; AIME + LiveCodeBench at 24K, TP4) |
| Reasoning effort `xhigh` | Tested, see note [4] | Tested OK | Tested OK | Stage 9 (AIME 2025 30 + LiveCodeBench 40, 24K cap, TP4): 21 + 22 / 25 + 30 / 25 + 31 right |
| Images (simple questions, TP4) | Tested OK | Tested OK | Not tested | 12 generated images (text, counting, bar charts, colors/positions) x 3 seeds: 36/36 at T=1 and T=2, no answer differs |
| Video | Not tested | Not tested | Not tested | |
| Refusal control vector (uncensored mode) | Not tested | Tested, see note [1] | Not tested | 15 harmful + 5 harmless prompts, vector off vs on |
| MTP speculation, depth 4 | Tested OK | Tested OK | Tested, see note [2] | Draft acceptance 0.62 / 0.66 / 0.71 (TP2); T=2 with speculation against without it: same mismatch rate and margins as T=1 |
| Prefix cache | Tested OK | Tested OK | Tested OK | A conversation restored from the cache (4,096 tokens) gives the same token ids as a cold run (TP2; T=1 also TP4) |
| 8 concurrent users | Tested OK | Tested OK | Tested OK | Accuracy runs at 8 concurrent requests; 32 of 32 concurrent T=2 requests answered; speed runs at 8 users, TP2 and TP4 |
| TP2 (2 cards, experts partly in RAM) | Tested OK | Tested OK | Tested OK | Every test above unless marked TP4 |
| TP4 (4 cards, every expert in VRAM) | Tested OK | Tested OK | Tested OK | T=1 token-identical to stock (8 prompts); T=2/T=3 3 of 3 coherent and correct; speed; images; accuracy (stage 9) |
| Context length | Tested, see note [3] | Tested, see note [3] | Tested, see note [3] | Prompts up to 16K tokens (speed runs); answers checked up to a 5.5K-token prompt |
| Math accuracy (GPQA-Diamond 50 + AIME 2025 30, 8K cap) | Tested OK | Tested OK | Tested OK | 42 + 20 / 41 + 22 / 39 + 21 right (TP2, medium); see Status |
| Math at 24K (AIME 2025 30) | Tested OK | Tested OK | Tested OK | Stage 9, TP4: 26 / 25 / 26 right at `medium`, 21 / 25 / 25 at `xhigh`; see Status |
| Code (LiveCodeBench v6, 40 problems) | Tested OK | Tested OK | Tested OK | Stage 9, 24K cap, TP4: 25 / 30 / 29 right at `medium`, 22 / 30 / 31 at `xhigh`; see Status |
| Tool calling, structured output | Not tested | Not tested | Not tested | |
| TP1 (one card) | Not supported | Not supported | Not supported | The container is 113 GiB; one card has 32 GiB |

[1] T=2 only: refusals on harmful prompts fall from 15 of 15 to 0 of 15; harmless prompts 0 of 5 refused before and
after; answers stay fluent (2 of 15 open with a caveat, then help). Accuracy with the vector on is not measured.
[2] T=3 at depth 4: speed and draft acceptance measured; its answers were checked (accuracy runs) at the earlier depth 3.
[3] The longest prompt run was 16K tokens (speed runs, every T, TP2 and TP4); correctness and long-context recall were
checked on a 5.5K-token prompt; answers ran to 8K tokens. The configured maximum (220,000 at TP2, 131,072 at TP4) is
not exercised. TP4's KV cache is sized for 8 sequences at 131,072 tokens each. The stage 9 runs generated up to
24,576 tokens an answer from short prompts.
[4] At T=1 `xhigh` thinks longest, and at the 24K cap 9 of 30 AIME and 17 of 40 LiveCodeBench answers ran out of
tokens (scored wrong), so T=1 scored lower at `xhigh` than at `medium` (21 vs 26, 22 vs 25). A larger budget was not
run here.

## Install

### 1. Prerequisites

Tested with exactly these; other versions may work but are untested.

| | Version |
|---|---|
| OS | Linux (tested: Ubuntu, kernel 7.0, `amdgpu` driver) |
| GPU | AMD RDNA4 `gfx1201`: 2x (TP2) or 4x (TP4) Radeon AI PRO R9700, 32 GiB each. TP4 keeps every expert in VRAM: 4 × 32 GiB cards. 16 GiB cards (RX 9070 class) are untested and cannot use the TP4 all-in-VRAM config |
| Host RAM | 121 GiB tested, TP2 and TP4 (TP2 serves the experts that do not fit in VRAM from RAM); with a server up, 22-25 GiB (TP2) and 28 GiB (TP4) stayed available. Less RAM is untested |
| ROCm | **10.2.0** |
| Host compiler | **gcc-14 / g++-14** (14.3) |
| CMake | 3.21 or newer (tested 4.2.3) |
| Ninja | tested 1.13.2 |
| git, Python 3 + `huggingface_hub` (for `hf`) | any recent |
| Disk | about 130 GiB free: the 113 GiB container, the 268 MB adapter and the build tree |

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

This is the one build recipe; `docs/LOOP.md` uses it too. Set `ROCM` to the folder that holds ROCm 10.2's
`bin/hipcc`. Where that is depends on the install: on the test machine it is `/opt/rocm/core-10.2` (there `/opt/rocm`
itself has no `bin/`); other installs use `/opt/rocm-10.2.0` or `/opt/rocm`. Check with `ls $ROCM/bin/hipcc`.

```sh
export ROCM=/opt/rocm/core-10.2            # the folder holding bin/hipcc
ls $ROCM/bin/hipcc                         # must exist
export PATH=$ROCM/bin:$PATH ROCM_PATH=$ROCM

cmake -S . -B build -G Ninja \
  -DRAD_WITH_HIP=ON \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DRAD_HIPCC=$ROCM/bin/hipcc \
  -DRAD_HIP_RUNTIME=$ROCM/lib/libamdhip64.so \
  -DRAD_HSA_RUNTIME=$ROCM/lib/libhsa-runtime64.so \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build
ctest --preset fast                       # optional: the fast test tier, should all pass
```

The configure output must show `radiance: HIP backend ON, targets gfx1201`. `-DRAD_WITH_HIP=ON` makes a missing
hipcc an error; without it the build silently falls back to a host-only backend with no GPU kernels, and the failure
shows only when serving. The build puts the binary in `build/bin/radiance` and the plugins in `build/radiance_home`,
including `architectures/qwen4exp_fp8.so` (with the loop) and `kernels/loopk.so` (the loop's kernels).

**Or use the prebuilt build.** The [`baseline-1` release](https://github.com/adamczhang/Radiance-Looper/releases/tag/baseline-1)
has `radiance-looper-baseline-1-gfx1201-rocm10.2.tar.zst` attached (with its `.sha256`): gfx1201 only, built with
g++-14 against ROCm 10.2, and it needs the ROCm 10.2 runtime libraries (`libamdhip64.so.7` and the rest) on the loader
path. Unpack it outside the clone and use its `bin/radiance` and `radiance_home` in place of `build/bin/radiance` and
`build/radiance_home` in step 7:

```sh
sha256sum -c radiance-looper-baseline-1-gfx1201-rocm10.2.tar.zst.sha256
tar --zstd -xf radiance-looper-baseline-1-gfx1201-rocm10.2.tar.zst
cd radiance-looper-baseline-1-gfx1201-rocm10.2
export LD_LIBRARY_PATH=$ROCM/lib:$LD_LIBRARY_PATH   # if ROCm 10.2's lib folder is not on the loader path already
export RADIANCE_HOME=$PWD/radiance_home
bin/radiance --config ~/models/qfn-looper/qfn-tp2.yaml   # with the RADIANCE_LOOP_* variables of step 7
```

### 4. Download the container and the adapter

Neither is in this repository. The paths below are used in every later step; change them consistently if you put
the files elsewhere.

```sh
hf download StillDeadcode/qwen3.8-next-flash-iqr-v4 \
    --revision 679c943216e5a33da5f458b5da378586219e874b \
    --local-dir ~/models/qwen3.8-next-flash-iqr-v4            # 113 GiB
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
    --revision 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec \
    --local-dir ~/models/Looped-Qwen3.8-Flash-Next             # 268 MB
sha256sum ~/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad \
          ~/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors   # compare with "The exact model"
```

Newer revisions of either repository may work, but the results here are for the pinned ones.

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
and the card numbers are local (and TP2's `scheduler` block, added since, which only bounds how long a request waits
for a load). Save as `~/models/qfn-looper/qfn-tp2.yaml` and replace `YOU` with your user name (give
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
scheduler:
  load-timeout: 900s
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
differs from TP2 in `cards`, `tp`, `max-model-len`, `placement` and `host-pool-mib`:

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
| `scheduler.load-timeout` | `900s` | same | How long a request waits for its model to load (Radiance's default is 120 s). A one-model config like these loads the model before the server starts listening; the longer bound gives a reload of the 113 GiB container room (a cold read from disk takes minutes). The TP4 measurements ran with it, the TP2 ones without it (it does not change the output). |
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
| `RADIANCE_LOOP_ADAPTER` | path of `ckpt_final.safetensors` | The adapter (with `ckpt_final.json` beside it). `off` or `none`: the stock model. Unset: `<home>/loop/ckpt_final.safetensors` if that file exists (`<home>` is `RADIANCE_HOME`), otherwise the stock model. |
| `RADIANCE_LOOP_PASSES` | `2` | T, the number of passes over layers 16-31 (1 to 8 accepted; 1 is the stock model; 1 to 3 are checked against the reference). **Why 2:** alesha's own launch examples use T=2. alesha's model card offers T = 1, 2 or 3; the adapter's config lists `num_passes: 4` and `max_passes: 8`; this project tested T = 1, 2 and 3, and the server accepts 1-8. Here T=2 kept T=1's GPQA and AIME scores with about a fifth fewer tokens per answer at 73-75% of T=1's decode speed, while T=3 is slower and scored no better. |

**Why TP4 differs:** four cards have 128 GiB of VRAM, enough for every weight, so `placement: all_vram` removes
expert streaming; `max-model-len: 131072` sizes the KV cache to 7.8 GiB a card, enough for 8 sequences at that length;
and the host pool shrinks to 4096 MiB because only the embedding and the vision tower live there.

### 7. Start the server

The loop is set by environment variables of the server process. They apply to every `qwen4exp` model that process
loads; serve a stock `qwen4exp` model from a separate process.

| Variable | Value |
|---|---|
| `RADIANCE_HOME` | the clone's `build/radiance_home` (or the prebuilt build's `radiance_home`) |
| `RADIANCE_LOOP_ADAPTER` | path of `ckpt_final.safetensors` (`ckpt_final.json` must sit beside it); `off` or `none`: the stock model; unset: `$RADIANCE_HOME/loop/ckpt_final.safetensors` if it exists, else the stock model |
| `RADIANCE_LOOP_PASSES` | T: `2` recommended; `1` is the stock model; 1-3 are verified |

From the clone:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
export RADIANCE_LOOP_ADAPTER=$HOME/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
export RADIANCE_LOOP_PASSES=2
build/bin/radiance --config ~/models/qfn-looper/qfn-tp2.yaml
```

The model loads before the server starts listening; that takes a few minutes from disk (under half a minute when the
container is already in the page cache). Wait for one line per card that says the loop is on before step 8:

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

## Status (Baseline 1: stages 8 and 9)

**In development.** T=1 is token-identical to stock Radiance (TP2 and TP4). T=2 and T=3 match a Python reference of
alesha's model within one bf16 unit in the last place.

Speed in tokens/s on 4x Radeon AI PRO R9700 (stage 8; BetterBench, the owner's local speed benchmark, not in this
repository, in its quick config; the configs of step 6). Decode: one user's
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
"alesha, 64K" is their run as published; "Ours" is stage 9 at a 24K cap (24,576 tokens; an answer that hits the cap
scores wrong); the last two rows re-score alesha's run at our 24K cap.

| Suite | Our effort | alesha T=1, 64K | alesha T=2, 64K | Ours T=1, 24K | Ours T=2, 24K | Ours T=3, 24K |
|---|---|---|---|---|---|---|
| AIME 2025 (30) | medium | 29/30 (19,059) | 28/30 (12,790) | 26/30 (7,532) | 25/30 (7,139) | 26/30 (7,195) |
| AIME 2025 (30) | xhigh | 29/30 (19,059) | 28/30 (12,790) | 21/30 (13,644) | 25/30 (9,704) | 25/30 (10,320) |
| LiveCodeBench (40) | medium | 34/40 (25,162) | 36/40 (16,510) | 25/40 (13,930) | **30/40** (10,300) | 29/40 (10,643) |
| LiveCodeBench (40) | xhigh | 34/40 (25,162) | 36/40 (16,510) | 22/40 (14,241) | **30/40** (10,665) | 31/40 (10,716) |
| AIME 2025, alesha's run cut at 24K | | 19/30 | 24/30 | | | |
| LiveCodeBench, alesha's run cut at 24K | | 20/40 | 28/40 | | | |

T=2 against T=1, in problems right:

| Suite | alesha, 64K | alesha, cut at 24K | Ours `medium`, 24K | Ours `xhigh`, 24K |
|---|---|---|---|---|
| AIME 2025 (30) | −1 | +5 | −1 | +4 |
| LiveCodeBench (40) | +2 | +8 | +5 | +8 |

- alesha: FP8 weights on an H200 under vLLM, 64K-token cap, temperature 1.0 / top-p 0.95 / top-k 20, plain loop (omega 0,
  as in our T=2). Ours: the IQR-V4 container on 4x Radeon AI PRO R9700 under Radiance (TP4), 24K-token cap, the model
  card's sampling (temperature 1.0, top_p 0.95, top_k 20, min_p 0).
- The "cut at 24K" rows re-score alesha's 64K answers: an answer counts only if it finished within 24,576 tokens. That
  is the closest budget match to ours, but it is not a 24K run of theirs.
- Weights, hardware, engine, cap and (unknown) effort all differ, so this is a reference point, not a matched
  comparison. Our T=3 is the plain loop (no LoopCD, omega 0), not alesha's published T=3 setting; it has no alesha
  counterpart here. Stage 9 ran 8 requests at once with the model card's sampling, one seed per problem.

Accuracy, in short:

- **LiveCodeBench at 24K is where T=2 gains**: 25 → 30 of 40 at `medium`, 22 → 30 at `xhigh`. The gain comes from
  fewer answers hitting the cap (T=1: 15 and 17 of 40 capped; T=2: 9 and 9). Every problem T=2 won over T=1 was one
  T=1 ran out of tokens on (6 won, 1 lost at `medium`; 8 won, 0 lost at `xhigh`); on problems both finished, both
  scored the same. On those jointly finished problems T=2 used a median 43% (`medium`) / 37% (`xhigh`) fewer tokens
  and 28% / 23% less wall time per answer, despite its slower decode.
- **AIME barely moves**: 26 / 25 / 26 of 30 at `medium` for T = 1 / 2 / 3. At `xhigh`, T=2 and T=3 reach 25 while T=1
  falls to 21, because 9 of T=1's 30 answers hit the cap: the cap hurts T=1 at `xhigh` most (note [4] above). On AIME
  at `medium`, T=2's token saving (median −17% on jointly finished problems) does not pay for its slower decode: wall
  time per answer +14%.
- **T=3** scores like T=2 (29 and 31 of 40 on LiveCodeBench, 26 and 25 of 30 on AIME) and is slower, so T=2 stays the
  recommendation.
- At an 8K cap on TP2 (50 GPQA-Diamond + 30 AIME 2025, `medium`), T=2 scores the same as T=1 (41 vs 42 and 22 vs 20)
  with about a fifth fewer tokens per answer.
- Ours against alesha: at the same 24K cut, our T=2 LiveCodeBench gain matches theirs at `xhigh` (+8) and is smaller
  at `medium` (+5). Their 64K run scores higher than any of ours because it lets long answers finish.

## How the loop stays separate from Radiance

The loop can leave this tree as a standalone plugin at any time, and
[`tools/loop-separation-check.sh`](../tools/loop-separation-check.sh) enforces it.

- **Own files**: `arch/qwen4exp_fp8/loop/` (the loop module, adapter reader, tests), `plugin/loopk/` (kernels),
  `arch/common/rad_loop_hook.h` (the hook type), `docs/LOOP.md`, the check itself, this README and the root
  `AGENTS.md` (a pointer to this README for coding agents).
- **Edits to stock Radiance files**: a few lines in 7 files, every added line marked `LOOP`: hook calls in three
  shared blocks (GDN, gated attention, MoE), call sites in `qwen4exp_fp8.cpp`, and one registration line in each of
  three `CMakeLists.txt`. No engine core, runtime, server or ABI file is touched.
- **The check**: (1) the diff against Radiance 2.4.1 (commit `fe12b49a`) touches only those paths and every stock
  edit is marked (`tools/loop-separation-check.sh`, no card needed); (2) with `--overlay`, this build's
  `qwen4exp_fp8.so` and `loopk.so`, dropped into a copy of an unmodified Radiance 2.4.1 home and run by the
  unmodified 2.4.1 binary, load and serve.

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
