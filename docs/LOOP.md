# Radiance Looper

The looped adapter for Qwen3.8-Flash-Next on Radiance: alesha-pro's
[Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) adapter (a 268 MB
FP32 overlay) runs core layers 16..31 of the stock `qwen4exp` model T times, each extra pass on its own
state, with a workspace entry, a cross-pass mixer in front of every looped layer, per-pass LoRAs, and coda
LoRAs on the eight layers behind. The container is never modified; the adapter stays a separate file the
`qwen4exp_fp8` plugin reads when the model loads (at declare).

With no adapter, or one pass, nothing of it is declared or issued: the plugin's program is the stock one,
op for op (`loop_graph_fingerprint`).

## Build

One clone, one standard Radiance build. The loop is part of the `qwen4exp_fp8` plugin and its kernels are
the `loopk` kernel library, both built and placed in `build/radiance_home` like every other plugin
(`architectures/qwen4exp_fp8.so`, `kernels/loopk.so`).

Build exactly as in [`.github/README.md`](../.github/README.md) step 3 (the one build recipe): clone with full
history (the separation check needs Radiance 2.4.1, commit `fe12b49a`), set `ROCM` to the folder that holds ROCm
10.2's `bin/hipcc` (for example `/opt/rocm/core-10.2`), and configure with `-DRAD_WITH_HIP=ON`, gcc-14 and
`-DRAD_GPU_TARGETS=gfx1201`; the configure output must show `radiance: HIP backend ON`. Do not use a bare
`./build.sh` with `ROCM_PATH=/opt/rocm`: where `/opt/rocm` has no `bin/hipcc` it builds the host backend only (a
warning, no error) and the failure shows only when serving. The `baseline-1` release also has a prebuilt build
(gfx1201, ROCm 10.2); the README's step 3 says how to use it. Then:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
```

## Model and adapter

Neither is in the repository; download both from their authors as in the README's step 4 (the paths below are the
README's):

```sh
hf download StillDeadcode/qwen3.8-next-flash-iqr-v4 --local-dir ~/models/qwen3.8-next-flash-iqr-v4
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
    --local-dir ~/models/Looped-Qwen3.8-Flash-Next
```

The container is the stock IQR-V4 file (Qwen Community License 1.0); the adapter is MIT. Both stay as downloaded.

## Run

Settings are environment variables of the server process (no YAML key reaches a plugin). They apply to every
`qwen4exp` model that process loads, so serve a stock `qwen4exp` model from a separate process.

| Variable | Meaning |
|---|---|
| `RADIANCE_LOOP_ADAPTER` | Path of `ckpt_final.safetensors` (its `ckpt_final.json` beside it). `off` or `none`: the stock model. Unset: `<home>/loop/ckpt_final.safetensors` if that file exists (`<home>` is the plugin home the server loaded `qwen4exp_fp8.so` from, e.g. `build/radiance_home`), otherwise the stock model. |
| `RADIANCE_LOOP_PASSES` | T, 1..8, default 2 (an adapter with no `RADIANCE_LOOP_PASSES` runs T = 2). T = 1 loads nothing (the stock model). Only 1..3 are checked against the reference. |
| `RADIANCE_LOOP_CVEC` | `all` (default): a control vector's projection follows every pass's feed-forward write, as Strata does. `pass0`: pass 0 only. |
| `RADIANCE_LOOP_TMAX` | The slot cap `t_max` (unset: none, vLLM's rule; 3: Strata's). Matters only for T >= 4. |
| `RADIANCE_LOOP_FUSED_ROWS` | The tallest step (in rows) whose LoRA sites and mixers take `loopk`'s one-launch forms (`loop_lora_site`, `loop_expand`). Default 64. `0`: libr4d's `lora_shrink` / `lora_expand` pair at every height (the form every wider step takes). The two forms agree within one bf16 unit in the last place. |
| `RADIANCE_LOOP_PREFILL` | The forms of a step of more than 64 rows (prefill). Default on: a stacked site's output is expanded one module at a time, each run of columns against its own 16 columns of `t` (the same bytes as the zero-padded expand, less work), and a mixer is one tiled `loop_expand` (one rounding, as on a decode step) instead of `loop_scale_cols` + `lora_expand`. `0` or `off`: the padded expands and the two-launch mixer. `sites` / `mixer`: only that one of the two. |
| `RADIANCE_LOOP_ABLATE` | Debugging, timing only (**the output is wrong**): a comma list of `lora` (the blocks' hooks issue nothing), `fuse` (with `lora`: pass and coda layers keep the fused router and shared gate_up), `mix` (no mixers). What a step loses with each is that part's cost. The server prints a warning line. |
| `RADIANCE_LOOP_DUMP`, `RADIANCE_LOOP_DUMP_STEPS` | Debugging: dump the loop's junctions and LoRA sites of the first steps (raw bf16) to a directory. Slow; off unless set. |

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
RADIANCE_LOOP_ADAPTER=~/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors \
RADIANCE_LOOP_PASSES=2 \
build/bin/radiance --config ~/models/qfn-looper/qfn-tp2.yaml
```

`qfn-tp2.yaml` and `qfn-tp4.yaml` are ordinary Radiance configs for the container; the README's step 6 has both
files in full, as measured, with every key explained. Both set `scheduler: load-timeout: 900s` (Radiance's default
is 120 s). TP4 with every expert resident differs from TP2 in `cards` (four), `tp: 4`, `placement: all_vram`,
`max-model-len: 131072` (about 7.8 GiB of KV cache a card, 8 sequences at 128K) and `host-pool-mib: 4096`; it needs
four 32 GiB cards.

The server log shows one line a rank when the loop is on (no such line: the stock model is running; check
`RADIANCE_LOOP_ADAPTER` and `RADIANCE_LOOP_PASSES`):
`radiance: qwen4exp loop: rank 0: adapter ..., T=2, layers [16, 32) + coda [32, 40), 132.0 MiB on the card, ...`.

YAML notes:

- Where the config names its kernel libraries (`kernels:`), add `loopk` to the list. With no list every library in
  the home loads, `loopk` included.
- Keep the trunk and the KV resident (no KV streaming): the passes read layers 16..31's weights again behind layer 31.
- Draft depth at T = 2: `num-speculative-tokens: 4` with `draft-window: adaptive` and `draft-coupling: on`. A looped
  step costs about half more than a stock one while a draft round costs the same, so one draft more than the
  drafter's own 3 pays: +5% for a single stream, eight streams unchanged (depths 3 to 6 are level there).
  Speculation itself is checked at T = 2: its disagreements with a speculation-off run are the stock model's own
  (1.5% of positions, all near ties).
- `deterministic` pins placement and is slow with `placement: expert_tiered`; leave it off.
- A looped step always runs serially (the pipelined prefill step is switched off while the loop is on; at TP2 it is
  off anyway).

Costs at T = 2: about 132 MiB a card for the adapter, plus `max-num-batched-tokens x 70,400` bytes of loop buffers a
card (138 MiB at 2,048), and the extra pass binds 16 more layers in the KV groups (each sequence's KV and delta-net
state for those layers is held once more).

## Refusal control vector (part of the project, off by default)

The vector is Radiance's shipped `data/vectors/qwen4exp-control-vector.{gguf,json}` (also in a built home's
`vectors/`). To serve it with the looped model:

- Place it as a sidecar beside the model: `<model stem>.control-vector.gguf` and `.control-vector.json`. A symlinked
  container in a folder of its own keeps the downloaded folder untouched. Make that folder outside the clone (an
  untracked folder inside it fails `loop-separation-check.sh --worktree`):

  ```sh
  mkdir -p ~/models/qfn-looper && cd ~/models/qfn-looper
  ln -s ~/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad .
  cp <clone>/data/vectors/qwen4exp-control-vector.gguf qwen3.8-next-flash-iqr-v4.control-vector.gguf
  cp <clone>/data/vectors/qwen4exp-control-vector.json qwen3.8-next-flash-iqr-v4.control-vector.json
  cp <clone>/data/vectors/LICENSE.qwen-community-1.0.txt .
  ```

  The YAML's `model:` then names the symlink by its absolute path (`/home/YOU/models/qfn-looper/qwen3.8-next-flash-iqr-v4.rad`).
- License: the vector is under the Qwen Community License 1.0, not Apache-2.0 (Radiance's `NOTICE`); keep the
  license file with every copy.

- Server: `control-vector: off` (loads the vector, every request starts without it). With no key the server's
  default is `disabled`, which declares no projection and refuses a request that asks for the vector.
- Per request: `"control_vector": true` turns it on for that request.
- With the loop on, the projection follows every pass's feed-forward write (`RADIANCE_LOOP_CVEC=all`, the default,
  as Strata does) or pass 0's only (`RADIANCE_LOOP_CVEC=pass0`).

## Layout

| Path | What |
|---|---|
| `arch/qwen4exp_fp8/loop/` | The loop module: adapter reader and folds (`loop_adapter.*`), types (`loop_qwen4exp.h`), declare, hooks and the step's layer walk (`loop_qwen4exp.inc.h`) |
| `arch/qwen4exp_fp8/loop/tests/` | `loop_graph_test` (CPU, fakes), `loop_graph_fingerprint` (no adapter == stock v2.4.1), `loop_module_test` (card), registered by `loop_tests.cmake` |
| `plugin/loopk/` | The kernel library: `loop_entry_pre`, `loop_scale_cols`, `loop_lora_site`, `loop_expand` (gfx12 device rows, each with a chained form the engine launches without a barrier where chaining is on; host reference rows that give the same bytes) |
| `arch/common/rad_loop_hook.h` | The hook type the shared blocks carry |
| `tools/loop-separation-check.sh` | Keeps all of the above separable from stock Radiance (below) |
| `.github/README.md` | The GitHub front page (GitHub shows it ahead of Radiance's root `README.md`, which stays stock): install, configs, results |
| `AGENTS.md` | A pointer for coding agents to the two loop docs (the root `README.md` is upstream's) |

Edits to stock files are call sites only, each line marked `LOOP`: the hook member and its calls in
`rad_block_gdn_q.h`, `rad_block_attn_gated_q.h`, `rad_block_moe_q.h`; the call sites in `qwen4exp_fp8.cpp`; one
registration line each in `CMakeLists.txt`, `arch/qwen4exp_fp8/CMakeLists.txt` and `tests/CMakeLists.txt`. No
engine-core file (core, runtime, server, abi) is touched.

## Tests

```sh
cmake -S . -B build -DLOOP_TEST_ADAPTER=<ckpt_final.safetensors> -DLOOP_TEST_GOLDEN=<golden dir>   # on top of the README's step 3 options
cmake --build build
ctest --preset fast -R loop_               # the graph tests (fast tier)
ctest --preset gpu -R loop_module_test     # the module test on a card
```

Without `LOOP_TEST_ADAPTER` the looped cases skip and the fingerprint test checks the no-adapter build only. The
goldens are written by the Python reference implementation (`loop_ref.py`), which is not in this repository yet;
without them `loop_module_test` skips.

## Separation check

`tools/loop-separation-check.sh` enforces that the loop stays a plugin that could leave this tree:

1. `git diff <base>..HEAD` (base: Radiance 2.4.1, upstream commit `fe12b49a`) touches only the allowed paths; every
   line added to a stock file carries a `LOOP` marker; it prints each file's changed-line counts.
2. `--overlay --stock-home DIR --stock-bin FILE --config YAML` (or `RADIANCE_STOCK=<stock 2.4.1 checkout with a
   build>` in place of the first two): this build's `qwen4exp_fp8.so` and `loopk.so` placed into a copy of an
   unmodified Radiance 2.4.1 home, run by the unmodified 2.4.1 binary, load and serve a request. A stock checkout
   comes from this clone: `git worktree add ../radiance-2.4.1 fe12b49a`, then build it there with the README's step 3
   commands.

```sh
tools/loop-separation-check.sh                # (1) on the commits, no card needed
tools/loop-separation-check.sh --worktree     # (1) on uncommitted changes and untracked files, before a commit
RADIANCE_STOCK=../radiance-2.4.1 tools/loop-separation-check.sh --overlay --config ~/models/qfn-looper/qfn-tp2.yaml   # (1) + (2)
```

Any `RADIANCE_LOOP_*` variable in the environment reaches the overlay's server, so (2) can run looped. The exit
status is 0 only when every check run passes.
