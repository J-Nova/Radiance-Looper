#!/usr/bin/env bash
# loop-separation-check.sh -- Radiance Looper (docs/LOOP.md) stays separable from stock Radiance.
#
# The looped adapter lives in this fork as its own module (arch/qwen4exp_fp8/loop/, plugin/loopk/,
# arch/common/rad_loop_hook.h) plus small, marked call sites in a few stock files. This script holds
# the fork to that, so the loop can leave the tree as a standalone plugin at any time:
#
#   (a) diff   the change against the upstream base touches only the allowed paths below; in a
#              stock file every hunk adds at least one line and every added line carries a `LOOP`
#              marker (/* LOOP */ or # LOOP), so there are no unmarked edits and no bare
#              deletions; no engine-core file (core/, abi/, runtime, server, ...) is touched.
#              Prints each file's added / removed line counts.
#   (b) overlay  this build's qwen4exp_fp8.so and loopk.so, placed into a copy of an unmodified
#              v2.4.1 home and run by the unmodified v2.4.1 binary, load and serve: the plugin
#              still works on stock Radiance.
#
# Usage:
#   tools/loop-separation-check.sh [--base REF] [--worktree] [--overlay OPTIONS]
#     --base REF        the upstream commit (default fe12b49a, Radiance 2.4.1)
#     --worktree        check the working tree (tracked changes and untracked files) instead of
#                       REF..HEAD, for use before a commit
#     --overlay         also run (b); needs a card and a model. Options (environment or flags):
#       --stock-home DIR   default $RADIANCE_STOCK/build/radiance_home  (only read)
#       --stock-bin FILE   default $RADIANCE_STOCK/build/bin/radiance   (only run)
#       --build DIR        this tree's build directory (default build)
#       --config YAML      a server config naming the model and server.port (required)
#       --keep DIR         make the overlay home in DIR and keep it (default: a temp dir, removed)
#     Any RADIANCE_LOOP_* in the environment reaches the server, so the overlay can run looped.
#   RADIANCE_STOCK names an unmodified v2.4.1 checkout with a build (default: none; give the two
#   paths). Exit status 0 only when every check run passes.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base=fe12b49a
mode=range
overlay=0
stock_dir="${RADIANCE_STOCK:-}"
stock_home=""; stock_bin=""; build="$root/build"; config=""; keep=""
while [ $# -gt 0 ]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --worktree) mode=worktree; shift ;;
    --overlay) overlay=1; shift ;;
    --stock-home) stock_home="$2"; shift 2 ;;
    --stock-bin) stock_bin="$2"; shift 2 ;;
    --build) build="$2"; shift 2 ;;
    --config) config="$2"; shift 2 ;;
    --keep) keep="$2"; shift 2 ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$stock_dir" ] && { : "${stock_home:=$stock_dir/build/radiance_home}"; : "${stock_bin:=$stock_dir/build/bin/radiance}"; }

# ---------------------------------------------------------------- (a) the diff
# Paths the loop owns outright (new files; any content).
own_re='^(arch/qwen4exp_fp8/loop/|plugin/loopk/|arch/common/rad_loop_hook\.h$|docs/LOOP\.md$|tools/loop-separation-check\.sh$|\.github/README\.md$|AGENTS\.md$)'
# Stock files the loop may touch with marked lines only.
stock_files=(
  arch/common/rad_block_gdn_q.h
  arch/common/rad_block_attn_gated_q.h
  arch/common/rad_block_moe_q.h
  arch/qwen4exp_fp8/qwen4exp_fp8.cpp
  arch/qwen4exp_fp8/CMakeLists.txt
  CMakeLists.txt
  tests/CMakeLists.txt
)
is_stock() { local f; for f in "${stock_files[@]}"; do [ "$1" = "$f" ] && return 0; done; return 1; }

cd "$root"
git cat-file -e "$base^{commit}" 2>/dev/null || { echo "no commit $base in this clone" >&2; exit 1; }
if [ "$mode" = range ]; then
  range=("$base" HEAD); what="$base..HEAD"
else
  range=("$base"); what="$base..working tree"
fi

fail=0
bad() { echo "  FAIL $*"; fail=1; }
echo "== (a) Radiance Looper separation: $what"
printf '  %-48s %6s %6s  %s\n' file added removed kind
tot_s_a=0; tot_s_r=0; tot_o_a=0; n_files=0
while IFS=$'\t' read -r a r f; do
  [ -n "$f" ] || continue
  n_files=$((n_files + 1))
  if [[ "$f" =~ $own_re ]]; then
    kind=loop
    if git cat-file -e "$base:$f" 2>/dev/null; then bad "$f: a loop-owned path that exists upstream"; fi
    tot_o_a=$((tot_o_a + a))
  elif is_stock "$f"; then
    kind=stock
    tot_s_a=$((tot_s_a + a)); tot_s_r=$((tot_s_r + r))
    # Every hunk adds a line; every added line is marked.
    if ! git diff -U0 "${range[@]}" -- "$f" | awk -v f="$f" '
        /^@@/ { if (h && !adds) { printf "  FAIL %s: hunk %s only deletes\n", f, hh; bad = 1 }
                h = 1; adds = 0; hh = $0; next }
        /^\+\+\+|^---/ { next }
        /^\+/ { adds++; if ($0 !~ /LOOP/) { printf "  FAIL %s: unmarked line: %s\n", f, substr($0, 1, 120); bad = 1 } }
        END { if (h && !adds) { printf "  FAIL %s: hunk %s only deletes\n", f, hh; bad = 1 } exit bad }'; then
      fail=1
    fi
  else
    kind=FORBIDDEN
    bad "$f: not an allowed path"
  fi
  printf '  %-48s %6s %6s  %s\n' "$f" "$a" "$r" "$kind"
done < <(
  git diff --numstat --no-renames "${range[@]}"
  if [ "$mode" = worktree ]; then
    git ls-files --others --exclude-standard | while read -r u; do
      [ -f "$u" ] && printf '%s\t0\t%s\n' "$(wc -l < "$u")" "$u"
    done
  fi
)
echo "  stock files: +$tot_s_a / -$tot_s_r lines; loop-owned files: +$tot_o_a lines; $n_files file(s)"
[ "$n_files" -gt 0 ] || echo "  (no change against $base)"
[ "$fail" = 0 ] && echo "  (a) PASS" || echo "  (a) FAIL"

# ---------------------------------------------------------------- (b) the overlay
if [ "$overlay" = 1 ]; then
  echo "== (b) overlay: this build's plugins on an unmodified v2.4.1 home and binary"
  ofail=0
  for p in "$stock_home/architectures" "$stock_bin" "$build/radiance_home/architectures/qwen4exp_fp8.so" \
           "$build/radiance_home/kernels/loopk.so" "$config"; do
    [ -e "$p" ] || { echo "  FAIL missing: ${p:-(unset)}"; ofail=1; }
  done
  if [ "$ofail" = 0 ]; then
    port=$(awk '/^ *port:/ {print $2; exit}' "$config")
    model=$(awk '/^models:/ {m=1; next} m && /^  [^ #][^:]*:/ {gsub(/[ :]/, ""); print; exit}' "$config")
    [ -n "$port" ] && [ -n "$model" ] || { echo "  FAIL $config names no server.port or model"; ofail=1; }
  fi
  if [ "$ofail" = 0 ] && pgrep -x radiance >/dev/null; then
    echo "  FAIL a radiance server is already running (this check starts its own):"
    pgrep -fa bin/radiance | cut -c1-160; ofail=1
  fi
  if [ "$ofail" = 0 ]; then
    if [ -n "$keep" ]; then home="$keep"; rm -rf "$home"; mkdir -p "$home"
    else home="$(mktemp -d "${TMPDIR:-/tmp}/loop-overlay.XXXXXX")"; fi
    # The stock home mirrored with links, then the two plugins copied over (the stock home is only read).
    for e in "$stock_home"/*; do
      n="$(basename "$e")"
      case "$n" in
        architectures|kernels)
          mkdir -p "$home/$n"; for f in "$e"/*; do ln -s "$f" "$home/$n/$(basename "$f")"; done ;;
        *) ln -s "$e" "$home/$n" ;;
      esac
    done
    rm -f "$home/architectures/qwen4exp_fp8.so"
    cp "$build/radiance_home/architectures/qwen4exp_fp8.so" "$home/architectures/"
    cp "$build/radiance_home/kernels/loopk.so" "$home/kernels/"
    echo "  home: $home (stock links + this build's qwen4exp_fp8.so, loopk.so)"
    echo "  binary: $stock_bin ($("$stock_bin" --version 2>/dev/null | head -1 || echo 'no --version'))"
    rad_info="$(dirname "$stock_bin")/rad-info"
    if [ -x "$rad_info" ]; then
      "$rad_info" --plugins --home "$home" 2>&1 | grep -E 'loopk|qwen4exp_fp8' | head -4 | sed 's/^/  rad-info: /'
    fi
    log="$home/server.log"; [ -n "$keep" ] || log="$(mktemp "${TMPDIR:-/tmp}/loop-overlay-log.XXXXXX")"
    RADIANCE_HOME="$home" "$stock_bin" --config "$config" > "$log" 2>&1 < /dev/null &
    pid=$!
    up=0; t0=$(date +%s)
    while [ $(( $(date +%s) - t0 )) -lt 1200 ]; do
      sleep 2
      curl -sf -m 3 "http://127.0.0.1:$port/v1/models" >/dev/null && { up=1; break; }
      kill -0 "$pid" 2>/dev/null || break
    done
    if [ "$up" = 1 ]; then
      echo "  server up in $(( $(date +%s) - t0 )) s (pid $pid)"
      grep -E 'qwen4exp loop' "$log" | cut -c1-200 | head -2 | sed 's/^/  log: /'
      out=$(curl -s -m 300 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
            -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23? Answer with the number.\"}],\"temperature\":0,\"max_tokens\":64,\"stream\":false}")
      n=$(printf '%s' "$out" | python3 -c 'import json,sys; o=json.load(sys.stdin); print(o["usage"]["completion_tokens"])' 2>/dev/null || echo 0)
      if [ "${n:-0}" -gt 0 ]; then
        echo "  served one request: $n tokens: $(printf '%s' "$out" | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; print(repr((m.get("content") or m.get("reasoning_content") or "")[:80]))')"
      else
        echo "  FAIL the request got no completion: ${out:0:200}"; ofail=1
      fi
    else
      echo "  FAIL the server did not come up; last log lines:"; tail -5 "$log" | sed 's/^/    /'; ofail=1
    fi
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid"
      for _ in $(seq 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -0 "$pid" 2>/dev/null && { echo "  FAIL the server (pid $pid) did not stop"; ofail=1; } || echo "  server stopped"
    fi
    echo "  E lines in the server log: $(grep -c '^E ' "$log" || true)"
    [ -n "$keep" ] || rm -rf "$home" "$log"
  fi
  [ "$ofail" = 0 ] && echo "  (b) PASS" || { echo "  (b) FAIL"; fail=1; }
fi

exit $fail
