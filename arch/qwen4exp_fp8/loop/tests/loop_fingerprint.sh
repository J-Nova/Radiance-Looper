#!/bin/sh
# loop_fingerprint.sh STOCK_BIN FORK_BIN OUT_DIR -- Radiance Looper's "no adapter is the stock program"
# gate (loop_tests.cmake): the stock v2.4.1 qwen4exp and this tree's, with no adapter and (when
# LOOP_TEST_ADAPTER names one) with the adapter at one pass, must print the same declared-graph and
# step-issue hashes at TP1, TP2 and TP4 (loop_graph_test --fingerprint).
set -eu
stock="$1"; fork="$2"; out="$3"
mkdir -p "$out"
env -u RADIANCE_LOOP_ADAPTER -u RADIANCE_LOOP_PASSES "$stock" --fingerprint > "$out/stock.txt"
env -u RADIANCE_LOOP_ADAPTER -u RADIANCE_LOOP_PASSES "$fork" --fingerprint > "$out/fork-off.txt"
variants=fork-off
if [ -n "${LOOP_TEST_ADAPTER:-}" ] && [ -r "$LOOP_TEST_ADAPTER" ]; then
  RADIANCE_LOOP_ADAPTER="$LOOP_TEST_ADAPTER" RADIANCE_LOOP_PASSES=1 "$fork" --fingerprint > "$out/fork-t1.txt"
  variants="fork-off fork-t1"
else
  echo "no adapter (LOOP_TEST_ADAPTER): the one-pass variant is not checked"
fi
n=$(wc -l < "$out/stock.txt")
[ "$n" -gt 0 ] || { echo "the stock fingerprint is empty"; exit 1; }
rc=0
for v in $variants; do
  if cmp -s "$out/stock.txt" "$out/$v.txt"; then
    echo "fingerprint $v == stock ($n lines)"
  else
    echo "fingerprint $v DIFFERS from stock:"; diff "$out/stock.txt" "$out/$v.txt" | head -20; rc=1
  fi
done
exit $rc
