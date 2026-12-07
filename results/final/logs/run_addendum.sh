#!/usr/bin/env bash
# Rows added after the three-stage plan, at the user's request (2026-12-07):
# the adapted AI chain and adapted single-artifact models on LISA test, and the reversed AI chain on collected test.
cd "$(dirname "$0")/../../.." || exit 1
LOGS=results/final/logs

job() {
    log=$LOGS/$1.log
    shift
    echo "# started $(date '+%F %T')" >> "$log"
    echo "# python -m $*" >> "$log"
    .venv/Scripts/python.exe -u -W ignore -m "$@" >> "$log" 2>&1
    code=$?
    echo "# finished $(date '+%F %T') exit $code" >> "$log"
    [ $code -eq 0 ] || { echo "FAILED $log"; exit $code; }
    echo "done $log"
}

job addendum_lisa_test_combined_adapted tsr.combined_ablation dncnn_nafnet_adapted --split test
job addendum_lisa_test_combined_adapted_L10_s15 tsr.combined_ablation dncnn_nafnet_adapted --split test --blur-len 10 --sigma 15
job addendum_collected_test_combined_nafnet_dncnn tsr.combined_ablation nafnet_dncnn --split collected_test
job addendum_lisa_test_noise_adapted tsr.noise_ablation dncnn_collected --split test
job addendum_lisa_test_blur_adapted tsr.blur_ablation nafnet_collected --split test

.venv/Scripts/python.exe -W ignore -m tsr.report
echo "ALL DONE $(date '+%F %T')"
