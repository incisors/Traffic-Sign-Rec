#!/usr/bin/env bash
# Second set of rows added after the three-stage plan, at the user's request (2026-12-07):
# collected test at the milder combined level (L=10, sigma=15), and the classical chain in the
# other order (Wiener then BM3D) on collected test at both levels.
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

job addendum2_collected_test_combined_wiener_bm3d tsr.combined_ablation wiener_bm3d --split collected_test
job addendum2_collected_test_combined_L10_s15 tsr.combined_ablation none dncnn_nafnet nafnet_dncnn dncnn_nafnet_adapted wiener_bm3d --split collected_test --blur-len 10 --sigma 15
job addendum2_collected_test_combined_L10_s15_bm3d_wiener tsr.combined_ablation bm3d_wiener --split collected_test --blur-len 10 --sigma 15

.venv/Scripts/python.exe -W ignore -m tsr.report
echo "ALL DONE $(date '+%F %T')"
