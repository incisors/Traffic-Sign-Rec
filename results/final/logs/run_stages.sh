#!/usr/bin/env bash
# Runs every remaining job of the three-stage plan, one after another.
# Stage-1 decisions (results/combined/val_L20_s25.csv): classical order bm3d_wiener,
# AI order dncnn_nafnet, best row 23.8% < 30% so the milder level (L=10, sigma=15) is added on LISA.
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

# Stage 1 (development)
job stage1_collected_val_combined tsr.combined_ablation none dncnn_nafnet dncnn_nafnet_adapted --split collected_val
job stage1_lisa_val_combined_L10_s15 tsr.combined_ablation --split val --blur-len 10 --sigma 15

# Stage 2 (LISA test, evaluated once)
job stage2_lisa_test_noise tsr.noise_ablation none bm3d_oracle bm3d_estimated dncnn_pretrained dncnn_finetuned --split test
job stage2_lisa_test_blur tsr.blur_ablation none oracle estimated adaptive nafnet_pretrained nafnet_finetuned --split test
job stage2_lisa_test_combined tsr.combined_ablation --split test
job stage2_lisa_test_combined_L10_s15 tsr.combined_ablation --split test --blur-len 10 --sigma 15

# Stage 3 (collected test, evaluated once)
job stage3_collected_test_noise tsr.noise_ablation none bm3d_estimated dncnn_pretrained dncnn_finetuned dncnn_collected --split collected_test
job stage3_collected_test_blur tsr.blur_ablation none estimated nafnet_pretrained nafnet_finetuned nafnet_collected --split collected_test
job stage3_collected_test_combined tsr.combined_ablation none bm3d_wiener dncnn_nafnet dncnn_nafnet_adapted --split collected_test

.venv/Scripts/python.exe -W ignore -m tsr.report
echo "ALL DONE $(date '+%F %T')"
