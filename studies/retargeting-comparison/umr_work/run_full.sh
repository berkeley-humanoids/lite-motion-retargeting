#!/bin/bash
# UMR on the 602 OMOMO test segments for Lite Pro: 12 single-thread workers, GPUs 1 and 2.
cd "$RETARGET_CMP/umr_work/UMR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== START $(date +%s) $(date)"
../../envs/umr/bin/python scripts/humanoid_retarget_pipeline_batch.py --config robot_configs/lite_pro_cmp.json \
  --batch-config "$RETARGET_CMP/umr_work/lite_pro_cmp_batch.json" \
  --motion-folder "$RETARGET_CMP/umr_work/smplx_in/omomo" --output-root "$RETARGET_CMP/umr_work/umr_out"
echo "=== END $(date +%s) $(date) exit $?"
