#!/bin/bash
# Run regression vs flow vs mip on all 3 experiments
set -e
cd /home/jigu/projects/much-ado-about-noising/toyexp/toyexp
export PYTHONPATH=.

MODES=("regression" "flow" "mip")
EXPERIMENTS=("recon" "proj" "lie")

for exp in "${EXPERIMENTS[@]}"; do
    for mode in "${MODES[@]}"; do
        echo "=== Running ${exp} / ${mode} ==="
        uv run python toyexp/scripts/train_${exp}.py \
            --config toyexp/configs/config_${exp}.yaml \
            experiment.mode=${mode} \
            experiment.output_dir=./outputs/${exp}_${mode}
        echo "=== Done ${exp} / ${mode} ==="
    done
done

echo "All experiments complete!"
