#!/bin/bash
#
# Submit parallel sample training to SLURM GPU partition.
# Usage: bash run_sample.sh
#

srun \
  -p gpu \
  -w vision \
  --gres=gpu:3 \
  --ntasks=1 \
  --cpus-per-task=8 \
  --mem=32G \
  ~/miniconda3/envs/sse_prediction/bin/python run_parallel.py
