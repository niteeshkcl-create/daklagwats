#!/bin/bash
#SBATCH --job-name=eval_metrics
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=/gscratch/cardss/nksp2/daklagwats/exp_9/eval_metrics.out

source /gscratch/cardss/miniconda3/bin/activate base
python /gscratch/cardss/nksp2/daklagwats/exp_9/evaluate_metrics.py
