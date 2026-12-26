#!/bin/bash -l
# One array task per run of an experiment file (`scripts/run.jl <file> list` numbers them):
#   sbatch --array=1-15 scripts/cluster_array.sh experiments/n100.jl
#SBATCH --job-name=cooling
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=log/%A_%a.out
export PATH=/mpcdf/soft/SLE_15/packages/x86_64/julia/1.13.5/bin:$PATH   # tqo has no module for it
source env.sh   # sets COOLING_COMMIT, since the copy has no git history
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JULIA_CPU_TARGET="generic;skylake-avx512,clone_all;icelake-server,clone_all"
julia -p "$SLURM_CPUS_PER_TASK" --startup-file=no --project=. scripts/run.jl "$1" "$SLURM_ARRAY_TASK_ID"
