#!/bin/bash
#SBATCH -J LPFF # A single job name for the array
#SBATCH -n 1 # Number of cores
#SBATCH -N 1 # All cores on one machine
#SBATCH -p sapphire,shared # Partition
#SBATCH --mem 8000 # Memory request
#SBATCH --array=0-949
#SBATCH -t 1-00:00 # (D-HH:MM)
#SBATCH -o /n/netscratch/kou_lab/Lab/skbwu/lorenz/outputs/%A_%a.out # Standard output
#SBATCH -e /n/netscratch/kou_lab/Lab/skbwu/lorenz/errors/%A_%a.err # Standard error
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=skylerw@stanford.edu

conda run -p /n/netscratch/kou_lab/Lab/magi python3 lorenz_pinn_forecasting_final.py ${SLURM_ARRAY_TASK_ID}
