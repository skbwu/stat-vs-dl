#!/bin/bash
#SBATCH -J LPF # A single job name for the array
#SBATCH -n 1 # Number of cores
#SBATCH -N 1 # All cores on one machine
#SBATCH -p sapphire,shared # Partition
#SBATCH --mem 8000 # Memory request
#SBATCH -t 0-12:00 # (D-HH:MM)
#SBATCH -o /n/netscratch/kou_lab/Lab/skbwu/lorenz/outputs/%j.out # Standard output
#SBATCH -e /n/netscratch/kou_lab/Lab/skbwu/lorenz/errors/%j.err # Standard error
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=skylerw@stanford.edu

conda run -p /n/netscratch/kou_lab/Lab/magi python3 lorenz_pinn_forecasting.py $1 $2 $3 $4 $5
