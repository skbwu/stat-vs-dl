#!/bin/bash
#SBATCH -J SPF # A single job name for the array
#SBATCH -n 1 # Number of cores
#SBATCH -N 1 # All cores on one machine
#SBATCH -p sapphire,shared # Partition
#SBATCH --mem 4000 # Memory request
#SBATCH -o /n/netscratch/kou_lab/Lab/skbwu/seir/outputs/%j.out # Standard output
#SBATCH -e /n/netscratch/kou_lab/Lab/skbwu/seir/errors/%j.err # Standard error
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=skylerw@stanford.edu

conda run -p /n/netscratch/kou_lab/Lab/magi python3 seir_pinn_forecasting.py $1 $2 $3 $4 $5
