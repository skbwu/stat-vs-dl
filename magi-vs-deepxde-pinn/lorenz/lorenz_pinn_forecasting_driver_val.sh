#!/bin/bash

for a in {0..1}; do
  for b in {0..4}; do
    for c in {0..1}; do
      for d in {0..1}; do
        for e in {0..4}; do

          sbatch lorenz_pinn_forecasting_runscript.sh "$a" "$b" "$c" "$d" "$e"
          sleep 0.5
        done
      done
    done
  done
done