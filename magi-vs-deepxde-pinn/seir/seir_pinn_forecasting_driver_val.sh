#!/bin/bash

for a in {0..1}; do
  for b in {0..4}; do
    for c in {0..1}; do
      for d in {0..1}; do
        for e in {0..4}; do

          # Map (a,c) -> requested time
          if [ "$a" -eq 0 ] && [ "$c" -eq 0 ]; then
            t="0-01:00"   # 60 minutes
          elif [ "$a" -eq 0 ] && [ "$c" -eq 1 ]; then
            t="0-00:30"   # 30 minutes
          elif [ "$a" -eq 1 ] && [ "$c" -eq 0 ]; then
            t="0-12:00"   # 12 hours
          elif [ "$a" -eq 1 ] && [ "$c" -eq 1 ]; then
            t="0-04:00"   # 4 hours
          else
            echo "Unexpected (a,c)=($a,$c)" >&2
            exit 1
          fi

          sbatch --time="$t" seir_pinn_forecasting_runscript.sh "$a" "$b" "$c" "$d" "$e"
          sleep 0.5
        done
      done
    done
  done
done