#!/bin/sh

for i in $(seq 1 20)
do
  scp ~/code/ppuda_experiment/experiments/ddp_models.py eduardoc@10.10.1.$i:/users/eduardoc/code/ppuda_experiment/experiments/
done

