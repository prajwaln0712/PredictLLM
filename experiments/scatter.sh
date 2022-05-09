#!/bin/sh

# params = model, image_length, world_size

echo asking $3 nodes to train $1 with image length $2

for i in $(seq 1 $3)
do
  if [ $i -eq 7 ]
  then
    ssh 10.10.1.$i python3 ~/code/ppuda_experiment/experiments/ddp_models.py --iface enp130s0f1 --ip 10.10.1.1 --rank `expr $i - 1` --length $2 --model $1 --size $3 &
  else
    ssh 10.10.1.$i python3 ~/code/ppuda_experiment/experiments/ddp_models.py --iface enp130s0f0 --ip 10.10.1.1 --rank `expr $i - 1` --length $2 --model $1 --size $3 &
  fi
done

