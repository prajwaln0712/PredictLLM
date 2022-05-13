#!/bin/sh

# check if 3 parameters were passed
# params = model, image_length, world_size
if [ "$#" -ne 3 ]; then
    echo "usage: ./scatter.sh [model_name] [image_length] [num_nodes]"
    exit
fi

echo asking $3 nodes to train $1 model with image length $2

# if there is any node with a weird nic name, adjust accordingly
for i in $(seq 1 $3)
do
  if [ $i -eq 27 ]
  then
    ssh 10.10.1.$i python3 ~/ddp_run.py --iface enp130s0f1 --ip 10.10.1.1 --rank `expr $i - 1` --length $2 --model $1 --size $3 &
  else
    ssh 10.10.1.$i python3 ~/ddp_run.py --iface enp130s0f0 --ip 10.10.1.1 --rank `expr $i - 1` --length $2 --model $1 --size $3 &
  fi
done

