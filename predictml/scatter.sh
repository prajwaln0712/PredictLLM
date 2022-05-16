#!/bin/bash

#halt case (tell nodes to kill python and hogger processes)
if [ $1 == "halt" ]; then
  for i in $(seq 1 $2)
  do
    nohup ssh 10.10.1.$i sudo pkill res_hog >nohup.out 2>>nohup.out &
    nohup ssh 10.10.1.$i pkill python3 >nohup.out 2>>nohup.out &
  done
  wait
  exit
fi


# check if correct number of parameters was passed
if [ "$#" -ne 6 ]; then
    echo "usage: ./scatter.sh [all|model_name] [image_length] [min_num_nodes] [max_num_nodes] [num_cpus] [ram_per_cpu]"
    echo "usage: ./scatter.sh halt [num_nodes]"
    exit
fi

all_models=("resnet18" "alexnet" "vgg16" "squeezenet1_0" "densenet161" "googlenet" "shufflenet_v2_x1_0", "mobilenet_v2" \
"mobilenet_v3_large" "mobilenet_v3_small" "resnext50_32x4d" "wide_resnet50_2" "mnasnet1_0", "efficientnet_b0" \
"efficientnet_b1" "efficientnet_b2" "efficientnet_b3" "efficientnet_b4" "efficientnet_b5", "efficientnet_b6" \
"efficientnet_b7" "regnet_y_400mf" "regnet_y_800mf" "regnet_y_1_6gf" "regnet_y_3_2gf", "regnet_y_8gf" \
"regnet_y_16gf" "regnet_y_32gf" "regnet_y_128gf" "regnet_x_400mf" "regnet_x_800mf", "regnet_x_1_6gf" \
"regnet_x_3_2gf" "regnet_x_8gf" "regnet_x_16gf" "regnet_x_32gf" "vit_b_16" "vit_b_32", "vit_l_16" \
"vit_l_32" "convnext_tiny" "convnext_small" "convnext_base" "convnext_large")

if [ $1 == "all" ]; then
#    models=$all_models
    models=("${all_models[@]}")
    echo "training the following models: ${all_models[*]}"
    echo ""
else
    read -a models <<< "$1"
fi

#for model in "${models[@]}"; do
#    echo "$model"
#done
#exit


for model in "${models[@]}"
do
  if [ $5 -ne 0 ]; then
    for i in $(seq 1 $4)
    do
      nohup ssh 10.10.1.$i sudo /users/eduardoc/res_hog 3600000 $5 $6 >nohup.out 2>>nohup.out &
    done
  fi
  for size in $(seq $3 $4)
  do
    echo "asking $size node(s) to train $model model with image length $2"
    for i in $(seq 1 $size)
    do
      if [ $i -eq 127 ] # if there is any node with a weird nic name, adjust accordingly
      then
        nohup ssh 10.10.1.$i python3 ~/ddp_run.py --iface enp130s0f1 --ip 10.10.1.1 --rank `expr $i - 1` --length $2 --model $model --size $size >nohup.out 2>>nohup.out &
      else
        nohup ssh 10.10.1.$i python3 ~/ddp_run.py --iface enp130s0f0 --ip 10.10.1.1 --rank `expr $i - 1` --length $2 --model $model --size $size >nohup.out 2>>nohup.out &
      fi
    done
    wait
  done
  if [ $5 -ne 0 ]; then
    for i in $(seq 1 $4)
    do
      nohup ssh 10.10.1.$i sudo pkill res_hog >nohup.out 2>>nohup.out &
      nohup ssh 10.10.1.$i pkill python3 >nohup.out 2>>nohup.out &
    done
  fi
done