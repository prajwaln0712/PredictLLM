#!/bin/sh

if [ "$#" -ne 1 ]; then
    echo "usage: ./setup_vm.sh [num_nodes]"
    exit
fi

FILE1=/users/eduardoc/ddp_run.py
FILE2=/users/eduardoc/res_hog

#if [test -f "$FILE1"] && [test -f "$FILE2"]; then
if [ -f "$FILE1" ] && [ -f "$FILE2" ]; then
    echo "$FILE1 and $FILE2 exist locally"
else
    echo please make sure you copy res_hog and ddp_run.py over to node 0
    exit
fi

echo setting up $1 nodes ...

for i in $(seq 1 $1)
do
    ssh 10.10.1.$i -o "StrictHostKeyChecking no" sudo apt update &
done
wait

for i in $(seq 1 $1)
do
    ssh 10.10.1.$i sudo apt -y install python3-pip &
done
wait

for i in $(seq 1 $1)
do
    ssh 10.10.1.$i pip3 install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu &
#    ssh 10.10.1.$i mkdir -p code/ppuda_experiment/experiments &
    scp $FILE1 eduardoc@10.10.1.$i:/users/eduardoc/ &
    scp $FILE2 eduardoc@10.10.1.$i:/users/eduardoc/ &
done
wait