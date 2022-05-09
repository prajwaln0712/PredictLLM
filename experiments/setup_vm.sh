#!/bin/sh

#create vm specifying number of cpus and ram size, e.g.
#multipass launch ubuntu -n vm-c1-m3 -c 1 -m 3G

if [ "$#" -ne 1 ]; then
    echo "usage: ./setup_vm.sh [num_nodes]"
    exit
fi


FILE=/users/eduardoc/code/ppuda_experiment/experiments/ddp_models.py

if test -f "$FILE"; then
    echo "$FILE exist locally"
else
    echo please make sure you copy ddp_models.py over to node 0
    exit
fi

echo setting up $1 nodes ...

for i in $(seq 1 $1)
do
    ssh 10.10.1.$i sudo apt update &
    ssh 10.10.1.$i sudo apt -y install python3-pip &
    ssh 10.10.1.$i pip3 install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu &
    ssh 10.10.1.$i mkdir -p code/ppuda_experiment/experiments &
    scp $FILE eduardoc@10.10.1.$i:/users/eduardoc/code/ppuda_experiment/experiments/ddp_models.py &
done







#scp -r ~/code/ppuda_experiment/experiments/* eduardoc@clnode062.clemson.cloudlab.us:/users/eduardoc/code/ppuda_experiment/experiments

