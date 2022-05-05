#!/bin/sh
multipass exec vm-c1-m1 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 0 --size 4 --device ens3 >0.out &
multipass exec vm-c1-m2 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 1 --size 4 --device ens3 >1.out &
multipass exec vm-c1-m3 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 2 --size 4 --device ens3 >2.out &
multipass exec vm-c1-m4 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 3 --size 4 --device ens3 >3.out &
