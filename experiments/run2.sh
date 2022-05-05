#!/bin/sh
multipass exec vm-c1-m1 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 0 --size 2 --device ens3 >0.out &
multipass exec vm-c1-m2 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 1 --size 2 --device ens3 >1.out &
