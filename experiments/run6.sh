#!/bin/sh
multipass exec vm-c1-m1 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 0 --size 6 --device ens3 >0.out &
multipass exec vm-c1-m2 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 1 --size 6 --device ens3 >1.out &
multipass exec vm-c1-m3 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 2 --size 6 --device ens3 >2.out &
multipass exec vm-c1-m4 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 3 --size 6 --device ens3 >3.out &
multipass exec vm-c2-m1 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 4 --size 6 --device ens3 >4.out &
multipass exec vm-c2-m2 -- python3 /home/ubuntu/code/ppuda_experiment/experiments/disttorch.py --ip 10.188.75.248 --rank 5 --size 6 --device ens3 >5.out &
