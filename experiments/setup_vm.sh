#!/bin/sh

#create vm specifying number of cpus and ram size, e.g.
#multipass launch ubuntu -n vm-c1-m3 -c 1 -m 3G

sudo apt update
sudo apt -y install python3-pip
pip3 install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu

