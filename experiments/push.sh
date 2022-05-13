#!/bin/sh
cd ~/code/ppuda_experiment/
git add experiments/ddp_models.py
git commit -m 'ddp_models.py update'
git push
scp ~/code/ppuda_experiment/experiments/ddp_models.py eduardoc@clnode071.clemson.cloudlab.us:/users/eduardoc/code/ppuda_experiment/experiments
