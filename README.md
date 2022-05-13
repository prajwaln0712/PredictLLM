# predictML

please check subdir predictml/ for the files directly related to predictML experiments


# cluster setup (instructions for cloudlab)

## setup node 0
- copy auth key to node 0
- copy files to node 0: res_hog, ddp_run.py, setup_vm.sh and scatter.sh

## setup nodes from node 0
```
ssh [node_0_hostname]
./setup_vm.sh [num_nodes]
```

## run workload form node 0
```
ssh [node_0_hostname]
./scatter [model_name] [image_length] [num_nodes]"
```


# attribution notice
this repo was originally forked from ppuda repo

