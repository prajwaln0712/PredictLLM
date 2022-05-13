# predictML

please check subdir predictml/ for the files directly related to predictML experiments


# cluster setup (instructions for cloudlab)

## setup node 0
- copy auth key to node 0
- copy files to node 0: res_hog, ddp_run.py, setup_vms.sh and scatter.sh

## setup nodes from node 0
```
ssh [node_0_hostname]
./setup_vms.sh [num_nodes]
```

## run workload form node 0
```
ssh [node_0_hostname]
./scatter [all|model_name] [image_length] [min_num_nodes] [max_num_nodes]"
```


# attribution notice
this repo was originally forked from ppuda repo

