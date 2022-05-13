# Emulates blocking of CPU and memory resources.

## Pre-requisites:
gcc and openmp.
Tested using G++ 9.4.0 on Ubuntu 18.04 and G++ 9.3.0 on  Ubuntu 20.04

## Compile
```
sudo apt install libomp-dev
g++ -fopenmp res-hog.cpp -o res-hog
```

# Bind threads to CPU or spread among all CPUs (bash)
```
export OMP_PROC_BIND=true
# or
export OMP_PROC_BIND="spread"
```

# Bind threads to CPU or spread among all CPUs (tcsh)
```
setenv OMP_PROC_BIND true
# or
setenv OMP_PROC_BIND "spread"
```

## Run (on bash)
```
sudo ./res-hog <duration_in_ms> <num_cpus_to_occupy> <mem_per_cpu_in_gb>
# e.g.
sudo ./res_hog 10000 10 1
```
