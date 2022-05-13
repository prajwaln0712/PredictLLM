# Emulates blocking of CPU and memory resources.

## Pre-requisites:
gcc and openmp. Tested using G++ 9.4.0 on Ubuntu 18.04

## Compile
```
sudo apt install libomp-dev
g++ -fopenmp res-hog.cpp -o res-hog
```

## Run
```
# Bind threads to CPU
export OMP_PROC_BIND=true
# Spread hogging across all available CPUs to not pressurize any NUMA
export OMP_PROC_BIND="spread"

./res-hog <duration_in_ms> <num_cpus_to_occupy> <mem_per_cpu_in_gb>
```

