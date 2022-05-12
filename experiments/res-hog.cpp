// Emulates blocking of CPU and memory resources.
// Compile using: g++ -fopenmp res-hog.cpp -o res-hog
// Run using: ./res-hog <duration_in_ms> <threads_per_node> <mem_per_thread>
// Example usage for running 4 threads, each consuming 2 GB DRAM for 50 s./res-hog 50000 4 2

#include <iostream>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#include <chrono>
#include <omp.h>
#include <cstring>
#include <cassert>
#define ull_t unsigned long long int
using namespace std;
using namespace std::chrono;

void thread_func(int id, ull_t duration_ms, size_t mem_size) {
        ull_t time_elapsed = 0;
        auto start = high_resolution_clock::now();
        void *addr = malloc(mem_size);
        std::cout << "Mallocing " << mem_size << std::endl;
        std::memset(addr, id, mem_size);
        int ret = mlock(addr, mem_size);
        assert(ret==0);
        while (time_elapsed < duration_ms) {
                auto stop = high_resolution_clock::now();
                time_elapsed = duration_cast<milliseconds>(stop - start).count();
        }
        munlock(addr, mem_size);
        // std::cout << "Exiting thread ID: " << id << std::endl;
}

int main(int argc, char *argv[]) {
        ull_t duration_ms = 1000;
        int num_threads = 4;
        size_t mem_per_thread_gb = 1 << 30;
        if (argc > 1)
                duration_ms = std::stoull(argv[1]);
        if (argc > 2)
                num_threads = std::stoi(argv[2]);
        if (argc > 3)
                mem_per_thread_gb *= std::stod(argv[3]);
        std::cout << "Launched process " << getpid() << " with " << num_threads << " threads, mem per thread (GB) " << (mem_per_thread_gb >> 30) << " duration (in ms) " << duration_ms << endl;
        omp_set_num_threads(num_threads);
        #pragma omp parallel
        {
                thread_func(omp_get_thread_num(), duration_ms, mem_per_thread_gb);
        }
        std::cout << "Completed process " << getpid() << std::endl;
}

