# Performance

The current reference workload exercises an i7-12700 with one application thread. The sparse format conversion is linear; SpGEMM cost includes intermediate expansions, not just retained entries. SpMM exploits contiguous dense RHS data with AVX2 or Advanced SIMD.

See [measurements](BENCHMARKS.md) for observed numbers. Parallel scaling, cache profiling, real-dataset runs, storage cold-cache trials and numerical solver profiling remain open.
