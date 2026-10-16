# 7. Benchmark and Optimization

## (1) Matrix multiplication optimization
Add gemm_ikj and gemm_blocked in ops.cpp   
For information on matmul optimization, please refer to the previous project: [mini-neural-net-inference-engine](https://github.com/HuajingLin/mini-neural-net-inference-engine).

## (2) Benchmark program
bench/bench_gemm.cpp: For each shape and version, perform a warm-up run first, then conduct five test rounds and record the fastest time.
```diff
# $ ./build/bench_gemm
MxKxN               naive(ijk)             ikj         blocked   (GFLOPS, higher is better)
256x784x128               2.25           16.35           20.05   checksum diff: 0.0e+00
256x128x64                2.92           16.10           19.84   checksum diff: 0.0e+00
256x64x10                 3.52            8.10            7.76   checksum diff: 0.0e+00
1x784x128                 2.24           16.36           17.33   checksum diff: 0.0e+00
```
## (3) Consistency testing
tests/test_gemm_variants.cpp - The shapes were deliberately chosen to include boundary cases—K=65 (just exceeding KC=64 by one) and N=129 (just exceeding NC=128 by one)—to test the handling of block tails; the output buffer was pre-filled with garbage values ​​to verify the "overwrite rather than accumulate" semantics.
```diff
# $ ./build/test_gemm_variants
ikj         1x   1x   1  max abs err vs naive: 0
blocked     1x   1x   1  max abs err vs naive: 0
ikj         2x   3x   2  max abs err vs naive: 0
blocked     2x   3x   2  max abs err vs naive: 0
ikj         3x   5x   7  max abs err vs naive: 0
blocked     3x   5x   7  max abs err vs naive: 0
ikj        17x 100x  33  max abs err vs naive: 0
blocked    17x 100x  33  max abs err vs naive: 0
ikj         5x  65x 129  max abs err vs naive: 0
blocked     5x  65x 129  max abs err vs naive: 0
ikj        64x 784x 128  max abs err vs naive: 0
blocked    64x 784x 128  max abs err vs naive: 0
ikj         1x 784x 128  max abs err vs naive: 0
blocked     1x 784x 128  max abs err vs naive: 0
gemm variants ok
```
## (4) Comparison: Enable native instruction sets (AVX2, etc.)
```diff
# $ cmake -S . -B build-native -DMINI_NATIVE=ON
# $ cmake --build build-native
# $ ./build-native/bench_gemm
MxKxN               naive(ijk)             ikj         blocked   (GFLOPS, higher is better)
256x784x128               2.25           23.72           29.58   checksum diff: 1.9e-04
256x128x64                2.99           28.92           27.70   checksum diff: 2.0e-05
256x64x10                 3.57            8.49            7.83   checksum diff: 1.3e-05
1x784x128                 2.26           31.07           28.40   checksum diff: 4.9e-05
```
## (5) Inference Optimization
Accuracy remains 97.54%; the execution time changed.
```diff
# $ ./build/mnist_infer models/mnist_mlp.bin \
    data/MNIST/raw/t10k-images-idx3-ubyte \
    data/MNIST/raw/t10k-labels-idx1-ubyte
accuracy: 9754/10000 = 97.54%
- time: 0.135 s (74349 images/s, includes preprocessing)

before:
accuracy: 9732/10000 = 97.54%
- time: 0.988 s (10214 images/s, includes preprocessing)

- 0.988 s -> 0.135 Approximately 7.3 times
```

# Conclusion
After optimizing, benchmarking, and selecting a fast matrix multiplication (matmul) algorithm, the speed increased by 7.3 times while the results remained unchanged.