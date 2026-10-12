# 3. operator: bias, ReLU, and Softmax
* add_bias: Y = AB + b
* relu: ReLU(x) = max(0, x).
* softmax: Performs numerically stable softmax on each row.

## run
```diff
python3 tools/gen_ops_ref.py
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

### output example
```diff
$ python3 tools/gen_gemm_ref.py
written tests/gemm_ref.txt

$ ./build/test_ops
hand-computed ok

$ ./build/test_ops ./tests/ops_ref.txt
hand-computed ok
case 0 (1x10): bias 0  relu 0  softmax 3.63798e-12
case 1 (4x10): bias 0  relu 0  softmax 1.49012e-08
case 2 (3x128): bias 0  relu 0  softmax 2.98023e-07
case 3 (2x5): bias 0  relu 0  softmax 1.19209e-07
numpy comparison ok
```