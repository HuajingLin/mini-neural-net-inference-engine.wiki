# 1. sensor

## (1) Shape - Describe the logical structure
shape_ = {2, 3} Represents a matrix with two rows and three columns.
## (2) Data - Save actual data
data_ = {0, 0, 0, 0, 0, 0} Store all elements in a contiguous one-dimensional memory block.
## (3) Convert a 2D index to a 1D index.
对于行优先的二维矩阵：index = r × cols + c   

# 2. GEMM
GEMM: General Matrix Multiplication 
## (1) gen_gemm_ref.py
Randomly generate several sets of test data for matrix multiplication (GEMM), compute the correct results using NumPy, and write the input matrices and reference results to the file `tests/gemm_ref.txt` for use in subsequent tests.   
   
ravel() flattens a multi-dimensional array into a one-dimensional array, using C-style order (row-major order) by default.
```diff
# Such as the following:
Number of test cases
M K N
All elements of A
All elements of B
All elements of C
M K N
All elements of A
All elements of B
All elements of C
…
```
## (2) matmul   

C = A @ B  #  Equivalent to:
C = np.matmul(A, B)

## (3) Test_gemm.cpp
 read the file gemm_ref.txt CHECK(max_err < 1e-3f);
If the maximum error is less than 0.001, pass.
```diff
$ ./build/test_gemm ./tests/gemm_ref.txt
hand-computed ok
case 0 (1x1x1): max abs err = 0
case 1 (2x3x2): max abs err = 5.96046e-08
case 2 (5x7x3): max abs err = 1.19209e-07
case 3 (16x784x128): max abs err = 9.15527e-05
case 4 (1x128x10): max abs err = 5.72205e-06

numpy comparison ok
```
## (4) ctest
```diff
$ ctest --test-dir build --output-on-failure
Test project /home/lin/mini_infer/build
    Start 1: tensor
1/2 Test #1: tensor ...........................   Passed    0.00 sec
    Start 2: gemm
2/2 Test #2: gemm .............................   Passed    0.03 sec
```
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