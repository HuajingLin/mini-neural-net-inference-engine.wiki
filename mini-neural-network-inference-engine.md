# 1. Tensor

## (1) Shape - Describe the logical structure
shape_ = {2, 3} Represents a matrix with two rows and three columns.
## (2) Data - Save actual data
data_ = {0, 0, 0, 0, 0, 0} Store all elements in a contiguous one-dimensional memory block.
## (3) Convert a 2D index to a 1D index.
For a row-major 2D matrix: index = r × cols + c   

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
  Afterwards the row sums to 1, give or take float rounding.   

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
# 4. Linear layer + Sequential Executor

## (1) In neural networks, a "layer" can represent a network layer; for example:
* Fully connected layer（Linear）
* Activation layer（ReLU）
* Convolutional layer（Convolution）
* Pooling layer（Pooling）

## (2) class Sequential 
A simple neural network container, `Sequential`, has been implemented.    
Its core concept is to store multiple network layers in sequence and pass the input data through each layer one by one to ultimately produce the output. 
   
## (3) emplace()：Create a layer and join the network.
```diff
template <typename L, typename... Args> L& emplace(Args&&... args) {
-    auto p = std::make_unique<L>(  std::forward<Args>(args)... );
     L& ref = *p;
     layers_.push_back(std::move(p));
     return ref;
}
```
It performs the following function: it creates a layer based on the provided type and parameters,    
stores it in the network, and then returns a reference to that layer.    
These objects are added to the container one by one.   
It can be:   
model.emplace<Linear>(weights, bias);   
model.emplace<ReLU>();   
   
### C++ templates.
L: The type of layer to create, such as Linear or ReLU.    
Args...：A variadic template parameter used to accept the parameter types of the constructor.   

## (4) forward(): Pass the input through each layer sequentially.
```diff
Tensor forward(Tensor x) const {
    for (const auto& layer : layers_) { 	//Iterate through all layers in the container.
        x = layer->forward(std::move(x)); 	//After processing at each layer, the new output is passed to the next layer.
    }
    return x;	//Return the output of the last layer.
}
```
This is a core feature of Sequential.   
const: The forward pass reads only the network structure and does not modify the list of layers within the container.
   
## (5) test_hand_computed() Step-by-step calculation
it uses manual calculations to verify the correctness of the network's output.

### $\color{green}{\text{Step 1:}}$ Construct the first Linear layer; the calculation for Linear is Y = XW + b.
```diff
model.emplace<Linear>(
    Tensor({2, 2}, {1, -1, 2, 0}),
    Tensor({2}, {0, -1})
);
```
The weight matrix is: Tensor({2, 2}, {1, -1, 2, 0}),   
The bias is: Tensor({2}, {0, -1})   
The input is: Tensor({2, 2}, {1, 2, -1, 0})   
Y_1= {5, -2, -1, 0}   

### $\color{green}{\text{Step 2:}}$ Pass through ReLU
model.emplace<ReLU>();    
Perform on each element: ReLU(x) = max(0,x)   
   
Y_2= {5, 0, 0, 0}   
   
### $\color{green}{\text{Step 3:}}$ Pass through the second Linear layer.
```diff
model.emplace<Linear>(
    Tensor({2, 1}, {1, 3}),
    Tensor({1}, {-1})
);
```
Y3 = Y2W2 + b2

Obtain the final output:
y = Tensor({2, 1}, {4, -1})
This is precisely the expected result from the test.   
This represents the basic structure of a simplified neural network framework:    
each layer handles its own computations, while the `Sequential` component organizes these layers and chains together the entire forward propagation process.   

## (6) test_mnist_shape() 
This is a shape test designed for neural networks.    
It constructs a network similar to an MNIST handwritten digit classifier and verifies the number of layers, input and output dimensions, and whether the Softmax output meets expectations.   
The primary objective is to verify that a 6-layer network can accept an input with a shape of 3 × 784 and produce an output with a shape of 3 × 10;    specifically, when the scores for all 10 categories are zero, the Softmax function should output a probability of approximately 0.1 for each category. 
```diff
Sequential model;
model.emplace<Linear>(Tensor({784, 128}), Tensor({128}));
model.emplace<ReLU>();
model.emplace<Linear>(Tensor({128, 64}), Tensor({64}));
model.emplace<ReLU>();
model.emplace<Linear>(Tensor({64, 10}), Tensor({10}));
model.emplace<Softmax>();
```
### The network structure is as follows: 
```diff
- Input Layer
3 × 784
3 images, each with 784 pixel features
   ↓
- Linear 1
784 → 128
Weight shape: 784 × 128
   ↓
- ReLU
   ↓
- Linear 2
128 → 64
Weight shape: 128 × 64
   ↓
- ReLU
   ↓
- Linear 3
64 → 10
Outputs scores for 10 categories
   ↓
- Softmax
Converts the 10 scores for each sample into a probability distribution
   ↓
- Output: 3 × 10
```
MNIST is a handwritten digit dataset; each image is typically 28 × 28 pixels,    
resulting in: 28 × 28 = 784   
input features when flattened.    
The classification targets are the digits 0 through 9, totaling 10 categories.   
   
`Tensor({3, 784})` specifies only the shape; it does not explicitly define the element values.    
The actual numerical values ​​depend on how the Tensor constructor initializes the data.    
If it defaults to filling with zeros, the input becomes an all-zero matrix.   
   
## (7) test_shape_errors() 
This is an exception test designed to verify whether the neural network can promptly detect issues and raise an exception when encountering incorrect tensor shapes.   
   
While the preceding tests primarily check whether the network operates correctly, this specific test verifies whether the network properly reports an error when faced with invalid input.   
   
The code covers two test scenarios:   
Incorrect input dimension: The `Linear` layer expects an input with 4 columns, but receives 5.   
Incorrect bias dimension: The `Linear` layer has an output dimension of 2, but the bias length is 3.  

### a. Why does inputting `Tensor({1, 5})` cause an error?
When multiplying two matrices, their inner dimensions must match;    
specifically, the number of columns in the input matrix must equal the number of rows in the weight matrix.   
   
### b. Why should an incorrect bias length also trigger an exception?   
The number of columns in the matrix must match the bias length (based on the equation $y = xw + b$).  
   
## output example
```diff
$ build/test_model
hand-computed ok
mnist shape ok
shape errors ok

$ ctest --test-dir build --output-on-failure
Test project /home/lin/mini_infer/build
    Start 1: tensor
1/4 Test #1: tensor ...........................   Passed    0.00 sec
    Start 2: gemm
2/4 Test #2: gemm .............................   Passed    0.04 sec
    Start 3: ops
3/4 Test #3: ops ..............................   Passed    0.00 sec
    Start 4: model
4/4 Test #4: model ............................   Passed    0.00 sec

100% tests passed, 0 tests failed out of 4

Total Test time (real) =   0.05 sec
```

# 5. PyTorch train and export weights; C++ load weights, inference

PyTorch training → Export MINI weights → C++ loading → Forward inference → Compare with PyTorch reference output.   

## (1) $ python tools/export_mnist.py
Train a neural network for handwritten digit recognition using PyTorch, then export the model weights and test samples into custom binary files for loading and inference by a C++ program, and verify that the C++ computation results match those of PyTorch.   
   
Download MNIST dataset for the first time.
   
Load the MNIST dataset
28 × 28 handwritten digit images; labels 0–9
### &emsp;&emsp; $\color{red}{\text{↓}}$
Build and train the neural network
784 → 128 → 64 → 10
###  &emsp;&emsp; $\color{red}{\text{↓}}$
Evaluate model accuracy
Perform predictions on 10,000 test images (PyTorch test accuracy)
###  &emsp;&emsp; $\color{red}{\text{↓}}$
Export model and reference data
mnist_mlp.bin and mnist_ref.bin

### $\color{red}{\text{File format}}$ &emsp;&emsp; ( Little Endian )
```
├───────────────────────────|
│ MINI              4 bytes │
├───────────────────────────|
│ Version           4 bytes │
├───────────────────────────|
│ Number of tensors 4 bytes │
├───────────────────────────|
│ Name length       4 bytes │ <- Tensor 1
├───────────────────────────|
│ Name string      10 bytes │
├───────────────────────────|
│ Dimension         4 bytes │
├───────────────────────────|
│ Shape             8 bytes │
├───────────────────────────|
│ Data              n bytes │ <- the size specified from the shape
├───────────────────────────|
  next tensor                 <- Tensor 2
  ...
```

### output example
```diff
# $ python tools/export_mnist.py
# Download mnist..
100.0%
100.0%
100.0%
100.0%

PyTorch test accuracy: 0.9754
written models/mnist_mlp.bin, models/mnist_ref.bin
```
## (2) ./build/test_weights
Replicate PyTorch forward computation and compare output results
### Overall execution flow:  
Load two binary files    
mnist_mlp.bin: Model weights   
mnist_ref.bin: Input, labels, and reference logits   
###  &emsp;&emsp; $\color{red}{\text{↓}}$
Construct C++ neural network
mini::build_mlp(weights)
###  &emsp;&emsp; $\color{red}{\text{↓}}$
Execute forward pass
mini::Tensor logits = model.forward(input)
###  &emsp;&emsp; $\color{red}{\text{↓}}$
Compare outputs
Maximum absolute error, predicted class discrepancy, classification accuracy
###  &emsp;&emsp; $\color{red}{\text{↓}}$
Check for success
Error < 1e-3 and predicted classes are identical

### output example
```diff
# $ ./build/test_weights ./models/mnist_mlp.bin ./models/mnist_ref.bin
samples: 100
max abs logits error vs PyTorch: 1.07288e-05
prediction mismatches vs PyTorch: 0
accuracy on these samples: 99/100
weights alignment ok

```
## (3) How does the model generate numerical predictions step by step?
Layer-by-layer composition: from small features to larger concepts
784 pixels
####  &emsp;&emsp; $\color{red}{\text{↓}}$ &emsp;&emsp;Linear + ReLU
128 features (small fragments like strokes, edges, and angles)
####  &emsp;&emsp; $\color{red}{\text{↓}}$ &emsp;&emsp;Linear + ReLU
64 features (combinations of small fragments: loops, straight lines with hooks, etc.)
####  &emsp;&emsp; $\color{red}{\text{↓}}$ &emsp;&emsp;Linear
10 scores (logits): the "score" for each digit from 0 to 9

# 6. Full test set evaluation + Single-image inference
## (1) read data file MNIST
conversion Big-Endian to Little-Endian: uint32_t read_be32

 On the Python side, `ToTensor` and `Normalize((0.1307,), (0.3081,))` are used.   
 x = (pixel / 255 - 0.1307) / 0.3081

## (2) Load weights and build the model.
Sequential model = build_mlp(load_tensors(argv[1]));&emsp;// models/mnist_mlp.bin

## (3) Load images and labels.
MnistImages images = load_mnist_images(argv[2]);&emsp;&emsp;// data/t10k-images-idx3-ubyte   
std::vector<uint8_t> labels = load_mnist_labels(argv[3]);&emsp;// data/t10k-labels-idx1-ubyte   

## (4) Single-image inference
Tensor logits = model.forward(mnist_batch(im, idx, 1)); 

## (5) evaluate the entire test set
void run_eval() 

## (6) Run
### The entire test set
```diff
./build/mnist_infer models/mnist_mlp.bin \
    data/MNIST/raw/t10k-images-idx3-ubyte \
    data/MNIST/raw/t10k-labels-idx1-ubyte

- accuracy: 9732/10000 = 97.54%
time: 0.988 s (10214 images/s, includes preprocessing)
```

### Single image (7th image)
```diff
./build/mnist_infer models/mnist_mlp.bin \
data/MNIST/raw/t10k-images-idx3-ubyte \
data/MNIST/raw/t10k-labels-idx1-ubyte 7







                        ++**
                    --##%%%%
                    %%%%%%%%++
                  ++%%%%%%%%%%%%==
                ..%%%%##**%%%%%%%%
                ::%%**    --##%%@@##
                --%%::      **%%%%**
                **%%++      %%%%%%==
                --%%##..--++%%%%%%%%..
                  %%%%%%%%%%**..##%%++
                  ::%%@@%%++    ==%%##..
                    ::++++        **%%++
                                  --%%##
                                    ++%%==
                                    ..%%%%..
                                      ==%%**
                                        ##%%..
                                        ..%%++
                                          **%%..
                                            ##::



+ image #7   label: 9   prediction: 9   (correct)
 0: 0.0000
 1: 0.0000
 2: 0.0001
 3: 0.0031
 4: 0.0001
 5: 0.0000
 6: 0.0000
 7: 0.0029
 8: 0.0000
 9: 0.9939
```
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