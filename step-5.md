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