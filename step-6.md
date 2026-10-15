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