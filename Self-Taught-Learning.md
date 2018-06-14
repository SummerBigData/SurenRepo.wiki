# Programming Assignment: Self-Taught Learning

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/SelfTaughtLearning).

## Overview

The goal of this exercise is to use an auto-encoder with a softmax neural network to classify the MNIST dataset. The auto-encoder is to learn the features of numbers by training on JUST the 5-9 values in the full dataset. Now, the neural network taps into these learned features and trains on the first half of the 0-4 data, only learning one theta matrix. Finally, the network is tested on the second half of the 0-4 data.

## insert picture of network

The pictures are 28 x 28, so length 784. To better learn the features in the numbers, the hidden layer has length 200 (fairly large) and the output layer is again 10. We use the regular autoencoder math for the AE, but use a softmax final layer in the neural network.

The final hypothesis (a2 -> a3) is:

![](http://deeplearning.stanford.edu/wiki/images/math/a/c/0/ac01dec43af1013d8b4f8228bc10ce42.png)

Which requires the regularized cost function to be:

![](http://deeplearning.stanford.edu/wiki/images/math/4/7/1/471592d82c7f51526bb3876c6b0f868d.png)

And the gradient to be:

![](http://deeplearning.stanford.edu/wiki/images/math/3/a/f/3afb4b9181a3063ddc639099bc919197.png)

## Five Python Codes were Written for this assignment

Generating the truncated data sets (0-4, 5-9, or 0-9) [here](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/dataPrep.py).

Calculating the best W1 and b1 values (the autoencoder) [here](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/stlAE.py).

Testing the autoencoder, outputting the activations of W1, etc. [here](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/stlAETester.py).

Calculating the best W2 and b2 values (the softmax neural network) [here](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/stlSOFT.py).

Testing the softmax neural network (testing the whole thing, basically) [here](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/stlSOFTTester.py).

## Results

### Autoencoder Results

### Softmax Neural Network Results

By picking an Autoencoder trial of Lambda = 10, Beta = 0.5 I plotted the percent correct for each lambda value, for each number
