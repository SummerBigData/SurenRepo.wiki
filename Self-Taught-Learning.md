# Programming Assignment: Self-Taught Learning

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/SelfTaughtLearning).

## Overview

The goal of this exercise is to use an auto-encoder with a softmax neural network to classify the MNIST dataset. The auto-encoder is to learn the features of numbers by training on JUST the 5-9 values in the full dataset. Now, the neural network taps into these learned features and trains on the first half of the 0-4 data, only learning one theta matrix. Finally, the network is tested on the second half of the 0-4 data. By never teaching the autoencoder the digits the user acutally wants to learn, it can only learn the general features of numbers. Therefore, if this works, it is a proof of concept that if there is limited training data, a network can be taught more general data without labels first, and then be taught the limited training data to best maximize performance.

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/NetworkLayout.png)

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

### Auto-encoder Results

Once the AutoEncoder was working, I decided to explore the parameter space. I fixed beta at 3 and explored different lambdas. I also fixed lambda at 10 and explored different betas. After each run, I also calculated the average seperation with the same equation as before. I am testing the AutoEncoder with the same data used for training, the MNIST dataset with only numbers 5-9. This info is presented in the plots below:

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/m29404All.png)

As we can see, if the goal was to reproduce the dataset, there is definitely a best value of lambda, at 0.1. However, since the goal was to get the best hidden layer images, I chose Lambda = 10 to explore the beta values with. I decided that Lambda = 10 and Beta = 0.5 was the best for the softmax neural network.

### Softmax Neural Network Results

Now that the best autoencoder W1 and b1 values were chosen, I could begin to train the neural network on the 0-4 digits. There was one free parameter lambda to choose to find the best scoring network. I call this parameter lambda2 and the lambda in the AutoEncoder lambda1.

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/tableau04L1.png)

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/Tableau09L1L2plot.png)

For some reason, even though the test and training set were seperate, the best performing network had a lambda2 value as close to zero as possible.

### Fun with the Hidden Layer

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/Activ10000Tol-4Lamb50.0beta0.5.png)

### Ideal Number??

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/IdealNumb.png)