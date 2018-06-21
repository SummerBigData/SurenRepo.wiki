# Programming Assignment: Learning color features with Sparse AutoEncoders

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/colorSparAE).

## Overview

The goal of this exercise is to use an AutoEncoder with a linear output layer to learn color features. Each test image is an 8 x 8 RGB image, containing 192 bits of information. The end goal is to reproduce these pictures accurately and take a picture of the hidden layer.

The AutoEncoding code is rather straightforward, with just a small change to the output hypothesis.
Instead of taking the sigmoid of the linear hypothesis, we simply leave the output layer to be linear.

The challenge was in whitening the images before the autoencoder. This took a long time to get right, especially since we didn't have examples to look and and still don't know what it exactly does.

The hidden layer size is 400, larger than the input size. This is to learn as many features as possible. Another change is to use a linear output layer to better match the input images. The math for this can be found [here](http://deeplearning.stanford.edu/wiki/index.php/Linear_Decoders).

## Three python codes were written

Grabbing the data and whitening the images [here](https://github.com/SummerBigData/SurenRepo/blob/master/colorSparAE/dataPrepColor.py).

Implementing the color sparse autoencoder, outputs the best W and b vlaues [here](https://github.com/SummerBigData/SurenRepo/blob/master/colorSparAE/stlAEcolor.py).

Testing the best W and b values, including plotting the activations [here](https://github.com/SummerBigData/SurenRepo/blob/master/colorSparAE/stlAEcolorTester.py).

## Results

Getting this to work was pretty hard, but finally, i found that a lambda of 0.003, rho of 0.035, and beta of 5 works well. I was going to include a picture of the whitening before and after, but the images turned out not so great due to the different mean pixel values.

I was able to get this great picture of the activation layer though!

![](https://github.com/SummerBigData/SurenRepo/blob/master/colorSparAE/res2/aHLm100000Tol-4Lamb0.003beta5.0.png)
