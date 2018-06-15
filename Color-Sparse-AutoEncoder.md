# Programming Assignment: Learning color features with Sparse AutoEncoders

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/colorSparAE).

## Overview

The goal of this exercise is to use an AutoEncoder with a linear output layer to learn color features. Each test image is an 8 x 8 RGB image, containing 192 bits of information. The end goal is to reproduce these pictures accurately and take a picture of the hidden layer.

The AutoEncoding code is rather straightforward, with just a small change to the output hypothesis.
Instead of taking the sigmoid of the linear hypothesis, we simply leave the output layer to be linear.