### Programming Assignment: Convolution and Pooling

the accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/convoNN).

## Overview

The goal of this exercise is to identify planes, cats, dogs, and cars using a convolutional neural network. Each image is a 64 x 64 x 3 RGB image with 12288 float values of data. The convolutional process maps it to a 400 x 3 x 3 image with float values of data. From here. we pass it through a neural network with a softmax classifier to categorize it into the four choices.

The challenge here was in writing the convolution code as well as writing a neural network with a logistic hypothesis for a1 to a2 and a softmax hypothesis from a2 to a3. The instructions for this assignment are found [here](http://deeplearning.stanford.edu/wiki/index.php/Exercise:Convolution_and_Pooling).

## Five python codes were written

dataPrep.py: Grab the training or testing data and whiten the data [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/dataPrep.py).

CandP.py: Read either sets of data and generate a convolved and pooled dataset [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/CandP.py).

testCandP.py: Test the convolution code above [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/testCandP.py).

cnn.py: Use the convolved dataset on the neural network to classify the images [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/cnn.py).

cnnVisual.py: Calculate the percentages of our convolutional neural network on the testing dataset and plot the various plots [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/cnnVisual.py).

