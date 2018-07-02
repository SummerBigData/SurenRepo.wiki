# Programming Assignment: Convolutional Neural Network

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/digitCNN).

## Overview

The goal of this exercise is to identify the MNIST numbers using a convolutional neural network. Each image is, once again, 28 x 28 greyscale with 784 float values of data. The convolutional process uses an autoencoder trained on 15 x 15 patches and maps the data to 14 x 14 images with 100 features. Pooling reduces this to 7 x 7 with 100 features. From here, a 3-layer neural network with softmax classifier categorizes the data into one of the 9 numbers.

The challenge was in choosing reasonable values for all of the parameters available as well as adjusting the convolution code for greyscale images. The instructions for this assignment are found [here](http://ufldl.stanford.edu/tutorial/supervised/ExerciseConvolutionalNeuralNetwork/).

## Six python code were written

* dataPrepdigit.py: Grab the training and testing MNIST dataset for the CNN and generate patches for the AE [here](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/dataPrepdigit.py)

* AEdigit.py: Use patches to train 100 features. Save the W matrix [here](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/AEdigit.py).

* AEdigitTester.py: View and check the accuracy of the autoencoder, as well as visualize the hidden layer [here](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/AEdigitTester.py).

* digitCNN/CandPdigit.py: Convolve and pool the dataset and save it as a massive file [here](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/CandPdigit.py).

* cnndigit.py: Use the convolved and pooled data to train a softmax classifier [here](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/cnndigit.py).

* cnnVisualdigit.py: Check the performance of the CNN. Outputs percentages as well as a confusion matrix [here](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/cnnVisualdigit.py)