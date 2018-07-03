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

## Results

To train the autoencoder, we use 10,000 patches with dimension 15x15. I used the same parameters as in the 
UFLDL Self Taught Learning assignment; lambda = 10, beta = 0.5.

Here are 10 random patches before and after they are put through the autoencoder.

![](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/results/a123m10000Tol-4Lamb10.0beta0.5.png)

As we can see, the autoencoder does a good job of replicating the features of each number, but introduces a bit of blur. Here's the activations of the 100 nodes in the hidden layer.

![](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/results/aHLm10000Lamb10.0beta0.5.png)

I also ran the same code previously used to reconstruct the image using a weighted average of the hidden layer.

![](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/results/Activ10000Tol-4Lamb10.0beta0.5.png)

I convolved the images as described before, by scanning the image in overlapping (but 'valid') patches that are 15 x 15. Each patch is run through the autoencoder's first theta matrix and the results are stored. The output is a 14 x 14 x 100 matrix. We then pool this data down to 7 x 7 x 100 by averaging only the tiling sets of 2 x 2 patches into one pixel.

For the neural network's parameters, I quickly explored the parameter space over hidden layer sizes and lambda values. I found that a hidden layer size of 35 nodes and a lambda of 5*10-5 worked the best, with 96.06%. In this table, I show the averaged performance over all numbers for varying hidden layer sizes and lambdas and training sizes.

![](https://github.com/SummerBigData/SurenRepo/blob/master/digitCNN/results/tableauPercentRes.png)

Once I moved on to the full dataset, I tried small lambda variations around this value and found that lambda = 1e-4 worked best, with 97.31%.