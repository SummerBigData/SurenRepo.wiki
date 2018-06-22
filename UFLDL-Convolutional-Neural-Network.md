### Programming Assignment: Convolution and Pooling

the accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/convoNN).

## Overview

The goal of this exercise is to identify planes, cats, dogs, and cars using a convolutional neural network. Each image is a 64 x 64 x 3 RGB image with 12288 float values of data. The convolutional process maps it to a 400 x 3 x 3 image with 3600 float values of data. From here. we pass it through a neural network with a softmax classifier to categorize it into the four choices.

The challenge here was in writing the convolution code as well as writing a neural network with a logistic hypothesis for a1 to a2 and a softmax hypothesis from a2 to a3. The instructions for this assignment are found [here](http://deeplearning.stanford.edu/wiki/index.php/Exercise:Convolution_and_Pooling).

## Five python codes were written

* dataPrep.py: Grab the training or testing data and whiten the data [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/dataPrep.py).

* CandP.py: Read either sets of data and generate a convolved and pooled dataset [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/CandP.py).

* testCandP.py: Test the convolution code above [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/testCandP.py).

* cnn.py: Use the convolved dataset on the neural network to classify the images [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/cnn.py).

* cnnVisual.py: Calculate the percentages of our convolutional neural network on the testing dataset and plot the various plots [here](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/cnnVisual.py).

## Results

The images are originally 64 x 64 x 3. They are convoluted along with the W matrix found from the autoencoder and the ZCA matrix. This outputs a 400 x 57 x 57 image, which is the convolution of the image for each feature (400 features) put together. To reduce this datasize, we now pool this down to a 400 x 3 x 3 image.

This is a sample of the images in the dataset:

![](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/results/SomeImgs.png)

As we can see, these are not in any way clear pictures of planes, cats, dogs, or cars. I ran the neural network with four hidden layer sizes, and for five lambda values.

![](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/results/ConvoNNresults.png)

Cars and planes were on the whole easier to identify. By averaging the probabilities, I found that the ideal parameters are 25 hidden layers with a lambda of 5*10^-5. I found it surprising that more hidden layers were not necessarily always better. 

I also wanted to show which images the network got wrong. The names under these images are what the network thought these objects were.

![](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/results/WrongImgs.png)

I also made a confusion matrix.

![](https://github.com/SummerBigData/SurenRepo/blob/master/convoNN/results/ConfusionMatrix.png)

As we can see, cats and dogs are mixed up the most often and cars and airplanes are also mixed up. 