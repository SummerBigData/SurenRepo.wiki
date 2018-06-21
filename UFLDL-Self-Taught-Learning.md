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

### AutoEncoder Results

Once the AutoEncoder was working, I decided to explore the parameter space. I fixed beta at 3 and explored different lambdas. I also fixed lambda at 10 and explored different betas. After each run, I also calculated the average seperation with the same equation as before. I am testing the AutoEncoder with the same data used for training, the MNIST dataset with only numbers 5-9. This info is presented in the plots below:

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/m29404All.png)

As we can see, if the goal was to reproduce the dataset, there is definitely a best value of lambda, at 0.1. However, since the goal was to get the best hidden layer images, I chose Lambda = 10 to explore the beta values with. I decided that Lambda = 10 and Beta = 0.5 was the best for the softmax neural network.

### Softmax Neural Network Results

Now that the best autoencoder W1 and b1 values were chosen, I could begin to train the neural network on the 0-4 digits. There was one free parameter lambda to choose to find the best scoring network. I call this parameter lambda2 and the lambda in the AutoEncoder lambda1.

In the picture below, I am plotting the digits independently, with lambda2 on the x-axis and total network performance on the y-axis.

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/tableau04L1.png)

For some reason, even though the test and training set were seperate, the best performing network had a lambda2 value as close to zero as possible. The best combination of lambda1, beta, and lambda2 (10, 0.5, 1e-11 respectively) achieved an average of 95.3%.

### Using the Entire Dataset

To see how well this method can work given the entire 60k testing dataset and all of the labels, I trained the AutoEncoder with all 60k images, trained the Softmax Neural Network on all 60k images, and tested on the 10k testing set. Both training stages combined took less than 2 hours, which surprised me, since my three-layer neural network took over 10 hours to train on the 60k dataset. And this method outperformed it!

Here is a plot of the numbers on the x-axis, with the colors showing lambda1 and the sizes showing the logarithm of lambda 2. Beta was fixed at 0.5 for these trials.

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/Tableau09L1L2plot.png)

We can clearly see that higher lambda1 and lower lambda2 seems to always perform better.

### Fun with the Hidden Layer

Last week, when discussing the activations of the hidden layer, we considered arranging them in order of most contribution to least for any given number. We also talked about doing a weighted average of these values to see if we can recreate the original image. I did it!!

The process is as follows. First, generate and record the pictures of the activations of the hidden layer, a2. These are recorded in order, from the first node to the last. Next, pick a number and propagate it to a2. This will give us, in this case, 200 numbers that describe how much each node is activated by the input layer. By using a2, we can order the activation pictures from greatest to least and display the top 10. We also do a weighted average of the picture of the activations, with the weight being the values of a2 (the 200 numbers). This gives us something similar to the original image. It is what the network could pick out and record from the original image.

In this image, the first column are the original numbers. The next 10 columns are the 10 most activated nodes in a2, from greatest to least. The second to last column is the weighted average of the activations, and the last column is the same thing normalized.

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/Activ10000Tol-4Lamb50.0beta0.5.png)

### Ideal Number??

With the idea of using the activations, I decided to try and find the ideal numbers again. If I calculate the activations of not the hidden layer, but the output layer, I will have 10 sets 200 numbers. For the first set of 200 numbers, they describe the weights for each of the hidden layer elements that give the best zero. I used these values as the weights to do a weighted average of the activations of the hidden layer.

The below picture shows the result of this process for each of the numbers 0-9.

![](https://github.com/SummerBigData/SurenRepo/blob/master/SelfTaughtLearning/results/IdealNumb.png)

As we can see, this didn't work as well as hoped. The numbers 3 and 0 are visible, but the rest are not.