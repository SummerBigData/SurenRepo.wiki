# Programming Assignment: Multi-class Classification and Neural Networks

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/Coursera.EX3).

## Overview

The goal of this exercise is to identify handwritten numbers using regularized logistic regression. We are to also implement prepared theta matrices (similar to fit parameters) into a neural network and check its success rate. We are given 5,000 handwritten numbers, 500 zeros, 500 ones, etc. Each number holds information equivalent to a 20 x 20 greyscale picture.

We use a logistic hypothesis, which contains our old linear hypothesis:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex4/img5.png)

The cost function is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex5/img33.png)

The gradient of the cost function is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex5/img37.png)

Instead of calculating the hessian and using gradient descent to approach the minimum, we use a minimizing function from scipy:

`result = minimize(fun=RegJCost,x0= thetaGuess, method='CG', jac=RegGradJ,args=(xArr,yArr,lamb) )`

`minTheta = result.x`

Here, RegJCost is the cost function, thetaGuess is a vector of zeros,and the jacobian is the gradient of the cost function.

### Four python codes were written
Converting .mat files to .csv (discontinued after the numGrapher code) [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/dataConverter.py)

Plotting images from the data file (ten at a time, stitched together) [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/numGrapher.py)

Applying regularized linear regression and calculating results [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/LogReg.py)

Applying the provided theta values into a neural network and calculating results [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/neuralNet.py)

## Results

### Viewing the handwriting data as pictures

By using plt.imshow, we created these stitched images of numbers. Each row is the first, second, and third instance, respectively, of the numbers in the data.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/Results/numFromDataAll.png)

### Regularized Linear Regression

By applying regularized linear regression with differing lambda values, we constructed a bar graph showing the percent accuracy over the training set per number, for each lambda value. Note that all 5,000 numbers were used to calculate the best theta matrix and the same 5,000 numbers were used for testing.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/Results/coursera%20ex.3.png)

Since the same numbers were used for testing, lower lambda values performed better, as expected. It is advantageous for the code to memorize the training samples, so it did if it was not penalized with a high lambda value.

### Applying the Neural Network

For this goal, we were given the two theta matrices for a neural network with three layers. The first layer has 400 + 1 elements, the second has 25 + 1 elements, and the third has 10 elements. We simply had to run the x array with the first theta matrix in the hypothesis function, and feed the output with the second theta matrix into another hypothesis function. The result was a 10 x 5000 matrix that was indexed into a 5000 array. These results were tabulated into the result shown here.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/Results/coursera%20ex.3b.png)

I also took a picture of the hidden layer for the same numbers 0-9 in the first picture above (the first instance of each number in the dataset). Since the hidden layer for any single handwriting is a vector with length 25, I could roll it up into a 5 x 5 picture, and stitch them together with the same process as above.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX3/Results/hiddenLayer.png)

To see this better, I added spaces and included the first 10 instances of each number in the data. We can really see the similarities between the different instances of the same number.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/RevPropAll.png)