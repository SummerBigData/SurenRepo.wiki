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

Instead of calculating the hessian and gradient of the cost function, we use a minimizing function from scipy:

`minTheta = minimize(fun=RegJCost,x0= thetaGuess, method='CG', jac=RegGradJ,args=(xArr,yArr,lamb) )`

Here, RegJCost is the cost function, thetaGuess is a vector of zeros,and the jacobian in the gradient of the cost function.