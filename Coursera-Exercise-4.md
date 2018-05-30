# Programming Assignment: Neural Network Learning

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/Coursera.EX4).

## Overview

The goal of this exercise is to identify handwritten numbers using trained neural networks. We are given 5,000 handwritten numbers, 500 zeros, 500 ones, etc. Each number holds information equivalent to a 20 x 20 greyscale picture.

We use a three layer neural network FIX

We use a logistic hypothesis for each layer, which contains our old linear hypothesis.

The regularized cost function is now summing over two variables, the number of training samples, and the number of features. See the math equations for this [here](https://www.coursera.org/learn/machine-learning/supplement/afqGa/cost-function).

The gradient of the cost function is calculated by backpropagating the errors from the output layer and summing each training example's contribution together into two capital delta matrices. These are then regularized and outputted. See the math equations for this [here](https://www.coursera.org/learn/machine-learning/supplement/pjdBA/backpropagation-algorithm).

`res = minimize(fun=RegJCost, x0= thetaAll, method='CG',tol=10e-3, jac=BackProp, args=(xArr, yArr))
bestThetas = res.x
`



