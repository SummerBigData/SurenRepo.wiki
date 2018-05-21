# Exercise 3: Multivariate Linear Regression

The accompanying github folder for this exercise can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/OpenClassroom.ML.EX3)
.

## Overview

The goal of this exercise is to predict the prices of houses in Portland Oregon, given the living area and the number of bedrooms. We are provided data points and we use gradient descent to fit a line to the data. We use gradient descent and update the fit after each iteration. We plotted the cost function vs. number of iterations for different values of alpha and plotted the best fit line in 3D.

We use a linear hypothesis with one two parameters:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex3/img7.png)

The fitness score is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex3/img12.png)

The updating function for the theta array is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex3/img8.png)



