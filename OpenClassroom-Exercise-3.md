# Exercise 3: Multivariate Linear Regression

The accompanying github folder for this exercise can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/OpenClassroom.ML.EX3)
.

## Overview

The goal of this exercise is to predict the prices of houses in Portland Oregon, given the living area and the number of bedrooms. We are provided data points and we use gradient descent to fit a line to the data. We use gradient descent and update the fit after each iteration. We plotted the cost function vs. number of iterations for different values of alpha and plotted the best fit line in 3D. We also used the normal method to solve the problem exactly using matrix algebra.

We use a linear hypothesis with one two parameters (y = theta_0 + theta_1 * x1 + theta_2 * x2):

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex3/img7.png)

The fitness score is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex3/img12.png)

The updating function for the theta array is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex3/img8.png)

Three python codes were written, the gradient descent solution [here](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/gradSol.py)
, the normal method solution [here](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/normSol.py)
, and the 3D plotting code [here](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/3DdataPlotter.py)
.

## Results

### Gradient descent for different alpha values

The alpha values are listed in the legend. Note that the data was already normalized, so the results here may not be the same found by others. Since alpha of 0.7 ran off the plot, I re-plotted the results with log on the y-axis.

![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/ex3_Results/plot%20gradient%20ex.png)

![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/ex3_Results/log%20plot%20gradient%20ex.png)

### 3D plot of results

The 3D plots were constructed with the best theta value, found using the normal method. Note that the data is normalized.

![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/ex3_Results/3Dplot%20bestfit%201.png)

![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX3/ex3_Results/3Dplot%20betstfit%202.png)
