# Exercise 2: Linear Regression

The accompanying github folder for this exercise can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/OpenClassroom.ML.EX2)
.
## Overview

The goal of this exercise is to predict the height of a person given their age. We are provided data points and we use linear regression to fit a line to the data. We use gradient descent and update the fit after each iteration. We plotted the results for 0, 1, 10, 50, 200, and 500 iterations. We also plotted the cost function J(theta) versus theta_0 and theta_1 and attempt to plot gradient descent's progress down to the minimum of the surface.

We use a linear hypothesis with one parameter (y = theta_0 + theta_1 * x):

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex2/img6.png)

The fitness score is: 

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex2/img19.png) 

The updating function for the theta array is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex2/img7.png)

Two python codes were written, one for the solution using just loops [here](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/sol1.py) 
and one for using arrays to calculate the hypothesis [here](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/sol2.py)

## Results

### After 0 iterations
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/Gradient%20Fit%200%20gen.png)

Note: The gradient descent line is over the x-axis

### After 1 iteration
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/Gradient%20Fit%201%20gen.png)

### After 10 iterations
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/Gradient%20Fit%2010%20gen.png)

### After 50 iterations
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/Gradient%20Fit%2050%20gen.png)

### After 200 iterations
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/Gradient%20Fit%20200%20gen.png)

### After 500 iterations
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/Gradient%20Fit%20500%20gen.png)

### Cost functions
Here are two plots of the cost function. The blue line here is the path taken down by the gradient descent function. Note that on the second picture, we can see that the path isn't attached to the surface. I was unable to fix this.
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/GradCurveWSoln.png)
![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX2/ex2_Results/GradCurveWSolnSide.png)