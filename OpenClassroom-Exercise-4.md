# Exercise 4: Logistic Regression and Newton's Method

The accompanying github folder for this exercise can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/OpenClassroom.ML.EX4)
.

## Overview

The goal of this exercise is to predict whether a student is admitted to college given his exam 1 (x1) and exam 2 (x2) scores. We are provided data points and we use Newton's method with logistic regression to update the fit after each iteration. We plot the final 50% line as well as the cost function vs. number of iterations.

We use a logistic hypothesis, which contains our old linear hypothesis:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex4/img5.png)

The cost function is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex4/img8.png)

The updating function for the theta array is:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex4/img9.png)

Where the Gradient and Hessian are defined as:

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex4/img10.png)

![](http://openclassroom.stanford.edu/MainFolder/courses/MachineLearning/exercises/ex4/img11.png)

Only one code was written [here](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX4/newtonSol.py)
.

## Results

### The 50% boundary calculated using Newton's method

Each data point is shown, with red circles being admitted students and blue circles being not admitted. The green  line is the 50% decision boundary, calculated by setting the new hypothesis function equal to zero and plugging in the solved theta values for a function f(x1) = x2.

![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX4/NewtonLine.png)

### Newton's method performance versus number of iterations

We plot the cost function above versus the number of generations. It is important to note that the initial theta vector that was plugged into the loop was [0,0,0]. Variations of this that were farther from the ideal solution took more generations to converge. Still, this method converged much faster than previous methods. In this case, about 4 iterations.

![](https://github.com/SummerBigData/SurenRepo/blob/master/OpenClassroom.ML.EX4/NewtonPerf.png)