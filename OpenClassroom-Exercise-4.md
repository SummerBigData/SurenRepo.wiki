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
