# Programming Assignment: Neural Network Learning

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/Coursera.EX4).

## Overview

The goal of this exercise is to identify handwritten numbers using trained neural networks. We are given 5,000 handwritten numbers, 500 zeros, 500 ones, etc. Each number holds information equivalent to a 20 x 20 greyscale picture.

We use a three layer neural network. The pictures are each stored as a 400 length array. Together, all training pictures make up the input layer. By adding a bias vector and forward propagating through theta1 (dimensions 25 x 401), we get a hidden layer where each picture is stored as a 25 length array. We add another bias vector and forward propagate through theta2 (dimensions 10 x 26) to reach the final layer, the output layer. Here, the images are boiled down to a 10 length vector, where the index of the element with the highest number corresponds to the number the neural network predicts for the picture.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/NeuralNet%20graphic.png)

We use a logistic hypothesis for each layer, containing a linear hypothesis.

The regularized cost function is now summing over two variables, the number of training samples, and the number of features. See the math equations for this [here](https://www.coursera.org/learn/machine-learning/supplement/afqGa/cost-function).

The gradient of the cost function is calculated by backpropagating the errors from the output layer and summing each training example's contribution together into two capital delta matrices. These are then regularized and outputted. See the math equations for this [here](https://www.coursera.org/learn/machine-learning/supplement/pjdBA/backpropagation-algorithm).

We use the following minimize function from scipy:

`res = minimize(fun=RegJCost, x0= thetaAll, method='CG',tol=10e-3, jac=BackProp, args=(xArr, yArr))
bestThetas = res.x`

Here, RegJCost is the cost function, thetaAll is a vector of randomized theta values, and BackProp is the gradient of the cost function. Note that the inputs and outputs of RegJCost and BackProp are very long vectors, not matrices. ThetaAll is made by linearizing theta1 and theta2 and combining them. This is done so that the minimize function can adjust all theta values in both matrices at once.

### Six python codes were written

Training the neural network on the dataset (outputs the best theta values) [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/neuTrainer.py).

Testing the neural network (outputs probabilities and hidden layer picture) [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/neuTester.py).

Calculating the "Best Inputs" for a given value by reverse and forward propagating [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/HLtesting.py).

Generating the Confusion Matrix and Bar plot with data from the code above [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/ConfusionMat.py).

Training the neural network on the MNIST dataset [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/neuTrainerMNIST.py).

Testing the neural network on the MNIST dataset [here](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/neuTesterMNIST.py).

## Results

### Percent Correct for different Tolerances

You might have noticed the new tol input used for the minimize function. This allows us to find minimums within a certain tolerance. In this case, running the code without any tolerances will take unnecessarily longer and isn't necessary for such a small dataset. By strategically choosing a tolerance value, we can expedite the code without affecting the performance of the neural network. To see the effects of different tolerances, the following bar plot was made.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/CourseraEX4tol.png)

A few interesting things happened here. As expected, higher tolerances ran much faster, with 10e-2 taking just 26 seconds on my laptop. The 10e-2 tolerance actually guessed the same guess for all numbers, and did this (or something very close) on every run! So it nailed one of the numbers, but did horrible on the rest. The 10e-3 tolerance did about as well as the log linear regression of exercise 3, with an average in the high 80's. The 10e-4 tolerance did quite well here, with an average in the 96%. We see no real difference between the 10e-4 and no tolerance test, which tells us that we have done a god enough job modelling the data with 10e-4. When trained and tested on the same 5000 individuals, the zero tolerance actually performed around 99.7%! 

### Hidden Layer 

To view the hidden layer, I forward propagated to just the second layer, rolled the vector into a 5x5 matrix, and displayed it. Since the data was randomly organized and it would take a lot of effort to make the same organized plot as before, these pictures are just 100 random handwritings out of the 500 total used for testing.

This first image is the trained on 4500 with a tolerance of 10e-2, tested on 500.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Hidden%20Layer/train4500test500tol-2HL.png)

We can see that all individuals are very blurry and random looking here. By bumping up the tolerance, we can see an improvement in the hidden layer. These are trained on 4500 with a tolerance of 10e-3, tested on 500.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Hidden%20Layer/train4500test500tol-3HL.png)

Still not quite there. However, the individuals do seem to follow patterns here. The third set are trained on 4500 with a tolerance of 10e-4, tested on 500.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Hidden%20Layer/train4500test500-4HL.png)

The last set are trained without a tolerance inputted.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Hidden%20Layer/train4500test500-0HL.png)

As we can see, there are very distinguishing features here, and the images can easily be classified into groups (this is the job of theta2).

### "Perfect" Inputs

Once we have the theta matrices, we can experiment with all kinds of things. One of these things is "What is the ideal input for a given output?". So, we take the final layer as the input and "reverse propagate" to the initial layer. 

To do this, we write a RevProp function that takes the a^(L+1) vector and the theta matrix to output the a^(L) vector. The math of reverse propagating has us first take an inverse sigmoid on a^(L+1), calculating the inverse theta matrix, and multiplying them together. Since the theta matrices are not square, we are using `np.linalg.pinv` which gives us an approximate inverse matrix. To prime these layers for the inverse sigmoid, we need to keep their values in the set (0, 1), so we make a Normalize function to apply before reverse propagating.

We also forward propagate after reverse propagating to calculate the probabilities that the code can guess the reverse propagated number correctly. We are basically undoing RevProp and hoping to recover the output layer

By doing this process, the code generates three pictures. The left 5x5 picture is the hidden layer calculated in the reverse prop stage, the middle 20 x 20 picture is the input layer (the "Ideal Input"), and the right 5x5 picture is the hidden layer calculated again in the forward prop stage.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Reverse%20Prop%20Ideal/RevPropAll.png)

As we can see, the numbers look weird! We did normalize each picture before displaying, so that the white background remained the lowest value in the picture matrix and remained white in the picture. Note that the hidden layer in reverse propagation and forward propagation do look very similar. While these numbers may look strange here, after forward propagating, we did get high probabilities that the number was in fact what was inputted.

Here is the confusion matrix for the probabilities after forward propagating:

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Reverse%20Prop%20Ideal/ConfusionMatrix.png)

The y axis is the actual number that was reverse and forward propagated, and the x axis is what number the code thought it was. The color refers to the percent the code gave to each guess. I also made a bar plot along the diagonal to show what probability each number was given to be the correct number, as opposed to all other numbers.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Reverse%20Prop%20Ideal/MaxRevBarPlot.png)

### "Real" Inputs

A suggestion made after presenting the above material was to change the inputs I used for my reverse propagation code. In the "Perfect" Inputs section, I used 0.999 for the number of interest and 0.001 for the remaining numbers. The suggestion was that what I did showed what the number of interest looked like, but also what the remaining numbers DON'T look like. A natural 2 should have a higher-than-average probability of 7-ness too, which I didn't account for. Here, I printed sections of the output layer from my neuTester.py code, using a set of theta matrices with high accuracy. I picked out one example for the numbers 4, 5, 7, and 9 and used these "real" inputs in my HLtesting.py code. The goal was to see if real inputs yielded numbers that look more normal.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Reverse%20Prop%20Real/RevPropRealAll.png)

We display the actual number on the left, the hidden layer during reverse propagation as the left image, the input layer after reverse propagating in the middle, and the middle layer during forward propagation. To show how well the code still sees the number as what it is, I put the output layer element corresponding to the number from the neuTester.py code on the second from left column, and the output layer element corresponding to the number after reverse and forward propagating on the far right column. We can see that while the 5 looks decent, the rest look pretty bad. The probabilities remain high, however, which gives validation to our method.

### Averaged "Real" Inputs

There was one more thing to try here. Instead of using the output layer from one instance of the number, why not average all instances of the number into one output layer and reverse propagate that?

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Reverse%20Prop%20Avg/RevPropReAvgAll.png)

While the zero looks quite good here, the rest of the numbers look no better. The probabilities are on the whole about the same as they came in, however some are wildly better or worse.

## MNIST Data

We now move on to the 60,000 handwritings in the MNIST dataset. These files are 28 x 28, so the input layer is now a length 784 array instead of a length 400 array. To attempt to adjust to this, we increase the hidden layer size to a 36 length array instead of 25. Here is a sample of the dataset:

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/MNISTnumbers.png)

### Data Size

The first and most obvious thing to do is to see how neural networks trained with different amounts of data perform. To preface this rather poor dataset, when I was setting the tolerance, I though that 10e-3 was 10^-3. So I let tol=10e-3 and got this data where tol was actually 10^-2! I fixed this for future datasets, but this is why the probabilities are especially bad.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/dataSizesT-2.png)

However scattered, we do see that more data helps, on average.

### Aligning Numbers (called normImg in the code)

At this point, I saw that Sam wrote code that takes a handwritten input and guesses which number it is. This was very exciting, but it's accuracy was pretty poor. We realized that it was due to writing the numbers off center. So I got to thinking that maybe if I center and align the images vertically, the neural network would do a much better job of guessing the digits. 

To write the centering code, I simply averaged the image horizontally and vertically to get two vectors. This records the density of pixels in the vertical and horizontal directions. By finding the average pixel position of each vector (an average of the indices [1,28], weighted by the pixel density), this gave me two numbers that told me where the horizontal and vertical center of the drawing really is. By rounding this into an integer number and iterating through the dataset, I quickly realized that only THREE of the 60,000 images were off center! Because of this, I deleted the centering part of my aligning code, as it clearly wouldn't help.

To write the aligning code, I found the average pixel position of each row of the image (again, an average of the indices, weighted by the pixel density). These formed a set of dots that run down the image and represent the center of each row. By fitting these dots to a straight line using numpy.polynomial's polyfit, I got the slope. With the slope and some trigonometry, I could easily calculate the rotation required to get the straight line to be vertical. I used scipy.ndimage's rotate function to rotate and trim the matrix to preserve the dimensions.

In these images, I am showing the original image rotated 90 degrees counterclockwise to replicate what the code is trying to fit. The green line shows the average pixel location of each vertical column in the rotated image. The -1 values on the left and right are done wherever the pixels there have no center, since those columns are all zeros (whitespace) in the image. The red line is a line of best fit, only fitting wherever the average pixel location is above 0. We see the straightening the image (still rotated 90 degrees) on the far right.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Aligning%20Numbers/AligNumbAll.png)

By using this method, we can now adjust the training and testing in four ways. First, do no alignment to the data before training or testing. This is exactly the way it is usually done. I called this "None". Second, we can train normally with unaligned images but test with images that have been aligned, which i call "Norm(test)". Third, we can use this alignment method on all of the training samples before they go into the neural network, but test the weights with unaligned test images. I call this "Norm(data)". Finally, we can test and train on aligned images, called "Norm(data, test)".

These four methods were tested on 30k data samples, with differing lambdas from 0.01 to 20. The tolerance was left at 1e-4 for all tests.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/Aligning%20Numbers/PerCorrVsLambforDiffNorms.png)

As we can see, the unaltered tests consistently performed the best, except for the lambda = 10 trial, where they did worse for some reason. The dataset where both the training and testing set were normalized did the worst except for Lambda = 10.