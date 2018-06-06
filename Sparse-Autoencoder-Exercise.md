# Programming Assignment: Sparse Autoencoder

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/SparseAutoEnc).

## Overview

The goal of this exercise is to encode the information in an 8x8 greyscale image into a 5x5 compressed version and then retrieve the 8x8 image. We are given 10, 512 x 512 images which we randomly sample to obtain 10,000 8x8 images.

We use a three layer autoencoder neural network. The pictures are each stored as a 64 length array. Together, all training pictures make up the input layer. By forward propagating through W1 (dimensions 25 x 64) and b1 (dimensions 25 x 1), we get a hidden layer where each picture is stored as a 25 length array. We forward propagate through W2 (dimensions 64 x 25) and b2 (dimensions 64 x 1) to get to the output layer, with the same dimensions as the input layer. The goal is to get the initial and final layers to look similar.

Here's a graphic of another three layer autoencoder:

![](http://deeplearning.stanford.edu/wiki/images/thumb/f/f9/Autoencoder636.png/400px-Autoencoder636.png)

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

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/train4500test500tol-2HL.png)

We can see that all individuals are very blurry and random looking here. By bumping up the tolerance, we can see an improvement in the hidden layer. These are trained on 4500 with a tolerance of 10e-3, tested on 500.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/train4500test500tol-3HL.png)

Still not quite there. However, the individuals do seem to follow patterns here. The third set are trained on 4500 with a tolerance of 10e-4, tested on 500.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/train4500test500-4HL.png)

The last set are trained without a tolerance inputted.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/train4500test500-0HL.png)

As we can see, there are very distinguishing features here, and the images can easily be classified into groups (this is the job of theta2).

### "Perfect Inputs"

Once we have the theta matrices, we can experiment with all kinds of things. One of these things is "What is the ideal input for a given output?". So, we take the final layer as the input and "reverse propagate" to the initial layer. 

To do this, we write a RevProp function that takes the a^(L+1) vector and the theta matrix to output the a^(L) vector. The math of reverse propagating has us first take an inverse sigmoid on a^(L+1), calculating the inverse theta matrix, and multiplying them together. Since the theta matrices are not square, we are using `np.linalg.pinv` which gives us an approximate inverse matrix. To prime these layers for the inverse sigmoid, we need to keep their values in the set (0, 1), so we make a Normalize function to apply before reverse propagating.

We also forward propagate after reverse propagating to calculate the probabilities that the code can guess the reverse propagated number correctly. We are basically undoing RevProp and hoping to recover the output layer

By doing this process, the code generates three pictures. The left 5x5 picture is the hidden layer calculated in the reverse prop stage, the middle 20 x 20 picture is the input layer (the "Ideal Input"), and the right 5x5 picture is the hidden layer calculated again in the forward prop stage.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/RevPropAll.png)

As we can see, the numbers look weird! We did normalize each picture before displaying, so that the white background remained the lowest value in the picture matrix and remained white in the picture. Note that the hidden layer in reverse propagation and forward propagation do look very similar. While these numbers may look strange here, after forward propagating, we did get high probabilities that the number was in fact what was inputted.

Here is the confusion matrix for the probabilities after forward propagating:

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/ConfusionMatrix.png)

The y axis is the actual number that was reverse and forward propagated, and the x axis is what number the code thought it was. The color refers to the percent the code gave to each guess. I also made a bar plot along the diagonal to show what probability each number was given to be the correct number, as opposed to all other numbers.

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/MaxRevBarPlot.png)

### MNIST Data

We now move on to the 60,000 handwritings in the MNIST dataset. These files are 28 x 28, so the input layer is now a length 784 array instead of a length 400 array. To attempt to adjust to this, we increase the hidden layer size to a 36 length array instead of 25. Here is a sample of the dataset:

![](https://github.com/SummerBigData/SurenRepo/blob/master/Coursera.EX4/results/MNISTnumbers.png)

