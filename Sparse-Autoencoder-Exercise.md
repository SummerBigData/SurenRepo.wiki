# Programming Assignment: Sparse Autoencoder

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/SparseAutoEnc).

## Overview

The goal of this exercise is to encode the information in an 8x8 greyscale image into a 5x5 compressed version and then retrieve the 8x8 image. We are given 10, 512 x 512 images which we randomly sample to obtain 10,000 8x8 images. Here's a picture of all 10 images, 5 on top and 5 on the bottom:

![](https://github.com/SummerBigData/SurenRepo/blob/master/SparseAutoEnc/512All.png)

We use a three layer autoencoder neural network. The pictures are each stored as a 64 length array. Together, all training pictures make up the input layer. By forward propagating through W1 (dimensions 25 x 64) and b1 (dimensions 25 x 1), we get a hidden layer where each picture is stored as a 25 length array. We forward propagate through W2 (dimensions 64 x 25) and b2 (dimensions 64 x 1) to get to the output layer, with the same dimensions as the input layer. The goal is to get the initial and final layers to look similar.

Here's a graphic of another three layer autoencoder:

![](http://deeplearning.stanford.edu/wiki/images/thumb/f/f9/Autoencoder636.png/400px-Autoencoder636.png)

We use a logistic hypothesis for each layer, containing a linear hypothesis.

The regularized cost function is now summing over two variables, the number of training samples, and the number of features. We also add a term to control sparsity.

![](http://deeplearning.stanford.edu/wiki/images/math/4/5/3/4539f5f00edca977011089b902670513.png)

![](http://deeplearning.stanford.edu/wiki/images/math/7/a/4/7a4ac86b3559db835f4357987252b088.png)

The gradient of the cost function is calculated by backpropagating the errors from the output layer and summing each training example's contribution together into two capital delta matrices. For the output layer, these errors are:

![](http://deeplearning.stanford.edu/wiki/images/math/5/7/a/57a203683fc9c009c41ff97c1e1f6f54.png)

And for the middle layer:

![](http://deeplearning.stanford.edu/wiki/images/math/b/e/f/bef8a29947bfb0d746c54a7d922874e8.png)

Note the sparsity term. These are then regularized and outputted.

![](http://deeplearning.stanford.edu/wiki/images/math/5/3/9/5391ac390a4e279ac8a543d4d5498ecc.png)

Note that we also add lambda*W^(l) to the del_W^(l) terms and divide both by the number of datapoints m we have. We use the following minimize function from scipy:

`res = minimize(fun=RegJCost, x0= WAll, method='CG',tol=10e-3, jac=BackProp, args=(dat))
bestThetas = res.x`

Here, RegJCost is the cost function, WAll is a vector of randomized W1, W2, b1, and b2 values, and BackProp is the gradient of the cost function. Note that the inputs and outputs of RegJCost and BackProp are very long vectors, not matrices. 

### Three python codes were written

Generating 10k random images from the IMAGES.mat file (used by sparAE.py, below) [here](https://github.com/SummerBigData/SurenRepo/blob/master/SparseAutoEnc/randpicGen.py).

Training the Sparse AutoEncoder network on the dataset (outputs the best WAll value) [here](https://github.com/SummerBigData/SurenRepo/blob/master/SparseAutoEnc/sparAE.py).

Testing the WAll values as well as creating and saving pictures of the layers and of the activations of the middle layer () [here](https://github.com/SummerBigData/SurenRepo/blob/master/SparseAutoEnc/sparAETester.py).

## Results

The network is trained and tested on the same 10k dataset for all of these runs. The dataset was randomly generated in the beginning from the 10 pictures. We test the WAll values for different values of lambda. Note, I added m on the denominator of the cost and backprop functions, so my lambdas are not the same as others. 

We calculate the hidden layer and output layer for each image using these WAll values and the dataset. We also use the WAll values to calculate the activations for each node in the hidden layer using the below equation (shamelessly stolen from Matt's github):

![](https://github.com/SummerBigData/MattRepo/blob/master/StanfordSparseAutoencoder/images/maxactivationeqsmallerer.png)

Finally, we want to quantify how well the output layer matches the input layer, so we calculate an average error for each pixel. For each normalized [0,1] element in the 64 input (a1) and output (a3) arrays, this is calculated:

![](https://github.com/SummerBigData/SurenRepo/blob/master/SparseAutoEnc/ErrEquationBetter.png)

I plotted/displayed all of this information in the plot below:

![](https://github.com/SummerBigData/SurenRepo/blob/master/SparseAutoEnc/results/a123HLAll.png)