# Programming Assignment: Statoil/C-CORE Iceberg Classifier Challenge

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/iceberg).

## Overview

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/SomeDataNormEach.png)

## Seven python codes were written (so far)

* iceDataPrep.py: Called to grab data, arrange or reshape data, and perform augmentation [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/iceDataPrep.py)
* icecnn.py: The main code for training a convolutional neural network on the dataset [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/icecnn.py)
* icecnnTester.py: Use the weights and model from main code to double check the percentages, used for unsupervised learning [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/icecnnTester.py)
* iceguessAngle.py: Use the data to guess the angle instead of guessing the id [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/iceguessAngle.py)
* iceunsup.py: Use pseudo-labeled data augmentation to train a convolutional neural network [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/iceunsup.py)
* iceSubmit.py: Uses a successful model and weights to create a formatted submission csv file [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/iceSubmit.py)
* iceVAE.py: Applies a variational autoencoder on the images to look for groupings and may aid in data augmentation [here](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/iceVAE.py)

## Results

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/dnfor1oimgs10steps10stepize.png)

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/tableaudntr.png)