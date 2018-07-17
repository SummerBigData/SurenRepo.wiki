# Programming Assignment: Statoil/C-CORE Iceberg Classifier Challenge

The accompanying github folder can be found [here](https://github.com/SummerBigData/SurenRepo/tree/master/iceberg).

## Overview
Icebergs present a navigational threat to many areas around the world, including the east coast of Canada. The Sentinel-1 satellite constellation uses C-Band horizontally polarized radar to penetrate the atmosphere and records reflections in horizontal and vertical polarization. These values are given in dB. The goal is to identify whether a candidate object is an iceberg or a ship. In terms of computer vision, this gives us a two-channel, 75 x 75 image with values ranging substantially. We are also provided the angle in degrees  between the satellite, ship or iceberg, and the earth's surface. 

Here is an image of the first 25 objects, where the polarization have been mapped to color:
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
# Normal neural network
The first solution I attempted was a simple, 3-layer neural network. I had just finished learning how to use keras with the MNIST dataset, so I adjusted the code for the iceberg dataset and ran it. On every run, with varying hidden layer numbers and sizes, I consistently had a network that just guessed one of the two outputs every time.

# Convolutional Neural Network
I quickly realized that I needed to look at other's code to learn how to get a working solution. I saw [this](https://www.kaggle.com/devm2024/keras-model-for-beginners-0-210-on-lb-eda-r-d) post, which stepped me through how to get a functioning implementation of keras with the following architecture:

```	
#Building the model
gmodel=Sequential()
#Conv Layer 1
gmodel.add(Conv2D(64, kernel_size=(3, 3),activation='relu', input_shape=(g.imgsize, g.imgsize, 3)))
gmodel.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2)))
gmodel.add(Dropout(0.2))
	
#Conv Layer 2
gmodel.add(Conv2D(128, kernel_size=(3, 3), activation='relu' ))
gmodel.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
gmodel.add(Dropout(0.2))

#Conv Layer 3
gmodel.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
gmodel.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
gmodel.add(Dropout(0.2))
	
#Conv Layer 4
gmodel.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
gmodel.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
gmodel.add(Dropout(0.2))

#Flatten the data for upcoming dense layers
gmodel.add(Flatten())
	
#Dense Layers
gmodel.add(Dense(512))
gmodel.add(Activation('relu'))
gmodel.add(Dropout(0.2))

#Dense Layer 2
gmodel.add(Dense(256))
gmodel.add(Activation('relu'))
gmodel.add(Dropout(0.2))
	
#Sigmoid Layer
gmodel.add(Dense(1))
gmodel.add(Activation('sigmoid'))

mypotim=Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-08, decay=0.0)
gmodel.compile(loss='binary_crossentropy',
	optimizer=mypotim,
	metrics=['accuracy'])
```


![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/dnfor1oimgs10steps10stepize.png)

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/tableaudntr.png)