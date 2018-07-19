
## See the updated wiki and folder in the Iceberg repository, [here](https://github.com/SummerBigData/Iceberg/wiki/5.-Variational-Autoencoder)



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
I quickly realized that I needed to look at other's code to learn how to get a working solution. I saw [this](https://www.kaggle.com/devm2024/keras-model-for-beginners-0-210-on-lb-eda-r-d) post, which stepped me through how to get a functioning implementation of keras. The first step was to add a third band to convert the images into RGB format. I used the average of the first two bands for this. Next, the following model architecture was implemented:

```ruby	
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
As we can see, there are 4 convolution and pooling layers with dropouts of 20%, two dense layers with dropouts of 20%, and a sigmoid layer for the final binary classification. I also implemented callbacks with early stopping and best weight recording based on the validation data's accuracy using the following:
```ruby
def get_callbacks(filepath, patience=8):	
	es = EarlyStopping('val_acc', patience=patience, mode="max")
	msave = ModelCheckpoint(filepath, monitor='val_acc',save_best_only=True,save_weights_only=True)
	return [es, msave]
```
With all this, I was able to get 88.25%, which is pretty close to what the guy got (89.03%).I should probably mention that I divided my testing and training data as 1000 for training, 604 for testing, whereas he and most others did 75% / 25%. This would probably give me a percent or two once I switch to his method. The reason I haven't switched yet is that a larger testing set gives me more accurate probabilities, which will help me identify the best model and data augmentation methods more easily before maximizing it.

### Denoising
The next thing I tried was to denoise and center the images. I quickly gave up on centering the images as an all-around bad idea, but I did complete a nice application of denoising for data augmentation. The first method I tried was to simply use OpenCV's RGB denoising function. I soon realized that this actually mixed channels together to remove color distortion, but I certainly did not want to mix my horizontal and vertical polarization data. So, I used black and white denoising on both channels independently, leaving the third channel alone. This gives me one knob to play with, the denoising strength for both channels.

Here is a plot of what it can do. The first column are the first 10 images in the dataset with no changes done to them. As we look to further columns on the right, I add more denoising in steps of 10, so the last column has denoising set to 90. 

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/dnfor1oimgs10steps10stepize.png)

As we can see, denoising does help a lot to isolate the object of interest and remove background. However, it naturally loses information about the border of the object. Because of this, using denoising as a preprocessing method actually performed worse than with no denoising. Instead, I found that using denoising as a method for data augmentation was the way to go. By combining the original 1000 training images with the same 1000 images after different levels of denoising, I created 2000 training images with both the data of the borders of the object and data with the noise removed. 

### Translations
I wanted to try translations as another way of augmenting the data. Given a trimsize, I took away that many rows and columns of pixels on one corner of the image so as to move the center of the image to that corner (and also shrink the image size in the process). Four corners to trim from were chosen randomly for each image, quadrupling the dataset size to 4000. For the validation set, I center cropped the image to have the same dimensions as the training dataset.

### Denoising and Translational augmentation results
By applying denoising and translations with various strengths, I have created this plot:
![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/tableauDnTrNew.png)
On the x-axis, the trimsize used for translational augmentation is shown. On the y-axis, the denoising strength used is shown. As we can see, denoising actually helps the CNN, but translational augmentation (or at least, my approach) certainly didn't help. Somewhere around a denoising of 15 seems to work best, although the error here seems to be around a percent.

### Data augmentation with pseudo-labeling
We are provided over 8000 images without labels for calculating a kaggle score. This is easily over four times as much information as the training set. So, after reading [this](https://towardsdatascience.com/simple-explanation-of-semi-supervised-learning-and-pseudo-labeling-c2218e8c769b), I learned how pseudo-labeling can help boost performance when there is a lot of unlabeled data. The idea is that you take your best model and weights from CNN and feed it the unlabeled images to get labels. We call these pseudo-labels, since they aren't 100% accurate. Now, we take this pseudo-labelled data and augment the data set with it. This method is supposed to help introduce more features about your classes to the CNN that it wouldn't have seen otherwise. The protocol calls for 1 part pseudo-labelled data to 3-4 parts labelled data. I tested this with different amounts of pseudo-labelled data:

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/tableauDatAugmentBoth.png)

![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/tableuaDatAugmentTest.png)

As we can see, there seems to be an initial dip in the scores, following a rise and another fall. Given that the accuracy is likely around a percent, I think repeated trials would help solidify what is going on here. I do believe this method is at least slightly successful. The other interesting thing here is that the training set's accuracy steadily dipped as more data was given. I think this is because using pseudo-labelled data contaminates the dataset in some irrecoverable way.

The future goal here is to solidify the testing set line with more trials, pick the one that did best, and repeat the process by augmenting again with the remining dataset. By repeating this process, we are building on our pseudo-label accuracy, which improves our training data accuracy.

### Variational Autoencoder

The idea of a Variational autoencoder is to simplify an image down to just a z_mean vector and a z_log_variance vector. This is then sampled into a gaussian distribution (a set of 2-d coordinates called z) and those are passed to the decoder, which expands the set of coordinates back to the original image shape. The code I used to write my code is [here](https://github.com/keras-team/keras/blob/master/examples/variational_autoencoder.py).

By applying the simple NN model in the link, with one hidden layer in both the encoder and decoder, I got this plot of the z_mean vectors. The yellow dots are icebergs and the purple dots are ships.
![](https://github.com/SummerBigData/SurenRepo/blob/master/iceberg/results/VAElatDim.png)
Overall, this plot tells us that the simple neural network method used isn't enough for the autoencoder to distinguish the ships from icebergs or make any groups at all.

In the future, the goal is to add convolution and deconvolution layers to the encoder and decoder to help the VAE better understand the data. Hopefully, this will allow the VAE to differentiate between ships and icebergs, which would let us generate ships and icebergs for the CNN to learn.

