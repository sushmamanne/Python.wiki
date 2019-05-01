# Python/Deep_Learnnig Lab3

 ### Team ID: 12

 ### Member 1: Sushma Manne          Class Id: 22

 ### Member 2: Sushmasri Surapaneni  Class Id: 35

 ### Member 3: Bhavana Deepthi Kota  Class Id: 19


### Objective:

The main objective of this assignment is to make one familiar with Keras library by using the neural networks like CNN, LSTM and also with the machine learning algorithms like linear regression and logistic regression.

### Task 1:

For this problem we choosed cars dataset for which we are trying to predict the value of a potential car sale for a customer based on the attributes Age, Gender, Average miles driven per day, Personal debt, Monthly income. 
Firstly, we import our libraries. 

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/1.JPG?raw=true)

The variables need to be normalized in order for the neural network to interpret them properly. Therefore, our variables are transformed using the MaxMinScaler().

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/2.JPG?raw=true)

The data is then split into training and test data. And then we train the neural network. Here we are using five input variables age, gender, miles, debt and income along with two hidden layers of 12 and 8 neurons respectively, and finally using the linear activation function to process the output.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/3.JPG?raw=true)

The mean_squared_error(mse) and mean_absolute_error (mae) are our loss functions to estimate how accurate the neural network is in predicting the test data. Validation_split set to 0.2, 80% of the training data is used to test the model, while the remaining 20% is used for testing purposes. Also here we have used Adam optimizer with learning rate of 0.0001 and then compiled the model.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/4.1.JPG?raw=true)

1.a. In the question asked to show the graph on tensorboard. For that and also for fitting the model code is as follows.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/4.2.JPG?raw=true)

### Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.a/4.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.a/5.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/4f.JPG?raw=true)

We also plotted graph for loss

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/5.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/5f.JPG?raw=true)

We also used our model to predict the unseen data. We have given an input array to predict the car sale price. 

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/6f.JPG?raw=true)

1.b. 
A. Learning Rate:
We have changed the learning rate for the optimizers and checked the loss and found that the minimum learning rate gives more accuracy for the model. We have tried with the learning rate values of 0.0001 and 0.01 and got less loss at value of 0.0001.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/a.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.a/1.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.a/3.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.a/4.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.a/5.JPG?raw=true)

B.Batch Size:
We have changed the batch size initially from 50 to 128 and observed that large batch size yields good performance of the model. Because with small batch size, the gradients are only a very rough approximation of the true gradients. So it will take more time to find the solution.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/b.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.b/2.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.b/1.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.b/4.JPG?raw=true)

C.Optimizer:
We have used different optimizers like Adam, SGD, Adagrad and RMSprop in our code and found that the optimizer Adam gave more accurate model when compared to others. Because Adam combines the two SGD extensions Adagrad and RMSprop and thereby yields better accuracy.

Code for optimizer Adagrad:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/c.1.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.c/1.b.c.1/3.JPG?raw=true)

Code for optimizer SGD: 

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/c.2.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.c/1.b.c.2/3.JPG?raw=true)

Code for optimizer RMSprop:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/c.3.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.c/1.b.c.3/3.JPG?raw=true)

D.Activation Function:
We have used two types of activation functions which are ‘relu’ and ‘tanh’ and observed the performance of the model. We found that relu yields better performance of the model when compared to tanh by observing the loss.

Code for activation tanh :

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/code/d.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.d/1.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/1qs/output/1.b.d/3.JPG?raw=true)

### Task 2:

We have implemented Logistic Regression on the given dataset i.e. Heart disease prediction.

A.Code: 

Normalizing the data : 

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/code/1.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/1.JPG?raw=true)

B.Code to show the loss on TensorBoard

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/code/2.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/2.1.JPG?
raw=true)






