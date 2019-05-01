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

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/2.1.JPG?
raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/2.2.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/2.3.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/2.4.JPG?raw=true)

C.We have changed three parameters which are Learning rate, Batch size and and optimizers (Adam and SGD) and found that accuracy has increased by changing these parameters.

Code: 

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/code/3.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/code/4.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/3.3.JPG?
raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/3.4.JPG?
raw=true)

Output before changing parameters:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/3.5.JPG?raw=true)

Output after changing parameters:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/2qs/screenshots/output/3.6.JPG?raw=true)

### Task 3:

We have choosed Monkey-species dataset and implemented the image classification on that dataset.

Code and Output:  

Importing Libraries

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/1.JPG?raw=true)

Loaading the Data and unzipping the files:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/2.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/3.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/4.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/5.JPG?raw=true)

Preprocessing the Data:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/6.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/7.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/8.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/9.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/10.JPG?raw=true)

Building the model:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/11.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/12.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/13.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/14.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/15.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/16.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/17.JPG?raw=true)

Loss and Accuracy Curves:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/18.JPG?raw=true)

Final Accuracy of the model: 98.53%

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/3qs/screenshots/19.JPG?raw=true)

### Task 4:

For this question we have downloaded the given data set and implemented sentiment analysis on movie reviews. 

Code and Output:

Importing libraries:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/1.JPG?raw=true)

Loading train and test data sets and basic visualizations:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/2.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/3.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/4.JPG?raw=true)

Adding Sentiment column to test dataset and joining train and test for preprocessing:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/5.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/6.JPG?raw=true)

Cleaning Review:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/7.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/8.JPG?raw=true)

Separating Training and test dataset:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/9.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/10.JPG?raw=true)

Splitting Train dataset into train and 20% validation set and finding number of unique words in train set.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/11.JPG?raw=true)

So next we are finding max length of a review in train set and then tokenized text and applied sequence padding.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/12.JPG?raw=true)

Now Building CNN Model:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/13.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/14.JPG?raw=true)

Now fitting the model and saving the output into a csv file named Sub1 in which we have the sentiment along with the phrase id.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/15.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/16.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/4qs/screenshots/17.JPG?raw=true)

### Task 5:

5.This question is to implement sentiment analysis on movie reviews dataset same as the 4th question using LSTM Neural network. Here until preprocessing the data everything is same as the 4th question. Instead of CNN model we are using LSTM model and predicting.

The code and output for LSTM Model is as follows:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/5qs/screenshots/1.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/5qs/screenshots/2.JPG?raw=true)

Fitting the model:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/5qs/screenshots/3.JPG?raw=true)

Now predicting the sentiment and saving it to sub2.csv file.

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/5qs/screenshots/4.JPG?raw=true)

### Task 6:

When compared the results of CNN and LSTM models we observed that for the text classification of this dataset CNN model has more accuracy than LSTM model. That is CNN model has around 71% accuracy whereas LSTM has around 54% accuracy. Therefore we prefer to use CNN model for the text classification of this dataset.

Also we have changed the parameters like optimizer from Adam to SGD and learning rate from 0.0001 to 0.01 and activation function from ‘relu’ to ‘tanh’. After making all these changes we have observed that a model with activation function ‘relu’ and optimizer Adam and with minimum learning rate yields better performance with more accuracy.

Code with ‘tanh’ function and optimizer SGD for LSTM model:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/6qs/1.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/6qs/2.JPG?raw=true)

So when we have used Adam optimizer in 5th question we got more accuracy around 54.49% whereas in the above code while using SGD optimizer we got accuracy 50%. So using Adam optimizer with minimum learning rate yields good model.

Code with tanh optimizer for CNN model:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/6qs/3.JPG?raw=true)

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/6qs/3.2.JPG?raw=true)

Output:

![](https://github.com/sushmamanne/Python/blob/master/DeepLearning/Lab3/documentation/6qs/4.JPG?raw=true)

So when we have used Adam optimizer in 4th question we got more accuracy around 71% whereas in the above code while using SGD optimizer we got accuracy 51%. So using Adam optimizer with minimum learning rate yields good model.











