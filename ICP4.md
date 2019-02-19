ICP 4 

**Name : Sushma Manne**

**Class ID: 22**

**Team ID: 7**

**Youtube video link: https://youtu.be/-11ImMw0TZg**

1 . Implementing Naïve Bayes method using scikit-learn library.
Use iris dataset available in https://umkc.box.com/s/pm3cebmhxpnczi6h87k2lwwiwdvtxyk8
Use cross validation to create training and testing part.
Evaluate the model on testing part.

Here we have implemented Naive Bayes Classification method using scikit-learn library. We have used the iris data set and used cross validation to create training and testing parts.  
Source Code:

Here we have imported the data set which is iris data set and also all the libraries that are used in the program. Later we took the first five values of the data set and then splitted the data set into independent and dependent variables.

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/1.2.PNG?raw=true)

Here we have splitted the data set into training set and testing set and later fitted the naive bayes classification. Also found and printed the accuracy of the training and testing sets.

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/1.3.PNG?raw=true)

Here we have plotted the Test prediction and test values on graph.

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/1.4.PNG?raw=true)

Output:

So here in output we got the accuracy of both the training and testing parts.

The accuracy of training set is 0.95 and of testing set is 1.0

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/1op.PNG?raw=true)


![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/1graph.PNG?raw=true)


2. Implement linear SVM method using scikit library. Use the same dataset above. Which algorithm you got better accuracy? Can you justify why?
3. use the SVM with RBF kernel on the same dataset. How the result changed?

Here in this program we have used Support Vector Machine Classification using linear and RBF Kernel. 

Source Code: 

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/2.1.PNG?raw=true)

Here we have fitted the SVM classification to the training and testing sets with linear kernel. Also found the accuracy of both the sets.

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/2.2.PNG?raw=true)

Here we have fitted the SVM classification to the training and testing sets with RBF Kernel on the same data set. Also found the accuracy of both the sets. 

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/2.3.PNG?raw=true)

Output: 

![](https://github.com/sushmamanne/Python/blob/master/Python/ICP4/documentation/2,3op.PNG?raw=true)


So when compared the accuracy of the training and testing parts of the sets using both Naive Bayes and SVM method, we got more accuracy for Naive Bayes theorem than Linear SVM. This is because the assumption of independence in Naive Bayes Classification is satisfied by the variable of the iris data set taken here. Thereby, as the degree of class overlapping is small Naive Bayes got higher accuracy in this case.

Also when we implement the RBF SVM method we got same accuracy for the training parts where as the accuracy for testing parts differ. We got more accuracy for linear SVM method than RBF SVM classification.