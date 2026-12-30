# Pima_Indians_Diabetes
Kaggle problem: Predict the onset of diabetes based on diagnostic measures.

# Create and activate the virtual environment
First, create an environment with conda where we will pre-install python 3.9:

```
conda create --name PimaIndianDiabetes python=3.9
```

Then activate the environment and change directory:

```
conda activate PimaIndianDiabetes

cd anaconda3/envs/PimaIndianDiabetes
```

# Install the prerequisites

```
pip install -r requirements.txt
```

# Download the dataset

Download the dataset from Kaggle: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

# Run the code

Put `diabetes.csv` next to main.py and run it in the terminal:

```
python main.py
```

# Dataset info

The dataset has many different variables:
Pregnancies - Number of times pregnant

Glucose - Plasma glucose concentration at 2 hours in an oral glucose tolerance test

Blood Pressure - Diastolic blood pressure

SkinThickness - Triceps skin fold thickness

Insulin - 2-Hour serum insulin

BMI - Body Mass Index

DiabetesPedigreeFunction - Diabetes pedigree function

Age - Age

Outcome - Whether or not the person is diabetic

The variable 'Outcome' is the target and all the other variables are the predictors. 
Therefore, we use the predictors in four different ML models to find out the target value.

# ML models

First, we split the data into two sets, training (75%) and testing (25%). The seed is fixed, so every run gives the same split.

Then, we standardize the variables to have a mean of 0 and standard deviation of 1.
We do that by subtracting the mean value and dividing by the standard deviation of each variable. Both come from the training set only, so that nothing about the test set reaches the models.

Then we apply these four ML models:
Logistic Regression Classifier

Decision Tree Classifier

Random Forest Classifier

XGBoost Classifier

# Evaluation

Finally, we print and plot the accuracy of each model on the 192 people of the test set:

| Model | Accuracy |
| --- | --- |
| Random Forest | 75.0% |
| Decision Tree | 74.5% |
| Logistic Regression | 73.4% |
| XGBoost | 72.4% |

Always answering "not diabetic" would already be right for about 65% of the people. The models are too close to each other to name a winner from one split, and other versions of the packages can move the numbers a little.

In this dataset a 0 in Glucose, BloodPressure, SkinThickness, Insulin or BMI means that the value is missing (374 of 768 people have no Insulin value). The code uses these zeros as they are.
