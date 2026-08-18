# Iris Flower Predictor

## 1. Project Title
**Iris Flower Species Classification using Decision Tree Classifier**

## 2. Project Objective
The objective of this project is to build a machine learning model that can automatically classify Iris flowers into one of three species (Setosa, Versicolor, or Virginica) based on their physical measurements. This project demonstrates the complete machine learning workflow, from data preparation to model training, evaluation, and making predictions.

## 3. Project Description
This is an introductory machine learning project designed for AIML laboratory experiments. It implements a Decision Tree Classifier to predict Iris flower species based on four key measurements:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The project consists of two main scripts:
- **train_model.py**: Loads the dataset, trains the model, evaluates its performance, and saves it to a file
- **predict.py**: Loads the trained model and allows users to predict the species of new Iris flowers by entering measurements through the terminal

## 4. Technologies Used
- **Python 3.x**: Programming language
- **scikit-learn**: Machine learning library for model training and evaluation
- **NumPy**: Numerical computing library for array operations
- **Joblib**: Library for model serialization and deserialization

## 5. Dataset Used
The Iris dataset is used in this project. This is a classic and widely used dataset in machine learning:
- **Source**: Included in scikit-learn
- **Number of Samples**: 150 Iris flowers
- **Number of Features**: 4 numerical features (sepal and petal measurements)
- **Number of Classes**: 3 species (Setosa, Versicolor, Virginica)
- **Feature Measurements**: All in centimeters

## 6. Machine Learning Algorithm
**Decision Tree Classifier** is used for this project. A Decision Tree is a supervised learning algorithm that makes decisions by learning simple decision rules from the training data. It works like a flowchart, asking yes/no questions about each feature to gradually narrow down the classification.

**Why Decision Tree?**
- Easy to understand and interpret
- Requires minimal data preprocessing
- Fast to train and make predictions
- Suitable for educational purposes

## 7. Model Serialization using Joblib
After training, the model is saved to a file using **Joblib** to enable reuse without retraining:
- The trained model is saved as `iris_model.pkl`
- The serialized model can be loaded quickly for making predictions
- This approach saves computational time and resources
- The model file is stored in the project root directory

## 8. Project Structure
```
Iris-Flower-Predictor/
├── train_model.py      # Script for training and evaluating the model
├── predict.py          # Script for making predictions on new data
├── iris_model.pkl      # Serialized trained model (created after running train_model.py)
├── requirements.txt    # Python package dependencies
└── README.md           # Project documentation
```

## 9. Installation Steps

### Step 1: Clone or Download the Project
Navigate to the project directory in your terminal.

### Step 2: Install Required Libraries
Create a virtual environment (optional but recommended):
```bash
python -m venv venv
```

Activate the virtual environment:
- **On Windows**: `venv\Scripts\activate`
- **On macOS/Linux**: `source venv/bin/activate`

Install the required packages:
```bash
pip install scikit-learn numpy joblib
```

Or, if you have a requirements.txt file:
```bash
pip install -r requirements.txt
```

## 10. How to Train the Model

### Step 1: Run the Training Script
In your terminal, navigate to the project directory and execute:
```bash
python train_model.py
```

### Step 2: What Happens During Training
The script performs the following steps:
1. Loads the Iris dataset from scikit-learn
2. Explores the dataset to understand its structure
3. Splits the data into 80% training and 20% testing sets
4. Creates and trains a Decision Tree Classifier
5. Evaluates the model's accuracy on the test set
6. Saves the trained model to `iris_model.pkl`

### Step 3: Verify Training Success
You should see output showing:
- Dataset exploration information
- Number of training and testing samples
- Confirmation that the model has been trained
- The accuracy percentage of the model
- Confirmation that the model has been saved

## 11. How to Make Predictions

### Step 1: Run the Prediction Script
In your terminal, execute:
```bash
python predict.py
```

### Step 2: Enter Iris Flower Measurements
When prompted, enter the measurements of an Iris flower in centimeters:
- Sepal Length (e.g., 5.1)
- Sepal Width (e.g., 3.5)
- Petal Length (e.g., 1.4)
- Petal Width (e.g., 0.2)

### Step 3: Get the Prediction
The model will load the trained classifier and predict the Iris species for your input.

**Note**: If `iris_model.pkl` does not exist, first run `python train_model.py` to train and save the model.

## 12. Expected Output

### Training Output Example
```
Step 1: Loading Iris Flower Dataset...

Step 2: Exploring the Dataset...

Feature Names:
['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

Target Class Names:
['setosa' 'versicolor' 'virginica']

Number of Samples: 150
Number of Features: 4

...

Step 5: Training Decision Tree Classifier
==================================================

Decision Tree Classifier has been successfully trained!

Step 6: Evaluating the Model
==================================================

Model Accuracy: 96.67%

Step 7: Serializing the Model
==================================================

Model has been successfully saved as 'iris_model.pkl'!
```

### Prediction Output Example
```
Step 1: Loading the Pre-trained Model...
==================================================

Model has been successfully loaded from 'iris_model.pkl'!
The pre-trained Decision Tree Classifier is now ready for predictions.

Step 2: Enter Iris Flower Measurements
==================================================

Please enter the measurements of your Iris flower:

Sepal Length (cm): 5.1
Sepal Width (cm): 3.5
Petal Length (cm): 1.4
Petal Width (cm): 0.2

Step 3: Predicting Iris Species
==================================================

Predicted Iris Species: Setosa
```

## 13. Conclusion
This Iris Flower Predictor project demonstrates the fundamental concepts of machine learning in a simple, educational format. Through this project, you learn:
- How to load and prepare data for machine learning
- How to split data into training and testing sets
- How to train a classification model using Decision Trees
- How to evaluate model performance using accuracy metrics
- How to save and reuse trained models
- How to make predictions on new data

This project serves as an excellent foundation for understanding machine learning workflows and can be extended with more advanced techniques such as different algorithms, hyperparameter tuning, or cross-validation. The skills learned here are applicable to many real-world classification problems.

---

**Author**: AIML Laboratory  
**Date**: 2026  
**License**: Open Source

