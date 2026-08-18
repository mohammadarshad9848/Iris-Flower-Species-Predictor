"""
Prediction Script
=================
This script handles making predictions using the trained model.

It loads the previously trained Decision Tree model and allows the user
to enter Iris flower measurements to predict the species.
"""

import joblib
import numpy as np


def get_float_input(prompt):
    """
    Helper function to get a valid float input from the user.
    
    Args:
        prompt (str): The message to display to the user
        
    Returns:
        float: The valid float value entered by the user
    """
    while True:
        try:
            value = float(input(prompt))
            if value < 0:
                print("Please enter a positive number.\n")
                continue
            return value
        except ValueError:
            print("Invalid input! Please enter a valid number.\n")


def main():
    """
    Main function for making predictions.
    
    Step 1: Load the pre-trained model
    Step 2: Get user input for Iris flower measurements
    Step 3: Predict the Iris species
    """
    # Step 1: Load the pre-trained model
    print("Step 1: Loading the Pre-trained Model...")
    print("="*50 + "\n")
    
    # Load the trained model from the iris_model.pkl file
    model = joblib.load("iris_model.pkl")
    
    # Confirm that the model has been loaded
    print("Model has been successfully loaded from 'iris_model.pkl'!")
    print("The pre-trained Decision Tree Classifier is now ready for predictions.\n")
    
    # Step 2: Get user input for Iris flower measurements
    print("Step 2: Enter Iris Flower Measurements")
    print("="*50 + "\n")
    print("Please enter the measurements of your Iris flower:\n")
    
    # Get the four measurements from the user
    sepal_length = get_float_input("Sepal Length (cm): ")
    sepal_width = get_float_input("Sepal Width (cm): ")
    petal_length = get_float_input("Petal Length (cm): ")
    petal_width = get_float_input("Petal Width (cm): ")
    
    # Create a 2D array with the measurements in the correct format
    new_flower = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Step 3: Predict the Iris species
    print("\nStep 3: Predicting Iris Species")
    print("="*50 + "\n")
    
    # Make prediction
    predicted_class = model.predict(new_flower)[0]
    
    # Map class number to Iris species name
    iris_species = ["Setosa", "Versicolor", "Virginica"]
    predicted_species = iris_species[predicted_class]
    
    # Print the result clearly
    print(f"Predicted Iris Species: {predicted_species}")


if __name__ == "__main__":
    main()
