"""
Train Model Script
==================
This script handles the model training pipeline for the Iris Flower Predictor.

Step 1: Load and explore the Iris dataset
Step 2: Prepare the data for training
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib


def main():
    """
    Main function for model training.
    
    Step 1: Load the Iris dataset
    Step 2: Explore the dataset properties
    Step 3: Separate features and target labels
    Step 4: Split data into training and testing sets
    """
    # Step 1: Load the Iris dataset
    print("Step 1: Loading Iris Flower Dataset...")
    iris = load_iris()
    
    # Step 2: Explore the dataset
    print("\nStep 2: Exploring the Dataset...\n")
    
    # Print feature names
    print("Feature Names:")
    print(iris.feature_names)
    
    # Print target class names
    print("\nTarget Class Names:")
    print(iris.target_names)
    
    # Print number of samples
    print(f"\nNumber of Samples: {iris.data.shape[0]}")
    print(f"Number of Features: {iris.data.shape[1]}")
    
    # Step 3: Separate features and target labels
    print("\n" + "="*50)
    print("Step 3: Separating Features and Target Labels")
    print("="*50 + "\n")
    
    # X contains the input features (measurements)
    X = iris.data
    
    # y contains the target labels (species)
    y = iris.target
    
    # Print shapes
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    # Print first 5 rows of X
    print("\nFirst 5 rows of X (Features):")
    print(X[:5])
    
    # Print first 5 values of y
    print("\nFirst 5 values of y (Target Labels):")
    print(y[:5])
    
    # Step 4: Split data into training and testing sets
    print("\n" + "="*50)
    print("Step 4: Train-Test Split (80/20)")
    print("="*50 + "\n")
    
    # Split with 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Print shapes of training and testing datasets
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")
    
    print(f"\nTraining samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    print(f"Total samples: {X_train.shape[0] + X_test.shape[0]}")
    
    # Step 5: Train the Decision Tree Classifier
    print("\n" + "="*50)
    print("Step 5: Training Decision Tree Classifier")
    print("="*50 + "\n")
    
    # Create a Decision Tree Classifier with random_state=42
    model = DecisionTreeClassifier(random_state=42)
    
    # Train the model using the training data
    model.fit(X_train, y_train)
    
    # Confirm that the model has been trained
    print("Decision Tree Classifier has been successfully trained!")
    
    # Step 6: Evaluate the model
    print("\n" + "="*50)
    print("Step 6: Evaluating the Model")
    print("="*50 + "\n")
    
    # Make predictions on the test set
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # Print the accuracy as a percentage
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    
    # Step 7: Serialize the model
    print("\n" + "="*50)
    print("Step 7: Serializing the Model")
    print("="*50 + "\n")
    
    # Save the trained model to the project root directory
    joblib.dump(model, "iris_model.pkl")
    
    # Confirm that the model has been saved
    print("Model has been successfully saved as 'iris_model.pkl'!")


if __name__ == "__main__":
    main()
