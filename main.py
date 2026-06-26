"""
Main entry point for the project.
"""

from src.train import main as train_pipeline
from src.evaluate import main as evaluation_pipeline
from src.predict import main as prediction_pipeline

def main():
    print("=" * 70)
    print("Sentiment Analysis Project")
    print("=" * 70)
    print("\nSTEP 1 : Training Models")
    train_pipeline()

    print("\nSTEP 2 : Evaluating Models")
    evaluation_pipeline()
    
    print("\nSTEP 3 : Ready for Prediction")
    while True:
        choice = input(
            "\nDo you want to predict a review? (y/n): "
        ).lower()
        if choice == "y":
            prediction_pipeline()
        else:
            break
    print("\nProject Finished Successfully!")

if __name__ == "__main__":
    main()