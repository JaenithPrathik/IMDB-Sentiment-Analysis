# 🚀 Modular NLP Text Classification Suite

A production-style **Natural Language Processing (NLP)** project that performs **IMDb Movie Review Sentiment Analysis** using traditional Machine Learning algorithms. The repository follows a modular architecture with separate pipelines for preprocessing, feature engineering, model training, evaluation, visualization, and prediction.

---

# Overview

This repository demonstrates an end-to-end NLP workflow for solving text classification problems using machine learning.

## IMDb Movie Review Sentiment Analysis

Predicts whether a movie review expresses **Positive** or **Negative** sentiment.

# Features

* Modular project architecture
* Automated text preprocessing pipeline
* TF-IDF feature extraction
* Multiple Machine Learning models
* Automatic model comparison
* Automatic best model selection
* Model persistence using Joblib
* Automated evaluation metrics
* Confusion Matrix generation
* Performance visualization
* Interactive prediction pipeline
* Batch prediction support
* Reproducible configuration

---

# Project Structure

```text
Sentiment-Analysis-News-Article-Classification/
│
├── assets/
│   ├── accuracy_comparison.png
│   ├── precision_recall_f1.png
│   └── logistic_regression_confusion_matrix.png
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── classifiers/
│   └── vectorizers/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
│
├── reports/
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualization.py
│   ├── predict.py
│   ├── utils.py
│   └── __init__.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Dataset

## IMDb Movie Reviews

* 50,000 movie reviews
* Balanced dataset
* Binary classification
* Labels:

  * Positive
  * Negative

---

# Project Workflow

```text
Raw Dataset
      │
      ▼
Text Preprocessing
      │
      ▼
Feature Engineering (TF-IDF)
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Performance Comparison
      │
      ▼
Visualization
      │
      ▼
Prediction
```

---

# Text Preprocessing

The preprocessing pipeline includes:

* HTML tag removal
* URL removal
* Number removal
* Lowercase conversion
* Punctuation removal
* Special character removal
* Extra whitespace removal
* Tokenization
* Stopword removal
* Lemmatization
* Stemming

---

# Feature Engineering

The cleaned text is transformed into numerical features using:

* TF-IDF Vectorization
* Configurable Maximum Features
* Saved Vectorizer for inference

---

# Machine Learning Models

The project trains and compares the following algorithms:

* Logistic Regression
* Naive Bayes
* Linear Support Vector Machine (SVM)
* Random Forest
* Decision Tree

The best-performing model is automatically selected and saved for future predictions.

---

# Model Performance

The models were evaluated using Accuracy, Precision, Recall, and F1-Score.

| Rank | Model                         |  Accuracy  |  Precision |   Recall   |  F1-Score  |
| ---- | ----------------------------- | :--------: | :--------: | :--------: | :--------: |
| 1 | **Logistic Regression**       | **88.60%** | **88.62%** | **88.60%** | **88.60%** |
| 2 | Linear Support Vector Machine |   87.78%   |   87.79%   |   87.78%   |   87.78%   |
| 3 | Naive Bayes                   |   85.24%   |   85.25%   |   85.24%   |   85.24%   |
| 4    | Random Forest                 |   85.18%   |   85.19%   |   85.18%   |   85.18%   |
| 5    | Decision Tree                 |   72.25%   |   72.25%   |   72.25%   |   72.25%   |

### Best Performing Model

**Logistic Regression** achieved the highest overall performance with an **Accuracy of 88.60%**, making it the best-performing model for IMDb Movie Review Sentiment Analysis.

---

# Evaluation Metrics

Each model is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

The evaluation results are automatically exported to:

```text
outputs/
└── metrics/
    └── model_metrics.csv
```

---

# Performance Visualizations

The evaluation pipeline automatically generates the following visualizations.

## Accuracy Comparison

![Accuracy Comparison](assets/accuracy_comparison.png)

---

## Precision, Recall & F1-Score Comparison

![Precision Recall F1](assets/precision_recall_f1.png)

---

## Confusion Matrix (Best Model – Logistic Regression)

![Confusion Matrix](assets/logistic_regression_confusion_matrix.png)

---

# Prediction Pipeline

The prediction module supports:

* Single review prediction
* Batch prediction
* Automatic preprocessing
* TF-IDF transformation
* Prediction using the best saved model

Generated predictions are stored in:

```text
outputs/
└── predictions/
```

---

# Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK
* BeautifulSoup4
* Matplotlib
* Joblib

---

# Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

#  Running the Project

Train the models:

```bash
python -m src.train
```

Evaluate all models:

```bash
python -m src.evaluate
```

Run the prediction module:

```bash
python -m src.predict
```

Or execute the complete project pipeline:

```bash
python main.py
```

---

# Generated Outputs

After execution, the project automatically creates:

```text
models/
├── classifiers/
├── vectorizers/

outputs/
├── figures/
├── metrics/
└── predictions/
```

---

# Learning Outcomes

This project demonstrates practical experience in:

* Natural Language Processing (NLP)
* Text Cleaning & Preprocessing
* Feature Engineering
* TF-IDF Vectorization
* Machine Learning Classification
* Model Evaluation
* Performance Visualization
* Model Persistence
* Modular Python Development
* End-to-End Machine Learning Pipeline Design

---

# Author

**Jaenith Prathik**

B.Tech – Artificial Intelligence & Data Science

---

# License

This project is intended for educational and academic purposes.
