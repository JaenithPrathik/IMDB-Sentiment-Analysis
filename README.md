# 🧠 NLP Text Classification Suite

A Machine Learning-based Natural Language Processing (NLP) project that performs **IMDb Movie Review Sentiment Analysis** and **News Article Classification** using text preprocessing, TF-IDF vectorization, and multiple machine learning algorithms. The project demonstrates how traditional NLP techniques can effectively solve binary and multi-class text classification problems.


##  Overview

This project consists of two NLP applications:

###  IMDb Movie Review Sentiment Analysis
Predicts whether a movie review expresses a **Positive** or **Negative** sentiment based on its textual content.

###  News Article Classification
Automatically categorizes news articles into predefined categories such as Business, Sports, Politics, Technology, Entertainment, Travel, and more.

The project applies text preprocessing, feature extraction, and machine learning models to build accurate classification systems.


##  Problem Statement

Text data is generated in massive volumes every day, making manual analysis time-consuming and inefficient. This project aims to develop intelligent machine learning models capable of automatically classifying textual data.

The objectives are:

- Predict the sentiment of IMDb movie reviews.
- Automatically classify news articles into predefined categories.
- Compare the performance of different machine learning algorithms.
- Evaluate models using standard classification metrics.


##  Features

- Text preprocessing and cleaning
- Tokenization and Lemmatization
- Stopword removal
- TF-IDF Vectorization
- Feature Engineering
- Multiple Machine Learning Algorithms
- Performance Comparison
- Confusion Matrix Visualization
- Accuracy, Precision, Recall and F1-Score Evaluation


##  Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- NLTK
- Matplotlib
- Seaborn
- Jupyter Notebook


##  Dataset

### IMDb Movie Reviews
- 50,000 movie reviews
- Balanced dataset
- Positive and Negative sentiment labels

### News Articles Dataset
Contains multiple news categories including:

- Business
- Entertainment
- Food & Drink
- Parenting
- Politics
- Sports
- Style & Beauty
- Travel
- Wellness
- World News


##  Project Workflow


Dataset
   │
   ▼
Text Preprocessing
   │
   ▼
Feature Extraction (TF-IDF)
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Prediction



##  Text Preprocessing

The following preprocessing techniques were applied:

- HTML Tag Removal
- Lowercase Conversion
- Removal of Punctuation
- Removal of Special Characters
- Tokenization
- Stopword Removal
- Lemmatization
- Stemming


##  Feature Engineering

Text was converted into numerical features using:

- TF-IDF Vectorization
- Review Length
- Word Count
- Average Word Length

These features improve the learning capability of machine learning models.


##  Machine Learning Models

### IMDb Sentiment Analysis

- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)
- Random Forest

### News Article Classification

- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)


##  IMDb Sentiment Analysis Results

| Model | Accuracy |
|---------|----------|
| Logistic Regression | 54.67% |
| Naive Bayes | 82.92% |
| Support Vector Machine | 49.37% |
| **Random Forest** | **84.10%** |

**Best Model:** Random Forest


##  News Article Classification Results

| Model | Accuracy |
|---------|----------|
| Logistic Regression | 79.86% |
| Naive Bayes | 78.29% |
| **Support Vector Machine** | **80.70%** |

**Best Model:** Support Vector Machine (SVM)


##  Evaluation Metrics

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix


##  Key Insights

### IMDb Sentiment Analysis

- Random Forest achieved the highest accuracy.
- Naive Bayes performed exceptionally well for sentiment classification.
- TF-IDF significantly improved classification performance.
- Additional textual features further enhanced prediction accuracy.

### News Article Classification

- Support Vector Machine achieved the best overall performance.
- Logistic Regression delivered competitive results.
- TF-IDF effectively represented textual information for multi-class classification.


##  Learning Outcomes

This project provided hands-on experience in:

- Natural Language Processing
- Text Cleaning
- Feature Engineering
- TF-IDF Vectorization
- Machine Learning Classification
- Model Evaluation
- Data Visualization
- Multi-class Text Classification


##  Author

**Jaenith Prathik**

Artificial Intelligence & Data Science Student



##  License

This project is intended for educational and academic purposes.