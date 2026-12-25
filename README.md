# Credit-Card-Fraud-Detection
Machine learning model in Python that detects fraudulent credit card transactions using Scikit-learn, with class imbalance handling and evaluation metrics.  Topics/tags: python machine-learning scikit-learn fraud-detection pandas classification

# Credit Card Fraud Detection

A machine learning project that classifies credit card transactions as fraudulent or legitimate using Python and Scikit-learn.

## Problem
Fraudulent transactions are rare compared with normal ones, so a model can look accurate while missing most fraud. This project focuses on handling that imbalance and evaluating the model with the right metrics.

## Dataset
Credit Card Fraud Detection dataset from Kaggle (European cardholders, [284,807] transactions, [492] frauds). Features are anonymised (V1-V28) plus Time and Amount.
Note: the dataset is not included in this repo. Download it from Kaggle and place creditcard.csv in the data/ folder.

## Approach
1. Loaded and explored the data with Pandas; checked class distribution and missing values.
2. Scaled the Amount and Time columns.
3. Split data into train and test sets (stratified).
4. Handled class imbalance using [class weights / SMOTE / undersampling].
5. Trained [Logistic Regression, Random Forest] and compared them.
6. Evaluated with precision, recall, F1-score, confusion matrix and ROC-AUC.

## Results
| Model | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|--------|----|---------|
| Logistic Regression | [ ] | [ ] | [ ] | [ ] |
| Random Forest | [ ] | [ ] | [ ] | [ ] |

Accuracy alone is misleading here, so recall and precision on the fraud class are the main focus.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, [imbalanced-learn], Jupyter Notebook

## How to Run
git clone https://github.com/[your-username]/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb

## Project Structure
- data/ : dataset (not included)
- fraud_detection.ipynb : analysis and model training
- requirements.txt : dependencies

## Future Improvements
- Try XGBoost and hyperparameter tuning
- Add cross-validation
- Deploy as a simple API or Streamlit app

## Author
[Your Name] - [LinkedIn / email]
