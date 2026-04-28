# Customer Churn & Lifetime Value Prediction

A machine learning pipeline for customer analytics, focused on churn prediction and 90-day customer lifetime value estimation.

This project simulates a large-scale customer dataset, engineers behavioral and transaction features, trains interpretable predictive models, and evaluates model performance using business-relevant metrics.

## Motivation

Companies use predictive modeling to understand customer behavior, reduce churn, optimize marketing, and estimate future customer value. This project models those workflows using scalable machine learning pipelines.

## Features

Customer churn prediction  
Customer lifetime value prediction  
Synthetic large-scale customer dataset generation  
Feature engineering for engagement, recency, frequency, spend, and support behavior  
Model comparison across linear and tree-based methods  
Interpretable feature importance analysis  
Business-oriented evaluation metrics  

## Dataset

The generated dataset includes 100K customer records with:

days since last login  
monthly active days  
number of sessions  
average session length  
support tickets  
number of purchases  
total spend  
discount usage  
subscription tier  
tenure  
churn label  
future 90-day customer value  

## Models

Churn prediction:

Logistic Regression  
Random Forest Classifier  
Gradient Boosting Classifier  

Lifetime value prediction:

Ridge Regression  
Random Forest Regressor  
Gradient Boosting Regressor  

## Metrics

Churn:

ROC-AUC  
accuracy  
precision  
recall  
F1 score  

Lifetime value:

MAE  
RMSE  
R²  

## Run

```bash
pip install -r requirements.txt
python main.py