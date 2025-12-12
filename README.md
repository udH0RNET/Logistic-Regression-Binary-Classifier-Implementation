# Logistic Regression Binary Classifier — README

## Overview
This project implements **Logistic Regression from scratch** to predict diabetes risk (0/1) using three features:
- glucose_level  
- bmi  
- age  

The model uses **gradient descent**, **binary cross-entropy loss**, and **manual threshold evaluation**.

---

## 1. Data Preparation
- Load `diabetes_risk.csv`
- Display dataset info + class distribution
- Split into **75% train** (300 samples) and **25% test** (100 samples)
- Features shape: `(n, 3)`  
- Target shape: `(n,)`

---

## 2. Core Functions (Manual Implementation)
- `sigmoid()`  
- `binary_cross_entropy()`  
- `compute_gradients()`  
- Weights initialized to zeros `(3×1)`  
- Bias = 0  
- Learning rate = **0.01**  
- Epochs = **100**

---

## 3. Training
Training loop performs:
- Forward pass  
- Loss calculation  
- Gradient descent updates  
- Loss tracking  

Outputs:
- Final weights (rounded)
- Final bias
- Final loss value
- Loss curve plot

---

## 4. Evaluation & Threshold Analysis
Probabilities predicted on test set.

Metrics computed at thresholds:  
`0.3`, `0.5`, `0.7`  
- Accuracy  
- Precision  
- Recall  

Table displayed + **recommended threshold** based on best performance.

---

## Allowed Libraries
- numpy  
- pandas  
- matplotlib  
- sklearn.model_selection (train_test_split only)  
- sklearn.metrics (precision & recall only)

---

## Notes
- No `sklearn` LogisticRegression used  
- All operations are vectorized  
- Loss curve included  
