# Customer Churn Prediction using Machine Learning

## Project Overview

Customer churn prediction is the process of identifying customers who are likely to stop using a company's services. This project uses Machine Learning to predict customer churn based on customer demographics, account information, and service usage.

The project includes data preprocessing, feature engineering, model training, model evaluation, hyperparameter tuning, and prediction on new customer data.

---

## Problem Statement

Telecommunication companies lose revenue when customers leave their services. Predicting customer churn helps businesses:

* Identify customers at risk of leaving
* Improve customer retention strategies
* Reduce revenue loss
* Increase customer satisfaction

The objective of this project is to build a classification model that predicts whether a customer will churn or not.

---

## Dataset

The dataset contains customer information such as:

* CustomerID
* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies
* Contract
* Paperless Billing
* Payment Method
* Monthly Charges
* Total Charges
* Churn (Target Variable)

### Target Variable

* **0 → No Churn**
* **1 → Churn**

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Imbalanced-learn (SMOTE)
* Pickle

---

## Project Workflow

### 1. Data Loading

* Import dataset
* Explore dataset
* Check data types
* Handle missing values

---

### 2. Data Preprocessing

* Remove unnecessary columns
* Handle missing values
* Encode categorical variables
* Feature scaling (if required)

---

### 3. Train-Test Split

Split the dataset into:

* 80% Training Data
* 20% Testing Data

```python
train_test_split(X, y, test_size=0.2, random_state=42)
```

---

### 4. Handle Class Imbalance

SMOTE (Synthetic Minority Oversampling Technique) is used to balance the dataset.

```python
SMOTE(random_state=42)
```

---

### 5. Model Training

The following machine learning models were trained:

* Logistic Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors
* Support Vector Machine
* Gradient Boosting
* XGBoost (Optional)

---

### 6. Cross Validation

5-Fold Cross Validation is used to evaluate each model.

```python
cross_val_score(model,
                X_train_smote,
                y_train_smote,
                cv=5,
                scoring='accuracy')
```

This helps estimate model performance more reliably.

---

### 7. Hyperparameter Tuning

GridSearchCV is used to find the best parameters.

Example:

```python
GridSearchCV(
    estimator=model,
    param_grid=params,
    cv=5,
    scoring='accuracy'
)
```

---

### 8. Model Evaluation

Evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* ROC-AUC Score

---

### 9. Save the Model

The trained model is saved using Pickle.

```python
pickle.dump(model, open("customer_churn_model.pkl", "wb"))
```

The encoders are also saved.

```python
pickle.dump(encoders, open("encoders.pkl", "wb"))
```

---

### 10. Prediction

Load the saved model and encoders.

Provide customer details.

Convert categorical values using saved encoders.

Predict:

* Customer Churn
* Prediction Probability

Example Output:

```
Prediction: No Churn

Prediction Probability:

No Churn : 78%

Churn    : 22%
```

---

## Project Structure

```
Customer-Churn-Prediction/
│
├── Customer Churn Prediction.ipynb
├── customer_churn_model.pkl
├── encoders.pkl
├── dataset.csv
├── README.md
└── requirements.txt
```

---

## Installation

Clone the repository.

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
```

Navigate to the project folder.

```bash
cd customer-churn-prediction
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
imbalanced-learn
pickle-mixin
```

Install manually:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn
```

---

## How to Run

Run the notebook.

```bash
jupyter notebook
```

or

```bash
python Customer_Churn_Prediction.py
```

---

## Sample Prediction

Input:

```
Gender              : Female
Senior Citizen      : No
Partner             : Yes
Dependents          : No
Internet Service    : DSL
Contract            : Month-to-month
Monthly Charges     : 29.85
Total Charges       : 29.85
```

Output:

```
Prediction : No Churn

Probability

No Churn : 78%

Churn    : 22%
```

---

## Machine Learning Pipeline

```
Dataset
   │
   ▼
Data Cleaning
   │
   ▼
Encoding
   │
   ▼
Train-Test Split
   │
   ▼
SMOTE
   │
   ▼
Model Training
   │
   ▼
Cross Validation
   │
   ▼
Hyperparameter Tuning
   │
   ▼
Model Evaluation
   │
   ▼
Save Model
   │
   ▼
Predict New Customer
```

---

## Future Improvements

* Deploy the model using Flask or FastAPI.
* Create a Streamlit web application.
* Add feature importance visualization.
* Perform real-time customer churn prediction.
* Experiment with advanced ensemble models.

---

## Author

**Shraddha Upadhye**


---

## License

This project is licensed under the **MIT License**. Feel free to use and modify it for learning and research purposes.
