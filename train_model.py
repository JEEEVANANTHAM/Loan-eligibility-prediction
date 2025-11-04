# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


# 1. Load data
df = pd.read_csv('loan_data.csv')


# 2. Features and target
X = df.drop('Eligible', axis=1)
y = df['Eligible']


# 3. Preprocessing: numeric and categorical columns
numeric_features = ['Age', 'Income', 'LoanAmount', 'CreditScore']
cat_features = ['EmploymentStatus']


numeric_transformer = Pipeline(steps=[
('scaler', StandardScaler())
])


cat_transformer = Pipeline(steps=[
('onehot', OneHotEncoder(handle_unknown='ignore'))
])


preprocessor = ColumnTransformer(
transformers=[
('num', numeric_transformer, numeric_features),
('cat', cat_transformer, cat_features)
]
)


# 4. Create full pipeline with Logistic Regression
clf = Pipeline(steps=[
('preprocessor', preprocessor),
('classifier', LogisticRegression(max_iter=1000))
])


# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 6. Train
clf.fit(X_train, y_train)


# 7. Evaluate
y_pred = clf.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('\nClassification report:\n', classification_report(y_test, y_pred))
print('\nConfusion matrix:\n', confusion_matrix(y_test, y_pred))


# 8. Save pipeline
joblib.dump(clf, 'loan_model.pkl')
print('\nSaved trained pipeline as loan_model.pkl')


# Optional: show coefficients (for numeric features only — after preprocessing it is trickier because of one-hot)
if hasattr(clf.named_steps['classifier'], 'coef_'):
    print('\nModel coefficients (classifier):')
    print(clf.named_steps['classifier'].coef_)