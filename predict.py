# predict.py
import joblib
import pandas as pd

# Load trained model pipeline
clf = joblib.load('loan_model.pkl')

print('Loan Eligibility Prediction (Yes/No)')
print('------------------------------------')

def get_numeric(prompt, dtype=float):
    """Helper to get numeric input safely"""
    while True:
        try:
            val = dtype(input(prompt + ': ').strip())
            return val
        except ValueError:
            print('❌ Invalid number, try again.')

# Collect inputs
age = get_numeric('Age', int)
income = get_numeric('Income (annual, e.g. 45000)', float)
loan_amount = get_numeric('Loan Amount', float)
credit_score = get_numeric('Credit Score (e.g. 700)', int)

# Employment status
valid_status = ['Employed', 'Self-employed', 'Unemployed']
print('\nEmployment Status options:')
for i, s in enumerate(valid_status, 1):
    print(f"{i}. {s}")

while True:
    choice = input('Choose Employment Status (enter number): ').strip()
    if choice.isdigit() and 1 <= int(choice) <= len(valid_status):
        employment = valid_status[int(choice)-1]
        break
    else:
        print('❌ Invalid choice, try again.')

# Prepare a single row of data
row = {
    'Age': age,
    'Income': income,
    'LoanAmount': loan_amount,
    'CreditScore': credit_score,
    'EmploymentStatus': employment
}
X_new = pd.DataFrame([row])

# Predict
proba = clf.predict_proba(X_new)[0][1]
label = clf.predict(X_new)[0]

# Display result
print('\nPrediction Result:')
print(f"Probability of being eligible: {proba:.2f}")
print('✅ Yes you are Eligible' if label == 1 else '❌ Not Eligible')
