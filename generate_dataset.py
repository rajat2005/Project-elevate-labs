"""
Generate a realistic Telecom Customer Churn Dataset
Based on typical patterns found in telecom industry data
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 7043  # Standard size similar to IBM Telco dataset

# Customer demographics
customer_id = [f"CUST-{str(i).zfill(5)}" for i in range(1, n+1)]
gender = np.random.choice(['Male', 'Female'], n)
senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
partner = np.random.choice(['Yes', 'No'], n, p=[0.48, 0.52])
dependents = np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70])

# Account info
tenure = np.random.exponential(scale=32, size=n).astype(int)
tenure = np.clip(tenure, 1, 72)

# Services
phone_service = np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10])
multiple_lines = []
for ps in phone_service:
    if ps == 'No':
        multiple_lines.append('No phone service')
    else:
        multiple_lines.append(np.random.choice(['Yes', 'No'], p=[0.42, 0.58]))

internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22])

# Internet-dependent services
online_security = []
online_backup = []
device_protection = []
tech_support = []
streaming_tv = []
streaming_movies = []

for inet in internet_service:
    if inet == 'No':
        online_security.append('No internet service')
        online_backup.append('No internet service')
        device_protection.append('No internet service')
        tech_support.append('No internet service')
        streaming_tv.append('No internet service')
        streaming_movies.append('No internet service')
    else:
        online_security.append(np.random.choice(['Yes', 'No'], p=[0.29, 0.71]))
        online_backup.append(np.random.choice(['Yes', 'No'], p=[0.34, 0.66]))
        device_protection.append(np.random.choice(['Yes', 'No'], p=[0.34, 0.66]))
        tech_support.append(np.random.choice(['Yes', 'No'], p=[0.29, 0.71]))
        streaming_tv.append(np.random.choice(['Yes', 'No'], p=[0.38, 0.62]))
        streaming_movies.append(np.random.choice(['Yes', 'No'], p=[0.39, 0.61]))

# Contract & billing
contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.21, 0.24])
paperless_billing = np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41])
payment_method = np.random.choice([
    'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
], n, p=[0.34, 0.23, 0.22, 0.21])

# Monthly charges based on services
monthly_charges = []
for i in range(n):
    base = 20
    if phone_service[i] == 'Yes': base += np.random.uniform(0, 10)
    if multiple_lines[i] == 'Yes': base += np.random.uniform(5, 15)
    if internet_service[i] == 'DSL': base += np.random.uniform(15, 30)
    elif internet_service[i] == 'Fiber optic': base += np.random.uniform(30, 55)
    if online_security[i] == 'Yes': base += np.random.uniform(5, 10)
    if online_backup[i] == 'Yes': base += np.random.uniform(5, 10)
    if device_protection[i] == 'Yes': base += np.random.uniform(3, 8)
    if tech_support[i] == 'Yes': base += np.random.uniform(5, 10)
    if streaming_tv[i] == 'Yes': base += np.random.uniform(5, 12)
    if streaming_movies[i] == 'Yes': base += np.random.uniform(5, 12)
    monthly_charges.append(round(base + np.random.normal(0, 3), 2))

monthly_charges = np.array(monthly_charges)
monthly_charges = np.clip(monthly_charges, 18.25, 118.75)

# Total charges
total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 50, n), 2)
total_charges = np.clip(total_charges, 18.8, 8684.8)

# Churn - influenced by multiple factors
churn_prob = np.zeros(n)
churn_prob += (contract == 'Month-to-month') * 0.25
churn_prob += (contract == 'One year') * 0.05
churn_prob += (contract == 'Two year') * 0.02
churn_prob += (internet_service == 'Fiber optic') * 0.12
churn_prob += (np.array(online_security) == 'No') * 0.05
churn_prob += (np.array(tech_support) == 'No') * 0.05
churn_prob += (payment_method == 'Electronic check') * 0.08
churn_prob += (senior_citizen == 1) * 0.05
churn_prob += (tenure < 12) * 0.1
churn_prob += (tenure < 6) * 0.08
churn_prob += (monthly_charges > 70) * 0.05
churn_prob += (paperless_billing == 'Yes') * 0.03
churn_prob += (dependents == 'No') * 0.03
churn_prob += np.random.normal(0, 0.05, n)
churn_prob = np.clip(churn_prob, 0.01, 0.95)

churn = np.array(['Yes' if np.random.random() < p else 'No' for p in churn_prob])

# Create DataFrame
df = pd.DataFrame({
    'customerID': customer_id,
    'gender': gender,
    'SeniorCitizen': senior_citizen,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'Churn': churn
})

# Add some realistic missing values in TotalCharges (like original dataset)
missing_idx = np.random.choice(n, size=11, replace=False)
df.loc[missing_idx, 'TotalCharges'] = ' '

df.to_csv('/home/user/telecom-churn-analysis/telecom_customer_churn.csv', index=False)
print(f"Dataset created: {df.shape}")
print(f"Churn distribution:\n{df['Churn'].value_counts()}")
print(f"\nFirst 5 rows:\n{df.head()}")
