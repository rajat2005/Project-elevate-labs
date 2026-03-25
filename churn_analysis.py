"""
=============================================================================
CUSTOMER CHURN ANALYSIS FOR TELECOM INDUSTRY
=============================================================================
Project: Internship Phase Project
Tools: Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn)
Dataset: Telecom Customer Churn Dataset (7,043 records, 21 features)
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 10

SAVE_DIR = '/home/user/telecom-churn-analysis/visualizations/'

print("=" * 70)
print("      CUSTOMER CHURN ANALYSIS FOR TELECOM INDUSTRY")
print("=" * 70)

# ============================================================================
# 1. DATA LOADING & INITIAL EXPLORATION
# ============================================================================
print("\n📊 STEP 1: DATA LOADING & EXPLORATION")
print("-" * 50)

df = pd.read_csv('/home/user/telecom-churn-analysis/telecom_customer_churn.csv')

print(f"Dataset Shape: {df.shape}")
print(f"Total Customers: {df.shape[0]}")
print(f"Total Features: {df.shape[1]}")
print(f"\nColumn Types:\n{df.dtypes.value_counts()}")
print(f"\nFirst 5 Rows:\n{df.head()}")

# ============================================================================
# 2. DATA CLEANING
# ============================================================================
print("\n\n🧹 STEP 2: DATA CLEANING")
print("-" * 50)

# Handle TotalCharges - convert to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
missing_total = df['TotalCharges'].isnull().sum()
print(f"Missing values in TotalCharges: {missing_total}")

# Fill missing with median
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"Duplicate rows: {duplicates}")

# Missing values summary
print(f"\nMissing Values After Cleaning:\n{df.isnull().sum().sum()} total missing values")

# Convert SeniorCitizen to categorical for better analysis
df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

# Create binary churn column for modeling
df['Churn_Binary'] = (df['Churn'] == 'Yes').astype(int)

print("\n✅ Data cleaning completed!")

# ============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n\n📈 STEP 3: EXPLORATORY DATA ANALYSIS")
print("-" * 50)

# --- 3.1 Churn Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
churn_counts = df['Churn'].value_counts()
colors = ['#2ecc71', '#e74c3c']

# Pie chart
axes[0].pie(churn_counts.values, labels=['Not Churned', 'Churned'], 
            autopct='%1.1f%%', colors=colors, startangle=90,
            explode=(0, 0.05), shadow=True, textprops={'fontsize': 12})
axes[0].set_title('Customer Churn Distribution', fontsize=14, fontweight='bold')

# Bar chart
bars = axes[1].bar(churn_counts.index, churn_counts.values, color=colors, 
                    edgecolor='black', linewidth=0.5)
for bar, val in zip(bars, churn_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
                f'{val}\n({val/len(df)*100:.1f}%)', ha='center', fontsize=11, fontweight='bold')
axes[1].set_title('Churn Count', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Number of Customers')
axes[1].set_xlabel('Churn Status')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}01_churn_distribution.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 01_churn_distribution.png")

churn_rate = churn_counts['Yes'] / len(df) * 100
print(f"   Churn Rate: {churn_rate:.1f}%")
print(f"   Retained: {churn_counts['No']} | Churned: {churn_counts['Yes']}")

# --- 3.2 Churn by Demographics ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

demo_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']
for idx, col in enumerate(demo_cols):
    ax = axes[idx // 2][idx % 2]
    ct = pd.crosstab(df[col], df['Churn'])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_title(f'Churn Rate by {col}', fontsize=13, fontweight='bold')
    ax.set_ylabel('Percentage (%)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(['Not Churned', 'Churned'], loc='upper right')
    # Add percentage labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', fontsize=8)

plt.suptitle('Customer Demographics vs Churn', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}02_demographics_churn.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 02_demographics_churn.png")

# --- 3.3 Churn by Services ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
service_cols = ['InternetService', 'OnlineSecurity', 'TechSupport', 
                'OnlineBackup', 'StreamingTV', 'Contract']

for idx, col in enumerate(service_cols):
    ax = axes[idx // 3][idx % 3]
    ct = pd.crosstab(df[col], df['Churn'])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_title(f'Churn by {col}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.legend(['Not Churned', 'Churned'], fontsize=8)

plt.suptitle('Service Features vs Churn', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}03_services_churn.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 03_services_churn.png")

# --- 3.4 Tenure Distribution by Churn ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
for label, color in zip(['No', 'Yes'], colors):
    subset = df[df['Churn'] == label]
    axes[0].hist(subset['tenure'], bins=30, alpha=0.6, label=f'Churn={label}', 
                 color=color, edgecolor='black', linewidth=0.5)
axes[0].set_title('Tenure Distribution by Churn', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Tenure (months)')
axes[0].set_ylabel('Number of Customers')
axes[0].legend()

# Box plot
sns.boxplot(data=df, x='Churn', y='tenure', palette=colors, ax=axes[1])
axes[1].set_title('Tenure Box Plot by Churn', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}04_tenure_analysis.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 04_tenure_analysis.png")

avg_tenure_churn = df.groupby('Churn')['tenure'].mean()
print(f"   Avg Tenure - Churned: {avg_tenure_churn['Yes']:.1f} months")
print(f"   Avg Tenure - Retained: {avg_tenure_churn['No']:.1f} months")

# --- 3.5 Monthly Charges Analysis ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True, 
            palette=colors, ax=axes[0], alpha=0.5)
axes[0].set_title('Monthly Charges Distribution by Churn', fontsize=14, fontweight='bold')

sns.violinplot(data=df, x='Churn', y='MonthlyCharges', palette=colors, ax=axes[1])
axes[1].set_title('Monthly Charges Violin Plot', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}05_monthly_charges.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 05_monthly_charges.png")

avg_charges = df.groupby('Churn')['MonthlyCharges'].mean()
print(f"   Avg Monthly Charges - Churned: ${avg_charges['Yes']:.2f}")
print(f"   Avg Monthly Charges - Retained: ${avg_charges['No']:.2f}")

# --- 3.6 Contract Type vs Churn Deep Dive ---
fig, ax = plt.subplots(figsize=(10, 6))
contract_churn = df.groupby(['Contract', 'Churn']).size().unstack()
contract_pct = contract_churn.div(contract_churn.sum(axis=1), axis=0) * 100
contract_pct.plot(kind='barh', stacked=True, color=colors, ax=ax, edgecolor='black', linewidth=0.5)
ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
ax.set_xlabel('Percentage (%)')
ax.legend(['Not Churned', 'Churned'])
for i, (idx, row) in enumerate(contract_pct.iterrows()):
    ax.text(row['No']/2, i, f"{row['No']:.1f}%", ha='center', va='center', 
            fontweight='bold', color='white', fontsize=11)
    ax.text(row['No'] + row['Yes']/2, i, f"{row['Yes']:.1f}%", ha='center', 
            va='center', fontweight='bold', color='white', fontsize=11)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}06_contract_churn.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 06_contract_churn.png")

# --- 3.7 Payment Method Analysis ---
fig, ax = plt.subplots(figsize=(10, 6))
pay_churn = pd.crosstab(df['PaymentMethod'], df['Churn'])
pay_pct = pay_churn.div(pay_churn.sum(axis=1), axis=0) * 100
pay_pct.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
ax.set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
ax.set_ylabel('Percentage (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
ax.legend(['Not Churned', 'Churned'])

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}07_payment_method.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 07_payment_method.png")

# --- 3.8 Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(10, 8))
numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn_Binary']].copy()

# Encode some categorical variables for correlation
le = LabelEncoder()
for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
    numeric_df[col] = le.fit_transform(df[col])

corr_matrix = numeric_df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdYlBu_r', center=0,
            fmt='.2f', square=True, linewidths=1, ax=ax)
ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}08_correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 08_correlation_heatmap.png")

# ============================================================================
# 4. STATISTICAL ANALYSIS
# ============================================================================
print("\n\n📊 STEP 4: STATISTICAL ANALYSIS")
print("-" * 50)

# Key metrics
print("KEY METRICS:")
print(f"  Overall Churn Rate: {churn_rate:.1f}%")
print(f"  Average Tenure: {df['tenure'].mean():.1f} months")
print(f"  Average Monthly Charges: ${df['MonthlyCharges'].mean():.2f}")
print(f"  Average Total Charges: ${df['TotalCharges'].mean():.2f}")

# Churn by contract
print("\n  Churn Rate by Contract:")
for contract_type in df['Contract'].unique():
    subset = df[df['Contract'] == contract_type]
    rate = (subset['Churn'] == 'Yes').mean() * 100
    print(f"    {contract_type}: {rate:.1f}%")

# Churn by internet service
print("\n  Churn Rate by Internet Service:")
for inet in df['InternetService'].unique():
    subset = df[df['InternetService'] == inet]
    rate = (subset['Churn'] == 'Yes').mean() * 100
    print(f"    {inet}: {rate:.1f}%")

# ============================================================================
# 5. MACHINE LEARNING - CHURN PREDICTION
# ============================================================================
print("\n\n🤖 STEP 5: MACHINE LEARNING MODEL")
print("-" * 50)

# Prepare data for modeling
df_ml = df.drop(['customerID', 'Churn', 'Churn_Binary'], axis=1).copy()
target = df['Churn_Binary']

# Encode categorical variables
le_dict = {}
for col in df_ml.select_dtypes(include='object').columns:
    le_dict[col] = LabelEncoder()
    df_ml[col] = le_dict[col].fit_transform(df_ml[col])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df_ml, target, test_size=0.2, random_state=42, stratify=target
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# --- Model 1: Logistic Regression ---
print("\n--- Logistic Regression ---")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]

lr_acc = accuracy_score(y_test, lr_pred)
lr_auc = roc_auc_score(y_test, lr_prob)
print(f"Accuracy: {lr_acc:.4f}")
print(f"AUC-ROC: {lr_auc:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, lr_pred, target_names=['Not Churned', 'Churned'])}")

# --- Model 2: Random Forest ---
print("\n--- Random Forest ---")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_prob)
print(f"Accuracy: {rf_acc:.4f}")
print(f"AUC-ROC: {rf_auc:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, rf_pred, target_names=['Not Churned', 'Churned'])}")

# --- Model Comparison ---
print("\n📊 MODEL COMPARISON:")
print(f"{'Model':<25} {'Accuracy':<12} {'AUC-ROC':<12}")
print("-" * 49)
print(f"{'Logistic Regression':<25} {lr_acc:<12.4f} {lr_auc:<12.4f}")
print(f"{'Random Forest':<25} {rf_acc:<12.4f} {rf_auc:<12.4f}")

# --- Confusion Matrices ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, pred, name in zip(axes, [lr_pred, rf_pred], ['Logistic Regression', 'Random Forest']):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Not Churned', 'Churned'],
                yticklabels=['Not Churned', 'Churned'])
    ax.set_title(f'{name}\nConfusion Matrix', fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}09_confusion_matrices.png', bbox_inches='tight')
plt.close()
print("\n✅ Saved: 09_confusion_matrices.png")

# --- ROC Curves ---
fig, ax = plt.subplots(figsize=(8, 6))

for prob, name, color in zip([lr_prob, rf_prob], 
                              ['Logistic Regression', 'Random Forest'],
                              ['#3498db', '#e74c3c']):
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC = {auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}10_roc_curves.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 10_roc_curves.png")

# --- Feature Importance ---
fig, ax = plt.subplots(figsize=(10, 8))
feature_imp = pd.Series(rf_model.feature_importances_, index=df_ml.columns)
feature_imp = feature_imp.sort_values(ascending=True)
feature_imp.plot(kind='barh', ax=ax, color=sns.color_palette('viridis', len(feature_imp)))
ax.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}11_feature_importance.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 11_feature_importance.png")

# ============================================================================
# 6. KEY FINDINGS & RECOMMENDATIONS
# ============================================================================
print("\n\n💡 STEP 6: KEY FINDINGS & BUSINESS RECOMMENDATIONS")
print("=" * 70)

print("""
KEY FINDINGS:
━━━━━━━━━━━━
1. The overall churn rate is approximately {:.1f}%, indicating significant 
   customer attrition in the telecom company.

2. Month-to-month contract customers have the HIGHEST churn rate — they are 
   the most at-risk segment.

3. Customers with Fiber Optic internet service churn more than DSL users, 
   possibly due to higher costs or service quality issues.

4. New customers (tenure < 12 months) are most likely to churn — early 
   engagement is critical.

5. Customers WITHOUT Online Security and Tech Support services churn at 
   higher rates.

6. Electronic check payment users have a noticeably higher churn rate.

7. Higher monthly charges correlate with increased churn probability.

BUSINESS RECOMMENDATIONS:
━━━━━━━━━━━━━━━━━━━━━━━━
1. OFFER INCENTIVES for month-to-month customers to switch to annual contracts 
   (discounts, free months, loyalty rewards).

2. IMPROVE FIBER OPTIC SERVICE quality or offer competitive pricing to 
   reduce dissatisfaction.

3. IMPLEMENT an early-engagement program for new customers in their first 
   6 months (welcome calls, onboarding support).

4. BUNDLE security and tech support services at discounted rates to increase 
   customer stickiness.

5. ENCOURAGE automatic payment methods by offering small discounts for 
   bank transfer or credit card payments.

6. USE THE PREDICTION MODEL to proactively identify at-risk customers and 
   intervene before they churn.
""".format(churn_rate))

# --- Summary Dashboard ---
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('TELECOM CUSTOMER CHURN - EXECUTIVE DASHBOARD', 
             fontsize=18, fontweight='bold', y=1.02)

# 1. Churn pie
axes[0,0].pie(churn_counts.values, labels=['Retained', 'Churned'], 
              autopct='%1.1f%%', colors=colors, startangle=90, explode=(0, 0.05))
axes[0,0].set_title('Churn Distribution', fontweight='bold')

# 2. Contract churn
contract_churn_rate = df.groupby('Contract')['Churn_Binary'].mean() * 100
bars = axes[0,1].bar(contract_churn_rate.index, contract_churn_rate.values, 
                      color=['#e74c3c', '#f39c12', '#2ecc71'])
axes[0,1].set_title('Churn Rate by Contract', fontweight='bold')
axes[0,1].set_ylabel('Churn Rate (%)')
for bar, val in zip(bars, contract_churn_rate.values):
    axes[0,1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                   f'{val:.1f}%', ha='center', fontweight='bold')
axes[0,1].set_xticklabels(contract_churn_rate.index, rotation=15)

# 3. Tenure vs Churn
axes[0,2].hist([df[df['Churn']=='No']['tenure'], df[df['Churn']=='Yes']['tenure']], 
               bins=20, color=colors, label=['Retained', 'Churned'], alpha=0.7, stacked=True)
axes[0,2].set_title('Tenure Distribution', fontweight='bold')
axes[0,2].set_xlabel('Months')
axes[0,2].legend()

# 4. Internet Service churn
inet_churn = df.groupby('InternetService')['Churn_Binary'].mean() * 100
bars = axes[1,0].bar(inet_churn.index, inet_churn.values, color=['#3498db', '#e74c3c', '#2ecc71'])
axes[1,0].set_title('Churn by Internet Service', fontweight='bold')
axes[1,0].set_ylabel('Churn Rate (%)')
for bar, val in zip(bars, inet_churn.values):
    axes[1,0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                   f'{val:.1f}%', ha='center', fontweight='bold')

# 5. Monthly charges
sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True, 
            palette=colors, ax=axes[1,1], alpha=0.5)
axes[1,1].set_title('Monthly Charges Distribution', fontweight='bold')

# 6. Feature importance (top 8)
top_features = feature_imp.tail(8)
axes[1,2].barh(top_features.index, top_features.values, color=sns.color_palette('viridis', 8))
axes[1,2].set_title('Top 8 Feature Importance', fontweight='bold')
axes[1,2].set_xlabel('Importance')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}12_executive_dashboard.png', bbox_inches='tight')
plt.close()
print("✅ Saved: 12_executive_dashboard.png")

print("\n" + "=" * 70)
print("   ANALYSIS COMPLETE! All visualizations saved.")
print("=" * 70)

# Save model results to a text file for report generation
with open('/home/user/telecom-churn-analysis/model_results.txt', 'w') as f:
    f.write(f"Churn Rate: {churn_rate:.1f}%\n")
    f.write(f"LR Accuracy: {lr_acc:.4f}\n")
    f.write(f"LR AUC: {lr_auc:.4f}\n")
    f.write(f"RF Accuracy: {rf_acc:.4f}\n")
    f.write(f"RF AUC: {rf_auc:.4f}\n")
    f.write(f"Avg Tenure Churned: {avg_tenure_churn['Yes']:.1f}\n")
    f.write(f"Avg Tenure Retained: {avg_tenure_churn['No']:.1f}\n")
    f.write(f"Avg Charges Churned: {avg_charges['Yes']:.2f}\n")
    f.write(f"Avg Charges Retained: {avg_charges['No']:.2f}\n")
