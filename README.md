# 📊 Customer Churn Analysis for Telecom Industry

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-green?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

Customer churn is one of the most critical challenges in the telecom industry. This project analyzes a telecom company's customer data (**7,043 records, 21 features**) to identify key factors driving customer attrition and build predictive models to forecast churn.

## 🎯 Objectives

- Analyze customer demographics, services, and billing patterns affecting churn
- Identify high-risk customer segments through Exploratory Data Analysis (EDA)
- Build Machine Learning models (Logistic Regression & Random Forest) to predict churn
- Provide actionable business recommendations to improve customer retention

## 🗂️ Project Structure

```
telecom-churn-analysis/
├── README.md                          # Project documentation
├── telecom_customer_churn.csv         # Dataset (7,043 records)
├── churn_analysis.py                  # Complete analysis script
├── generate_dataset.py                # Dataset generation script
├── Telecom_Churn_Analysis_Report.pdf  # Project report (1-2 pages)
└── visualizations/                    # All generated charts
    ├── 01_churn_distribution.png
    ├── 02_demographics_churn.png
    ├── 03_services_churn.png
    ├── 04_tenure_analysis.png
    ├── 05_monthly_charges.png
    ├── 06_contract_churn.png
    ├── 07_payment_method.png
    ├── 08_correlation_heatmap.png
    ├── 09_confusion_matrices.png
    ├── 10_roc_curves.png
    ├── 11_feature_importance.png
    └── 12_executive_dashboard.png
```

## 🛠️ Tools & Technologies

| Tool | Purpose |
|------|---------|
| **Python 3.x** | Primary programming language |
| **Pandas & NumPy** | Data manipulation & computation |
| **Matplotlib & Seaborn** | Data visualization |
| **Scikit-learn** | Machine Learning models & evaluation |

## 📊 Key Findings

| Metric | Value |
|--------|-------|
| Overall Churn Rate | ~40% |
| Highest Churn Segment | Month-to-month contracts (~49.9%) |
| Internet Service Impact | Fiber optic users churn at 50.6% |
| Tenure Impact | Churned customers avg 25.2 months vs 30.7 months retained |
| Monthly Charges | Churned: $71.70 avg vs Retained: $63.07 avg |

## 📈 Visualizations

### Churn Distribution
![Churn Distribution](visualizations/01_churn_distribution.png)

### Demographics Analysis
![Demographics](visualizations/02_demographics_churn.png)

### Service Features Impact
![Services](visualizations/03_services_churn.png)

### Tenure Analysis
![Tenure](visualizations/04_tenure_analysis.png)

### Monthly Charges
![Charges](visualizations/05_monthly_charges.png)

### Contract Type Impact
![Contract](visualizations/06_contract_churn.png)

### Executive Dashboard
![Dashboard](visualizations/12_executive_dashboard.png)

## 🤖 Model Performance

| Model | Accuracy | AUC-ROC |
|-------|----------|---------|
| Logistic Regression | 63.5% | 0.679 |
| Random Forest | 63.9% | 0.677 |

### ROC Curves
![ROC](visualizations/10_roc_curves.png)

### Feature Importance
![Features](visualizations/11_feature_importance.png)

## 💡 Business Recommendations

1. **Contract Migration** — Offer incentives for month-to-month customers to switch to annual/biennial contracts
2. **Fiber Optic Improvement** — Improve service quality or offer competitive pricing for fiber optic plans
3. **Early Engagement** — Implement onboarding programs for new customers (first 6 months)
4. **Service Bundling** — Bundle security & tech support at discounted rates
5. **Payment Optimization** — Encourage automatic payment methods with small discounts
6. **Proactive Intervention** — Use the ML model to identify and engage at-risk customers

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/rajat2005/telecom-churn-analysis.git
cd telecom-churn-analysis

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Run the analysis
python churn_analysis.py
```

## 📝 Report

The detailed project report (1-2 pages) is available as [Telecom_Churn_Analysis_Report.pdf](Telecom_Churn_Analysis_Report.pdf)

---

*Internship Project | Data Analyst Domain | 2026*
