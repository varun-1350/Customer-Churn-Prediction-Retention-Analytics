# ChurnIQ — Customer Churn Intelligence & Retention Analytics

An end-to-end data science project that transforms customer data into actionable churn predictions, customer risk insights, revenue exposure estimates and prioritized retention campaigns.

ChurnIQ combines exploratory analytics, statistical testing, machine learning, explainable AI and campaign simulation to support data-driven customer retention decisions.

## Project Overview

Customer churn directly affects recurring revenue and long-term customer relationships. ChurnIQ analyzes customer behaviour, identifies customers with a higher likelihood of leaving, estimates potential monthly revenue exposure and prioritizes customers for retention campaigns.

The platform uses two telecom datasets to examine how churn patterns and predictive performance vary across different customer populations.

## Key Features

### 1. Customer Analytics
- Dataset quality audits and preprocessing.
- Exploratory data analysis and churn segmentation.
- Categorical and numerical churn analysis.
- Statistical significance testing.
- Customer behaviour and revenue analysis.

### 2. Predictive Churn Intelligence
- Logistic Regression.
- Decision Tree.
- Random Forest.
- XGBoost.
- Stratified cross-validation.
- ROC-AUC, PR-AUC, precision, recall and F1 evaluation.
- Cross-validation-based threshold optimization.

### 3. Explainable AI
- SHAP global feature importance.
- SHAP summary and local explanations.
- Identification of important churn-associated features.

### 4. Retention Intelligence
- Customer-level churn probability scoring.
- Critical, High, Moderate and Low risk classification.
- Estimated monthly revenue exposure.
- Prioritized customer attention lists.

### 5. Campaign Prioritization
- Configurable campaign contact capacity.
- Ranking by estimated monthly revenue exposure.
- Three campaign priority tiers.
- Data-quality review records.

### 6. Retention Campaign Simulation
- Conservative, Base and Optimistic scenarios.
- Configurable contact and offer costs.
- Estimated retained monthly revenue.
- Simulated net benefit, ROI and break-even retention success rate.

### 7. Interactive Dashboard
- IBM Telco and Cell2Cell dataset selection.
- Customer and churn KPIs.
- Risk and campaign visualizations.
- Scenario comparison charts.
- Aggregated campaign tier summary showing priority distribution.

## Datasets

| Dataset | Records | Features | Churn Rate |
|---|---:|---:|---:|
| IBM Telco Customer Churn | 7,043 | 21 | 26.54% |
| Cell2Cell | 50,891 | 57 | 28.77% |

Sources:
- IBM Telco: https://github.com/IBM/telco-customer-churn-on-icp4d
- Cell2Cell: https://empulse.readthedocs.io/en/stable/guide/datasets/cell2cell.html

Dataset attribution and redistribution permissions should be checked before publishing any raw data.

## Model Evaluation

The following are observed held-out test results from the initial model evaluation.

| Dataset | Model | ROC-AUC | PR-AUC |
|---|---|---:|---:|
| IBM Telco | Logistic Regression | 0.8415 | 0.6325 |
| IBM Telco | Random Forest | 0.8417 | 0.6503 |
| IBM Telco | XGBoost | 0.8422 | 0.6537 |
| Cell2Cell | Random Forest | 0.6723 | 0.4483 |
| Cell2Cell | XGBoost | 0.6851 | 0.4676 |

Threshold optimization was performed using out-of-fold predictions from the training data, with F2 score as the selection objective.

Threshold selection increased recall but also affected precision. Therefore, threshold choice should be considered alongside campaign capacity and business costs.

## Retention Intelligence Results

The batch scoring pipeline successfully processed:

- 7,043 IBM Telco customer records.
- 50,891 Cell2Cell customer records.

Estimated monthly revenue exposure is calculated using customer-level churn probability and monthly revenue. It is a model-based exposure estimate, not confirmed revenue loss.

## Campaign Prioritization

A configurable campaign capacity of 1,000 customers was applied to each dataset.

| Metric | IBM Telco | Cell2Cell |
|---|---:|---:|
| Customers selected | 1,000 | 1,000 |
| Estimated exposure captured | 36.12% | 10.03% |
| Records requiring review | 0 | 3 |

Customers were ranked using estimated monthly revenue exposure.

## Campaign Simulation

Three hypothetical campaign scenarios were evaluated:

- Conservative: 5% retention success.
- Base: 10% retention success.
- Optimistic: 15% retention success.

The simulation uses assumed contact and offer costs. Its ROI and net benefit figures are hypothetical and should not be interpreted as actual campaign performance.

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly and Plotly.js
- Scikit-learn
- XGBoost
- SHAP
- SciPy
- HTML, CSS and JavaScript
- Git

## Project Structure

```text
ChurnIQ/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data/
│   ├── analysis/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── explainability/
├── scripts/
├── dashboard/
│   ├── assets/
│   ├── data/
│   └── index.html
├── models/
├── reports/
│   ├── figures/
│   ├── stage4/
│   ├── stage5/
│   ├── stage6/
│   ├── stage7/
│   └── stage8/
├── tests/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Local Setup

Clone the repository and enter the project directory.

```bash
git clone YOUR_REPOSITORY_URL
cd ChurnIQ
```

Create and activate a virtual environment.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download or place the datasets in the expected raw-data directory, following their respective source instructions.

Run the data preparation and analysis modules in the order documented in the project.

## Launch the Dashboard

After generating the dashboard JSON files:

```powershell
python scripts/export_dashboard_data.py
```

Start the local server:

```powershell
python -m http.server 8000 --directory dashboard
```

Open:

http://localhost:8000

Plotly.js is loaded through a CDN, so an internet connection is required for the dashboard charts.

## Important Limitations

- Churn predictions represent estimated probabilities, not certainty.
- Associations identified by statistical testing and SHAP do not establish causation.
- Thresholds optimized for F2 may generate more alerts than a retention team can act upon.
- Revenue exposure is an estimate based on monthly revenue and predicted churn probability.
- Campaign ROI depends on hypothetical retention and cost assumptions until real campaign outcomes are available.
- Dataset currency units are retained; no INR conversion is assumed.
- Customer-level predictions and identifiers should not be published without appropriate privacy and data-sharing checks.

## Future Enhancements

- Customer lifetime value estimation.
- Cost-sensitive campaign optimization.
- Offer recommendation and uplift modelling.
- Probability calibration and monitoring.
- Automated model comparison and retraining.
- Interactive campaign filters and downloadable reports.
- Model drift and data-quality monitoring.

## Project Objective

ChurnIQ demonstrates an end-to-end data science workflow that connects customer analytics and predictive modelling with explainability and business-oriented retention decision support.

**Disclaimer:** This is an analytical and decision-support project. Its simulated campaign outcomes are not evidence of real-world retention effectiveness.
