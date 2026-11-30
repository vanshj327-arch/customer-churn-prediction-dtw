# Customer Churn Prediction Using XGBoost and Dynamic Time Warping

## Project Overview

This project investigates customer churn prediction using machine learning techniques and behavioural transaction features. It compares conventional machine learning models with an enhanced XGBoost model incorporating Dynamic Time Warping (DTW) features.

The objective is to classify customers into three categories based on their future purchasing activity:

- **Active:** At least two orders in the following 90-day period.
- **At-risk:** Exactly one order in the following 90-day period.
- **Inactive:** No orders in the following 90-day period.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Dynamic Time Warping (DTW)
- Matplotlib and Plotly
- Streamlit
- Jupyter Notebook

## Project Structure

```text
customer_churn_project/
├── app.py
├── requirements.txt
├── data/
├── models/
├── results/
├── src/
│   ├── 01_dataset_inspection.py
│   ├── 02_preprocess.py
│   ├── 03_labels_features.py
│   ├── 04_dtw_features.py
│   ├── 05_models.py
│   └── 06_robustness.py
└── README.md
```

## Models Evaluated

1. Majority Class Baseline
2. Logistic Regression
3. Random Forest
4. XGBoost
5. XGBoost with DTW behavioural features

## Main Results

| Model | Test Macro-F1 |
|---|---:|
| Logistic Regression | 0.5538 |
| XGBoost | 0.5468 |
| XGBoost + DTW | 0.5443 |
| Random Forest | 0.5073 |
| Majority Class | 0.2406 |

The results show that Logistic Regression achieved the highest test Macro-F1 in the reported comparison. DTW features did not produce a consistent improvement over conventional XGBoost in the baseline experiment.

## Streamlit Dashboard

The project includes an interactive dashboard with five sections:

- Overview
- Model Performance
- DTW Analysis
- Customer Insights
- Project Methodology

## How to Run the Project

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually `http://localhost:8501`.

## Project Outputs

The `models/` folder contains saved trained model files.

The `results/` folder contains model comparison results, robustness experiments, feature importance outputs, prediction results and visualisations.

## Limitations

- DTW did not consistently improve overall test Macro-F1 in the baseline experiment.
- Performance varies across customer classes.
- The current Streamlit application presents saved experimental results and does not provide live predictions for new customers.

## Conclusion

This project demonstrates an experimental comparison of machine learning models for customer inactivity prediction and investigates the contribution of DTW-based behavioural features.
