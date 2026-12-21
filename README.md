# SDG 13: Climate Anomaly Predictor

<img width="1105" height="868" alt="Climate anomaly predictor app screenshot" src="https://github.com/user-attachments/assets/ea4795e4-f83c-4498-bb16-1e6409440fd6" />


## Intro
Supervised ML (regression) predicts temperature anomalies for SDG 13, using open-source NASA data. Supports climate resilience.

## Setup
`pip install -r requirements.txt`
- Notebook: Run `SDG13_ClimatePredictor.ipynb`.
- App: `streamlit run app.py`.

<img width="868" height="616" alt="image" src="https://github.com/user-attachments/assets/7d74dd7a-afd3-4edc-b4be-685f2020a312" />






**Approach and data:**
- **Approach:** Supervised learning (regression for anomaly prediction).
- **Dataset:** Open-source DataHub GISTEMP (NASA; 1880-2025).
- **Tools:** Python, Scikit-learn, Matplotlib.
- **Workflow:** Preprocess → Train → Evaluate → Ethics.

## Evaluation
Model evaluation (train/test split, error metrics) is in `SDG13_ClimatePredictor.ipynb`. Metrics are reported from the notebook run, not estimated here.

## Ethics
Bias: Regional skew. Fairness: Open access for all.

