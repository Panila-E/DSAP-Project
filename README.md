# Insurance Claim Severity: Model Comparison

## Research Question
Which model best predicts automobile insurance claim severity (ClaimAmount)?
We compare:
- Linear Regression (baseline)
- GLM Gamma (actuarial model)
- Random Forest (tree-based ML)
- Gradient Boosting (tree-based ML)

The goal is to predict the expected cost of claims for policyholders and identify the main risk factors influencing claims. Model performance is evaluated using RMSE and MAE.
An additional work was to create an interactive interface that predicts claims according to inputs from the user.

---

## Setup

1. Create the environment:

conda env create -f environment.yml
conda activate final-project


2. Usage
python main.py

Expected output:
RMSE and MAE for each model
Table comparing all model
Best performing model according to RMSE
- - - - - - - - - - - - - - -
streamlit run pred_models.py

3. Project structure

my-model-comparison/
├── README.md              # This file
├── environment.yml        # Conda environment
├── main.py                # Main script to train and evaluate models
├── src/
│   ├── data_loader.py     # Load and preprocess data
│   ├── models.py          # Model definitions and training
│   └── evaluation.py      # Model evaluation metrics
├── data/
│   └── raw/               # Original data (freq and sev CSVs)
├── results/               # Outputs 
├── pred_model.py          # Second script to predict claims
└── notebooks/             # Exploration / EDA


