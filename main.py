"""
Main script to compare regression models on insurance claim severity.
Includes a barplot for RMSE, MAE, and key risk factors.
"""

from src.data_loader import load_and_split_merged
from src.models import (
    train_linear_regression,
    train_glm_gamma,
    train_random_forest,
    train_gradient_boosting
)
from src.evaluation import evaluate_model
import pandas as pd
import matplotlib.pyplot as plt

def main():
    print("=" * 60)
    print("Insurance Claim Severity: Model Comparison")
    print("=" * 60)

    # 1. Load data
    print("\n1. Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, merged, feature_names = load_and_split_merged()

    print(f"   Train size: {X_train.shape}")
    print(f"   Test size: {X_test.shape}")



    # 2. Train models
    print("\n2. Training models...")
    models = {
        "Linear Regression": train_linear_regression(X_train, y_train),
        "GLM Gamma": train_glm_gamma(X_train, y_train),
        "Random Forest": train_random_forest(X_train, y_train),
        "Gradient Boosting": train_gradient_boosting(X_train, y_train)
    }
    print("   ✓ All models trained")

    # 3. Evaluate models and store results
    print("\n3. Evaluating models...")
    results = []
    for name, model in models.items():
        rmse, mae = evaluate_model(model, X_test, y_test, name, feature_names)
        results.append({"Model": name, "RMSE": rmse, "MAE": mae})

    results_df = pd.DataFrame(results).sort_values(by="RMSE")
    print("\nComparison of all models:")
    print(results_df)

    # 4. Identify best model
    winner = results_df.iloc[0]
    print("\n" + "=" * 60)
    print(f"Best model: {winner['Model']} (RMSE = {winner['RMSE']:.2f}, MAE = {winner['MAE']:.2f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
