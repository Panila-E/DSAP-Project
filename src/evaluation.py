import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import statsmodels.api as sm


def evaluate_model(model, X_test, y_test, model_name, feature_names):
    """
    Evaluate regression model using RMSE and MAE, 
    and display key risk factors influencing the claim cost.
    
    Parameters:
    - model: trained model (sklearn or statsmodels)
    - X_test: test features (numpy array or DataFrame)
    - y_test: test target
    - model_name: string, name of the model
    - feature_names: list of feature names (columns of X)
    """

    
    if "glm" in model_name.lower():
        X_test = sm.add_constant(X_test, has_constant="add")

    y_pred = model.predict(X_test)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\n{model_name} Results:")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE : {mae:.2f}")

    # Feature importance / coefficients
    print("\nKey risk factors:")

    if model_name.lower() in ['random forest', 'gradient boosting']:
        # sklearn tree-based models
        importances = model.feature_importances_
        df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)
        print(df.head(10))  # top 10


    elif model_name.lower() in ['linear regression']:
        coefs = model.coef_
        df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': coefs
        }).sort_values(by='Coefficient', key=abs, ascending=False)
        print(df.head(10))


    elif model_name.lower() in ['glm gamma', 'glm']:
    # statsmodels GLM
        coefs = model.params[1:]  # skip intercept
        df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': coefs
        }).sort_values(by='Coefficient', key=abs, ascending=False)
        print(df.head(10))



    else:
        print("Feature importance not implemented for this model type.")

    return rmse, mae
