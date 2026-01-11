"""Model definitions and training."""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import statsmodels.api as sm

def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_glm_gamma(X_train, y_train):
    X_train_const = sm.add_constant(X_train)

    model = sm.GLM(
        y_train,
        X_train_const,
        family=sm.families.Gamma(sm.families.links.log())
    )
    results = model.fit()

    return results


def train_random_forest(X_train, y_train, random_state=42):
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    return model


def train_gradient_boosting(X_train, y_train, random_state=42):
    model = GradientBoostingRegressor(
        n_estimators=100,
        random_state=random_state
    )
    model.fit(X_train, y_train)

    return model