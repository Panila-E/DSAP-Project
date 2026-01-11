import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_split_merged(test_size=0.2, random_state=42):
    freq = pd.read_csv("data/raw/freMTPL2freq.csv")
    sev  = pd.read_csv("data/raw/freMTPL2sev.csv")

    # Keep only rows with observed claim amount
    sev = sev[sev["ClaimAmount"].notna()]

    # Merge datasets
    merged = pd.merge(freq, sev, on="IDpol", how="inner")

    # Target
    y = merged["ClaimAmount"]
    
    X = merged.drop(columns=["ClaimAmount", "IDpol"])
    X = X.select_dtypes(include="number")

    feature_names = X.columns.tolist()

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, merged, feature_names
