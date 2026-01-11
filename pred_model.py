import streamlit as st
import numpy as np
from src.models import train_gradient_boosting
from src.data_loader import load_and_split_merged

X_train, X_test, y_train, y_test, scaler, merged, feature_names = load_and_split_merged()
model = train_gradient_boosting(X_train, y_train)

st.title("Claim amount prediction with Gradient Boosting")

st.write("Variables used by the model :")
st.write(feature_names)

# Inputs
ClaimNb     = st.number_input("ClaimNb", min_value=0.0)
Exposure    = st.number_input("Exposure", min_value=0.0, value=1.0)
VehPower    = st.number_input("VehPower", min_value=0.0)
VehAge      = st.number_input("VehAge", min_value=0.0)
DrivAge     = st.number_input("DrivAge", min_value=0.0)
BonusMalus  = st.number_input("BonusMalus", min_value=0.0, value=100.0)
Density     = st.number_input("Density", min_value=0.0)

if st.button("Predict ClaimAmount"):
    X_new = np.array([[ 
        ClaimNb,
        Exposure,
        VehPower,
        VehAge,
        DrivAge,
        BonusMalus,
        Density
    ]])

    X_new_scaled = scaler.transform(X_new)
    pred = model.predict(X_new_scaled)[0]

    st.success(f"Claim amount prediction : {pred:,.2f} €")
