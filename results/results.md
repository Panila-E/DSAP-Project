============================================================
Insurance Claim Severity: Model Comparison
============================================================

1. Loading and preprocessing data...
   Train size: (21155, 7)
   Test size: (5289, 7)

2. Training models...
/opt/conda/envs/final-project/lib/python3.11/site-packages/statsmodels/genmod/families/links.py:13: FutureWarning: The log link alias is deprecated. Use Log instead. The log link alias will be removed after the 0.15.0 release.
  warnings.warn(
   ✓ All models trained

3. Evaluating models...

Linear Regression Results:
RMSE: 9431.02
MAE : 2118.50

Key risk factors:
      Feature  Coefficient
1    Exposure  -775.375280
5  BonusMalus   461.296329
2    VehPower   309.220738
3      VehAge   275.701818
4     DrivAge  -196.855324
6     Density  -179.604669
0     ClaimNb    56.256911

GLM Gamma Results:
RMSE: 9413.10
MAE : 2024.86

Key risk factors:
       Feature  Coefficient
x2    Exposure    -0.287958
x6  BonusMalus     0.156937
x3    VehPower     0.104613
x4      VehAge     0.054463
x7     Density    -0.046984
x1     ClaimNb     0.030124
x5     DrivAge     0.000724


Random Forest Results:
RMSE: 20057.22
MAE : 2728.89

Key risk factors:
      Feature  Importance
6     Density    0.292913
3      VehAge    0.247533
2    VehPower    0.191955
1    Exposure    0.137684
4     DrivAge    0.068608
5  BonusMalus    0.049502
0     ClaimNb    0.011805

Gradient Boosting Results:
RMSE: 16112.93
MAE : 2402.69

Key risk factors:
      Feature  Importance
2    VehPower    0.272829
3      VehAge    0.244988
4     DrivAge    0.206683
1    Exposure    0.166497
6     Density    0.094431
0     ClaimNb    0.013902
5  BonusMalus    0.000670


Comparison of all models:
               Model          RMSE          MAE
1          GLM Gamma   9413.102204  2024.858004
0  Linear Regression   9431.021476  2118.496230
3  Gradient Boosting  16112.925800  2402.687422
2      Random Forest  20057.224236  2728.885472

============================================================
Best model: GLM Gamma (RMSE = 9413.10, MAE = 2024.86)