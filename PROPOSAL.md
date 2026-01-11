### Project Title
Predicting Automobile Insurance Claim Costs: A Comparison of Classical Actuarial and Machine Learning Models


### Project Description
The objective of this project is to build and compare different statistical and machine learning models to predict automobile insurance claim costs. In non-life insurance, accurately estimating the expected cost of claims is essential for pricing, reserving, and risk management. Traditionally, actuaries rely on Generalized Linear Models (GLMs), especially with Gamma distributions, to model claim severity. However, with the growing availability of large datasets and increased computational power, machine learning models such as Random Forests and Gradient Boosting are becoming increasingly popular.
This project aims to evaluate whether these modern machine learning approaches can outperform traditional actuarial models when predicting the monetary amount of insurance claims. The main output will be a comparative analysis of predictive accuracy, model behavior, and feature importance across different modeling techniques. If possible, there will also be an interactive page that will allow users to input information about their car and predict the claim amount.



### Data
The project will use the French Motor Third-Party Liability (MTPL) dataset, publicly available on Kaggle (freMTPL2). This dataset contains detailed information on insurance policies, drivers, vehicles, exposure time, and claims. It consists of two main files:
-A frequency dataset, including variables such as exposure, number of claims, driver age, vehicle power, vehicle age, and population density.
-A severity dataset, containing the monetary amounts of claims for policies that experienced at least one claim.
These two datasets will be merged using a unique policy identifier, allowing us to model claim severity, i.e., the amount paid when a claim occurs. Only policies with at least one observed claim will be used for this part of the analysis.


### Research Question
The central question of this project is:
Can machine learning models outperform traditional actuarial models in predicting the severity of automobile insurance claims?
More specifically, we will compare a classical Gamma Generalized Linear Model (GLM) and Linear Regression with Random Forest and Gradient Boosting models in terms of their ability to predict claim amounts.
