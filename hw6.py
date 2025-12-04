import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, accuracy_score
from sklearn.linear_model import Ridge, Lasso, ElasticNet


# loading dataset
df = pd.read_csv("nba_players.csv")
print(df.columns)

# input/output columns
X = df[['player_height']]
y = df['pts'] # prediction correlation of height -> pts

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

train_score_lin = model.score(X_train, y_train)
test_score_lin = model.score(X_test, y_test)

print("Linear Regression")
print("Train R^2:", train_score_lin)
print("Test R^2:", test_score_lin)
print()


# Ridge Regression
ridgeReg = Ridge(alpha=10)
ridgeReg.fit(X_train, y_train)

train_score_ridge = ridgeReg.score(X_train, y_train)
test_score_ridge = ridgeReg.score(X_test, y_test)

print(" Ridge Regression")
print("Train R^2:", train_score_ridge)
print("Test R^2:", test_score_ridge)
print()


# Lasso Regression
lassoReg = Lasso(alpha=10)
lassoReg.fit(X_train, y_train)

train_score_lasso = lassoReg.score(X_train, y_train)
test_score_lasso = lassoReg.score(X_test, y_test)

print("LASSO Regression")
print("Train R^2:", train_score_lasso)
print("Test R^2:", test_score_lasso)
print()


# Elastic Net Regression
elasticNetReg = ElasticNet(alpha=10, l1_ratio=0.5)
elasticNetReg.fit(X_train, y_train)

train_score_en = elasticNetReg.score(X_train, y_train)
test_score_en = elasticNetReg.score(X_test, y_test)

print("Elastic Net")
print("Train R^2:", train_score_en)
print("Test R^2:", test_score_en)
print()





