import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("house_prices.csv").dropna()
y = df["Price"]

# Simple Linear Regression
X = df[["Area_sqft"]]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
simple = LinearRegression()
simple.fit(X_train, y_train)
pred = simple.predict(X_test)

print("SIMPLE LINEAR REGRESSION")
print("MAE:", round(mean_absolute_error(y_test, pred), 2))
print("MSE:", round(mean_squared_error(y_test, pred), 2))
print("R2:", round(r2_score(y_test, pred), 4))
print("Area coefficient:", round(simple.coef_[0], 2))
print("Interpretation: predicted price change for one extra square foot.")

plt.scatter(X_test["Area_sqft"], y_test, label="Actual")
idx = X_test["Area_sqft"].argsort()
plt.plot(X_test["Area_sqft"].iloc[idx], pred[idx], color="red", label="Regression line")
plt.xlabel("Area (sq.ft)"); plt.ylabel("Price"); plt.title("Simple Linear Regression")
plt.legend(); plt.tight_layout(); plt.savefig("simple_regression.png"); plt.close()

# Multiple Linear Regression
features = ["Area_sqft", "Bedrooms", "Age_years"]
X = df[features]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
multiple = LinearRegression()
multiple.fit(X_train, y_train)
pred = multiple.predict(X_test)

print("\\nMULTIPLE LINEAR REGRESSION")
print("MAE:", round(mean_absolute_error(y_test, pred), 2))
print("MSE:", round(mean_squared_error(y_test, pred), 2))
print("R2:", round(r2_score(y_test, pred), 4))
print("Coefficients:", dict(zip(features, multiple.coef_.round(2))))
print("Interpretation: each coefficient is the predicted price change for a one-unit feature increase, keeping other features constant.")

plt.scatter(y_test, pred)
plt.xlabel("Actual Price"); plt.ylabel("Predicted Price")
plt.title("Multiple Linear Regression")
plt.tight_layout(); plt.savefig("multiple_regression.png"); plt.close()
print("\\nGraphs saved successfully.")
