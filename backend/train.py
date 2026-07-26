import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
from xgboost import XGBRegressor

# dataset
data_path = "/Users/ajithreddychittireddy/AJITH REDDY/MINI-PROJECTS/Mini_Project(3.1)/CROP/data/data_set_final.csv"
df = pd.read_csv(data_path)

# Target column
target = "Yield_tonnes_per_acre"

# Features (exclude target)
X = df.drop(columns=[target])
y = df[target]

# Encode categorical columns
label_encoders = {}
for col in X.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define models
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
}

results = {}
best_model_name = None
best_score = -np.inf
best_model = None

# Train & evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {"RMSE": rmse, "R2": r2}
    
    print(f"\nModel: {name}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R² Score: {r2:.2f}")
    
    # Select best model based on R²
    if r2 > best_score:
        best_score = r2
        best_model = model
        best_model_name = name

os.makedirs("models", exist_ok=True)

# Save model, encoder, and model name
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(best_model_name, "models/best_model_name.pkl")
joblib.dump(label_encoders, "models/encoder.pkl")



print("\n✅ Training complete!")
print(f"Best Model: {best_model_name} with R² = {best_score:.2f}")
print("Model and encoders saved in 'models/' folder.")
