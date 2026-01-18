import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# --- 1. SETUP PATHS ---
# This ensures files load and save in the 'model' folder, no matter where you run the command from.
current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'train.csv')
model_save_path = os.path.join(current_dir, 'house_price_model.pkl')

# --- 2. LOAD DATA ---
try:
    df = pd.read_csv(csv_path)
    print(f"Success: Loaded data from {csv_path}")
except FileNotFoundError:
    print(f"Error: Could not find train.csv at {csv_path}")
    print("Please make sure 'train.csv' is inside the 'model' folder.")
    exit()

# --- 3. FEATURE SELECTION ---
selected_features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'YearBuilt']
target = 'SalePrice'
data = df[selected_features + [target]].copy()

# --- 4. PREPROCESSING ---
data = data.fillna(data.median())

X = data[selected_features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. TRAIN MODEL ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- 6. EVALUATE ---
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model Performance:")
print(f"RMSE: {rmse}")
print(f"R² Score: {r2}")

# --- 7. SAVE MODEL ---
joblib.dump(model, model_save_path)
print(f"Success! Model saved to: {model_save_path}")