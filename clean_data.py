# ========================================================== 
# 1.Libraries import and Data Loading
# ==========================================================
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
import joblib
import os

# File path
file_path = "C:/Users/HP/Downloads/Education/Data Science/GUvI/projects/Capstone project 3 All Details A to Z/Youtube_monetization_modeler/youtube_ad_revenue_dataset.csv"

# Load data
df = pd.read_csv(file_path)



# ========================================================== 
# 2.Initial EDA
# ==========================================================
print(df.info())
print(df.describe())
print(df.isna().sum())
print(df.columns)

# Find row with highest ad revenue
idx_highest_ad_revenue = df['ad_revenue_usd'].idxmax()
row_highest_ad_revenue = df.loc[idx_highest_ad_revenue]
print(f"The row with the highest 'ad revenue' is:\n{row_highest_ad_revenue}")

# Find row with lowest ad revenue
idx_lowest_ad_revenue = df['ad_revenue_usd'].idxmin()
row_lowest_ad_revenue = df.loc[idx_lowest_ad_revenue]
print(f"The row with the lowest 'ad revenue' is:\n{row_lowest_ad_revenue}")



# ==========================================================
# 3.Data Cleaning and Removing Duplicates
# ==========================================================
for col in df.select_dtypes(include=[np.number]).columns:
    df[col].fillna(df[col].mean(), inplace=True)

df.drop_duplicates(inplace=True)
print(df.info())



# ==========================================================
# 4. Feature Engineering
# ==========================================================
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek

# Derived features
df["engagement_rate"] = (df["likes"] + df["comments"]) / (df["views"])
df["average_watch_time"] = df["watch_time_minutes"] / (df["views"])
df["subscriber_ratio"] = df["views"] / (df["subscribers"])

df.drop(["video_id", "date"], axis=1, inplace=True)



# ==========================================================
# 5. Encode & Split
# ==========================================================
df = pd.get_dummies(df, columns=["category", "device", "country"], drop_first=True, dtype=int)

X = df.drop("ad_revenue_usd", axis=1)
print(X)
y = df["ad_revenue_usd"]
print(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



# ==========================================================
# 6. Models
# ==========================================================
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100,learning_rate=0.1, random_state=42),
    "Decision Tree": DecisionTreeRegressor(random_state=42)
}

results = {}
best_score = -np.inf
best_model = None
best_model_name = None

for name, model in models.items():
    print("=" * 60)
    print(f"Training {name}...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_true = y_test
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    r2_rounded = round(r2, 4)

    results[name] = {"MSE": f"{mse:.2f}", "MAE": f"{mae:.2f}", "R2": f"{r2:.4f}"}
    print(f"{name}: MSE={mse:.2f}, MAE={mae:.2f}, R²={r2:.4f}")

    if r2_rounded > best_score:
        best_score = r2_rounded
        best_model_name = name
        best_model = model



# ==========================================================
# 7. Save Artifacts
# ==========================================================
summary_df = pd.DataFrame(results).T
print("\n========== Summary of Models ==========")
print(summary_df)

# Artifacts directory
ARTIFACTS_DIR = "model_artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, f"{best_model_name}_model.pkl"))
joblib.dump(list(X.columns), os.path.join(ARTIFACTS_DIR, "training_columns.pkl"))
joblib.dump(results, os.path.join(ARTIFACTS_DIR, "results.pkl"))
print(f"Saved best model: {best_model_name}")