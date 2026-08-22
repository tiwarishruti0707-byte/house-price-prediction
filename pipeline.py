"""
End-to-end House Price Prediction pipeline.
Covers Phase 3 (Preprocessing) -> Phase 7 (Model Evaluation).
Saves plots to Notebook/plots/, best model to Model/, and prints a summary.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = '/home/claude/HousePricePrediction'
PLOTS_DIR = os.path.join(BASE, 'Notebook', 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

# ---------------------------------------------------------------
# PHASE 2/3: Load + Preprocess
# ---------------------------------------------------------------
df = pd.read_csv(os.path.join(BASE, 'Dataset', 'house_data.csv'))
print("Raw shape:", df.shape)

# Remove duplicates
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# Handle missing values
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
num_cols.remove('price')

for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

print("Missing values after cleaning:\n", df.isnull().sum().sum())

# Treat outliers in price using IQR
Q1, Q3 = df['price'].quantile(0.25), df['price'].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
before = len(df)
df = df[(df['price'] >= lower) & (df['price'] <= upper)]
print(f"Removed {before - len(df)} price outliers")

# ---------------------------------------------------------------
# PHASE 4: EDA
# ---------------------------------------------------------------
plt.figure(figsize=(7, 5))
df['price'].hist(bins=40, color='steelblue')
plt.title("Price Distribution")
plt.xlabel("Price")
plt.savefig(f"{PLOTS_DIR}/price_distribution.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(7, 5))
sns.scatterplot(x='area_sqft', y='price', data=df, alpha=0.5)
plt.title("Area vs Price")
plt.savefig(f"{PLOTS_DIR}/area_vs_price.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x='location', y='price', data=df)
plt.xticks(rotation=30)
plt.title("Price by Location")
plt.savefig(f"{PLOTS_DIR}/price_by_location.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(9, 7))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", bbox_inches='tight')
plt.close()

print("EDA plots saved to:", PLOTS_DIR)

# ---------------------------------------------------------------
# PHASE 5: Feature Engineering
# ---------------------------------------------------------------
df['total_rooms'] = df['bedrooms'] + df['bathrooms']

# Encode categorical variables
le_location = LabelEncoder()
df['location_encoded'] = le_location.fit_transform(df['location'])

df = pd.get_dummies(df, columns=['furnishing_status'], drop_first=True)

# Drop columns not needed for modeling
model_df = df.drop(columns=['location', 'year_built'])

feature_cols = [c for c in model_df.columns if c != 'price']
print("\nFinal features used:", feature_cols)

X = model_df[feature_cols]
y = model_df['price']

# ---------------------------------------------------------------
# PHASE 6: Model Building
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42)
rf.fit(X_train, y_train)

xgb = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, random_state=42)
xgb.fit(X_train, y_train)

# ---------------------------------------------------------------
# PHASE 7: Model Evaluation
# ---------------------------------------------------------------
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "MAE": round(mae, 2), "MSE": round(mse, 2),
             "RMSE": round(rmse, 2), "R2": round(r2, 4)}

results = []
results.append(evaluate("Linear Regression", y_test, lr.predict(X_test_scaled)))
results.append(evaluate("Random Forest", y_test, rf.predict(X_test)))
results.append(evaluate("XGBoost", y_test, xgb.predict(X_test)))

results_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

results_df.to_csv(os.path.join(BASE, 'Documentation', 'model_comparison.csv'), index=False)

# Feature importance plot (from XGBoost, typically best performer)
plt.figure(figsize=(8, 6))
importances = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values(ascending=True)
importances.plot(kind='barh', color='seagreen')
plt.title("Feature Importance (XGBoost)")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/feature_importance.png", bbox_inches='tight')
plt.close()

# Actual vs Predicted plot for best model
best_row = results_df.iloc[0]
best_name = best_row['Model']
best_model = {"Linear Regression": lr, "Random Forest": rf, "XGBoost": xgb}[best_name]
best_pred = best_model.predict(X_test_scaled if best_name == "Linear Regression" else X_test)

plt.figure(figsize=(7, 6))
plt.scatter(y_test, best_pred, alpha=0.5, color='darkorange')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs Predicted ({best_name})")
plt.savefig(f"{PLOTS_DIR}/actual_vs_predicted.png", bbox_inches='tight')
plt.close()

print(f"\nBest model: {best_name} (R2={best_row['R2']})")

# ---------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------
joblib.dump(best_model, os.path.join(BASE, 'Model', 'best_model.pkl'))
joblib.dump(scaler, os.path.join(BASE, 'Model', 'scaler.pkl'))
joblib.dump(le_location, os.path.join(BASE, 'Model', 'location_encoder.pkl'))
joblib.dump({"best_model_name": best_name, "feature_cols": feature_cols,
             "locations": list(le_location.classes_)},
            os.path.join(BASE, 'Model', 'metadata.pkl'))

print("\nSaved: Model/best_model.pkl, scaler.pkl, location_encoder.pkl, metadata.pkl")
print("Pipeline complete.")
