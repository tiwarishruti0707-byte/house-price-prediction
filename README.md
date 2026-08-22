# House Price Prediction System



Predicts house prices from area, location, number of rooms, property age, and amenities using
a machine learning regression model (XGBoost, selected after comparing against Linear
Regression and Random Forest).

## Folder Structure
```
HousePricePrediction/
│
├── Dataset/
│   └── Bengaluru_House_Data.csv              # Training data
├── Notebook/
│   ├── house_price_analysis.ipynb  # Full pipeline: EDA -> preprocessing -> modeling -> evaluation
│   └── plots/                      # Saved EDA/evaluation charts
├── Model/
│   ├── best_model.pkl              # Trained XGBoost model
│   ├── scaler.pkl                  # StandardScaler (used only if best model is Linear Regression)
│   ├── location_encoder.pkl        # LabelEncoder for the location feature
│   └── metadata.pkl                # Feature list, best model name, location categories
├── Streamlit_App/
│   └── app.py                      # Deployment app
├── Documentation/
│   └── model_comparison.csv        # MAE / MSE / RMSE / R2 for all 3 models
└── README.md
```

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost streamlit joblib
```

## How to Reproduce

1. **Regenerate dataset** (optional — a dataset is already included):
   ```bash
   python generate_dataset.py
   ```
   > Note: This project uses a synthetically generated dataset with realistic price
   > relationships (area, location, amenities, etc.) because Kaggle could not be reached from
   > the build environment. **For your actual submission, download a real dataset** — e.g.
   > "Bengaluru House Price Data" or "USA Housing Dataset" from Kaggle — and place it at
   > `Dataset/house_data.csv` with matching column names, then re-run the notebook/pipeline.

2. **Run the full pipeline** (preprocessing → EDA → feature engineering → modeling → evaluation):
   ```bash
   jupyter notebook Notebook/house_price_analysis.ipynb
   ```
   or run the equivalent script version, `pipeline.py`.

3. **Launch the deployed app**:
   ```bash
   cd Streamlit_App
   streamlit run app.py
   ```
   Open the local URL Streamlit prints (typically `http://localhost:8501`).

## Model Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **XGBoost (best)** | ~25,300 | ~32,400 | **0.983** |
| Random Forest | ~30,500 | ~38,700 | 0.975 |
| Linear Regression | ~105,000 | ~142,400 | 0.666 |

XGBoost was selected as the final deployed model due to the highest R² and lowest error.

## Features Used
`area_sqft`, `bedrooms`, `bathrooms`, `stories`, `has_parking`, `has_garden`, `near_school`,
`main_road_access`, `house_age`, `total_rooms`, `location_encoded`,
`furnishing_status_Semi-Furnished`, `furnishing_status_Unfurnished`

## Academic Integrity Note
This project was built as a learning scaffold. Before submission, you should:
- Replace the synthetic dataset with a real Kaggle dataset.
- Re-run the full notebook end-to-end and update the report with your actual results/plots.
- Understand and be able to explain every line of code, per the internship's academic
  integrity guidelines.
