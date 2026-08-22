"""
Generates a realistic synthetic house price dataset.
Note: Kaggle.com is not reachable from this sandboxed environment, so we
generate a dataset with realistic feature relationships and noise instead.
Replace Dataset/house_data.csv with an actual Kaggle dataset
(e.g. Bengaluru House Price Data / USA Housing Dataset) for the real submission.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

locations = ['Downtown', 'Suburb_A', 'Suburb_B', 'Rural', 'City_Center']
location_price_multiplier = {'Downtown': 1.6, 'City_Center': 1.4, 'Suburb_A': 1.1,
                              'Suburb_B': 1.0, 'Rural': 0.7}

furnishing_options = ['Furnished', 'Semi-Furnished', 'Unfurnished']
furnishing_bonus = {'Furnished': 15000, 'Semi-Furnished': 7000, 'Unfurnished': 0}

data = {
    'area_sqft': np.random.randint(500, 5000, n),
    'bedrooms': np.random.randint(1, 6, n),
    'bathrooms': np.random.randint(1, 5, n),
    'stories': np.random.randint(1, 4, n),
    'year_built': np.random.randint(1975, 2025, n),
    'location': np.random.choice(locations, n),
    'furnishing_status': np.random.choice(furnishing_options, n),
    'has_parking': np.random.choice([0, 1], n, p=[0.35, 0.65]),
    'has_garden': np.random.choice([0, 1], n, p=[0.6, 0.4]),
    'near_school': np.random.choice([0, 1], n, p=[0.5, 0.5]),
    'main_road_access': np.random.choice([0, 1], n, p=[0.2, 0.8]),
}

df = pd.DataFrame(data)
df['house_age'] = 2026 - df['year_built']

base_price_per_sqft = 120  # base currency unit per sqft

price = (
    df['area_sqft'] * base_price_per_sqft
    + df['bedrooms'] * 25000
    + df['bathrooms'] * 18000
    + df['stories'] * 12000
    - df['house_age'] * 800
    + df['has_parking'] * 20000
    + df['has_garden'] * 15000
    + df['near_school'] * 10000
    + df['main_road_access'] * 12000
)

price = price * df['location'].map(location_price_multiplier)
price = price + df['furnishing_status'].map(furnishing_bonus)

# add realistic noise
noise = np.random.normal(0, 25000, n)
price = price + noise

# floor negative values, round to nearest 1000
price = price.clip(lower=50000)
df['price'] = price.round(-3)

# introduce some missing values to make preprocessing meaningful
for col in ['bathrooms', 'has_garden', 'near_school']:
    mask = np.random.rand(n) < 0.03
    df.loc[mask, col] = np.nan

# introduce a few duplicate rows
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)

# introduce a few extreme outliers in price
outlier_idx = np.random.choice(df.index, 5, replace=False)
df.loc[outlier_idx, 'price'] = df.loc[outlier_idx, 'price'] * 8

df.to_csv('/home/claude/HousePricePrediction/Dataset/house_data.csv', index=False)
print("Dataset created:", df.shape)
print(df.head())
print(df.isnull().sum())
