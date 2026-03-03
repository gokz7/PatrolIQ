import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load final dataset
file_path = "data/processed/chicago_crime_final.csv"
df = pd.read_csv(file_path)

# Select geographic features
geo_features = df[["Latitude", "Longitude"]]

# Initialize scaler
scaler = StandardScaler()

# Fit and transform
scaled_geo = scaler.fit_transform(geo_features)

# Create new columns
df["Latitude_Scaled"] = scaled_geo[:, 0]
df["Longitude_Scaled"] = scaled_geo[:, 1]

print("Shape after scaling:", df.shape)

# Save updated dataset
df.to_csv("data/processed/chicago_crime_scaled.csv", index=False)

print("Geographic normalization completed successfully")