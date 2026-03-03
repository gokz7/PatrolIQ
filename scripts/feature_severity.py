import pandas as pd

# Load feature dataset
file_path = "data/processed/chicago_crime_features.csv"
df = pd.read_csv(file_path)

# Define severity categories
high_severity = [
    "HOMICIDE",
    "CRIM SEXUAL ASSAULT",
    "KIDNAPPING",
    "ROBBERY"
]

medium_severity = [
    "ASSAULT",
    "BURGLARY",
    "MOTOR VEHICLE THEFT",
    "WEAPONS VIOLATION"
]

def assign_severity(crime_type):
    if crime_type in high_severity:
        return 3
    elif crime_type in medium_severity:
        return 2
    else:
        return 1

df["Crime_Severity_Score"] = df["Primary Type"].apply(assign_severity)

print("New shape after severity:", df.shape)

df.to_csv("data/processed/chicago_crime_final.csv", index=False)

print("Severity feature added successfully")