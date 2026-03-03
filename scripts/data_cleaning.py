import pandas as pd                                              # import pandas to handle dataset

file_path = "data/processed/chicago_crime_500k.csv"              # load sampled 500K dataset

df = pd.read_csv(file_path)                                      # read dataset into memory

print("Initial shape:", df.shape)                                 # check starting rows and columns

df = df.drop_duplicates()                                         # remove duplicate records

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")          # convert Date to datetime format safely

df = df.dropna(subset=["Date"])                                   # remove rows where Date is invalid

df = df.dropna(subset=["Latitude", "Longitude"])                  # remove rows missing coordinates

df = df[(df["Latitude"] >= 41.5) & (df["Latitude"] <= 42.1)]      # keep valid latitude range

df = df[(df["Longitude"] >= -88.0) & (df["Longitude"] <= -87.4)]  # keep valid longitude range

print("Cleaned shape:", df.shape)                                  # check rows after cleaning

df.to_csv("data/processed/chicago_crime_cleaned.csv", index=False)  # save cleaned dataset

print("Data cleaning completed successfully")