import pandas as pd                                              # import pandas to work with dataset

input_file = "data/processed/chicago_crime_cleaned.csv"          # load cleaned dataset

df = pd.read_csv(input_file)                                     # read cleaned dataset

df["Date"] = pd.to_datetime(df["Date"])                          # ensure Date is in datetime format

df["Hour"] = df["Date"].dt.hour                                  # extract hour from Date (0–23)

df["Day_of_Week"] = df["Date"].dt.day_name()                     # extract weekday name

df["Month"] = df["Date"].dt.month                                 # extract month number (1–12)

df["Is_Weekend"] = df["Day_of_Week"].isin(["Saturday", "Sunday"]) # True if Saturday or Sunday

def get_season(month):                                            # function to map month to season
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"

df["Season"] = df["Month"].apply(get_season)                     # apply season mapping

print("New shape:", df.shape)                                     # check number of columns increased

df.to_csv("data/processed/chicago_crime_features.csv",           # save dataset with new features
          index=False)

print("Feature engineering completed successfully")