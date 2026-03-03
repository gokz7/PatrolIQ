import pandas as pd                                         # I am importing pandas because I need to load and modify the dataset

from sklearn.preprocessing import LabelEncoder              # I am importing LabelEncoder to convert text categories into numbers


file_path = "data/processed/chicago_crime_scaled.csv"      # I am loading the dataset that already has scaled geographic features

df = pd.read_csv(file_path)                                 # I am reading the dataset into memory so I can work with it


le_primary = LabelEncoder()                                 # I am creating a LabelEncoder object for crime type encoding

le_location = LabelEncoder()                                # I am creating another LabelEncoder for location description encoding


df["Primary_Type_Encoded"] = le_primary.fit_transform(df["Primary Type"])  
# Here I am converting the Primary Type column (which is text like THEFT, BATTERY)
# into numeric labels so machine learning models can use it


df["Location_Description_Encoded"] = le_location.fit_transform(df["Location Description"])  
# Here I am converting the Location Description column into numbers
# because clustering and PCA require numeric input


print("Shape after encoding:", df.shape)                    # I am printing the dataset shape to confirm new columns were added


df.to_csv("data/processed/chicago_crime_encoded.csv", index=False)  
# I am saving the updated dataset so this becomes the final engineered dataset


print("Categorical encoding completed successfully")        # This confirms encoding step is finished

#“I encoded categorical features like Primary Type and Location Description using LabelEncoder 
# so that clustering and PCA algorithms can process them as numeric values