import pandas as pd                                  # pandas is used to work with CSV files

input_file = "data/raw/chicago_crime_raw.csv"        # path of the big original dataset

output_file = "data/processed/chicago_crime_500k.csv"  # path to save final 500K dataset

chunks = pd.read_csv(                                # read the big CSV file safely
    input_file,                                     # input file path
    chunksize=500_000,                              # read 500,000 rows at a time
    low_memory=False                                # avoid datatype warnings
)

recent_data = []                                    # empty list to store filtered chunks

for chunk in chunks:                                # loop through each chunk
    chunk["Date"] = pd.to_datetime(                                  # convert Date column to datetime
    chunk["Date"],                                               # select Date column
    format="%m/%d/%Y %I:%M:%S %p",                               # tell pandas exact date format
    errors="coerce"                                              # invalid dates become NaT safely
)

    chunk = chunk[                                  # filter recent crimes
        chunk["Date"].dt.year >= 2019               # keep only 2019 and later
    ]

    recent_data.append(chunk)                       # store cleaned chunk

df = pd.concat(recent_data)                         # combine all chunks into one DataFrame

df = df.sample(                                     # randomly select rows
    n=500_000,                                      # take exactly 500,000 rows
    random_state=42                                 # keep result consistent
)

df.to_csv(                                          # save the final dataset
    output_file,                                    # output file path
    index=False                                     # do not save index column
)

print("✅ Dataset ready:", df.shape)                 # confirmation message

