import streamlit as st   # I am importing streamlit for UI
import pandas as pd   # I am importing pandas to load dataset
import matplotlib.pyplot as plt   # I am importing matplotlib for visualization

st.title("Temporal Crime Pattern Analysis")   # I am setting page title

@st.cache_data   # I am caching dataset to improve performance
def load_data():
    df = pd.read_csv("data/processed/chicago_crime_temporal_clustered.csv")   # I am loading temporal clustered dataset
    return df

df = load_data()   # I am loading dataset

st.write("Total Records:", len(df))   # I am displaying total records

# ---------------------------------------------------
# Crime by Hour
# ---------------------------------------------------

hour_counts = df["Hour"].value_counts().sort_index()   # I am counting crimes per hour

fig1, ax1 = plt.subplots()   # I am creating figure

ax1.bar(hour_counts.index, hour_counts.values)   # I am plotting hour distribution

ax1.set_xlabel("Hour of Day")   # I am labeling X axis
ax1.set_ylabel("Number of Crimes")   # I am labeling Y axis
ax1.set_title("Crime Distribution by Hour")   # I am setting title

st.pyplot(fig1)   # I am rendering plot


# ---------------------------------------------------
# Crime by Day of Week
# ---------------------------------------------------

day_counts = df["Day_of_Week"].value_counts().sort_index()   # I am counting crimes per weekday

fig2, ax2 = plt.subplots()   # I am creating second figure

ax2.bar(day_counts.index, day_counts.values)   # I am plotting weekday distribution

ax2.set_xlabel("Day of Week")   # I am labeling X axis
ax2.set_ylabel("Number of Crimes")   # I am labeling Y axis
ax2.set_title("Crime Distribution by Day of Week")   # I am setting title

st.pyplot(fig2)   # I am rendering plot


# ---------------------------------------------------
# Weekend vs Weekday
# ---------------------------------------------------

weekend_counts = df["Is_Weekend"].value_counts()   # I am separating weekend vs weekday

fig3, ax3 = plt.subplots()   # I am creating third figure

ax3.bar(["Weekday", "Weekend"], weekend_counts.values)   # I am plotting comparison

ax3.set_ylabel("Number of Crimes")   # I am labeling Y axis
ax3.set_title("Weekend vs Weekday Crime Comparison")   # I am setting title

st.pyplot(fig3)   # I am rendering plot