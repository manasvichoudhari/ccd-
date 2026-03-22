# -------------------------------------------------
# Import Required Libraries
# -------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler

# -------------------------------------------------
# 1. Load the Dataset (College Student Data)
# -------------------------------------------------

data = {
    "Student_Name": ["Aman","Riya","Rahul","Neha","Arjun","Priya","Karan","Sneha"],
    "Department": ["CSE","IT","CSE","ECE","IT","CSE","ECE","IT"],
    "Attendance": [85, 90, 78, 92, np.nan, 88, 76, 95],
    "Marks": [78, 85, 72, 88, 90, 80, 70, 92],
    "Study_Hours": [3, 4, 2, 5, 4, 3, 2, 5]
}

df = pd.DataFrame(data)

print("------------ Original Dataset ------------")
print(df)

# -------------------------------------------------
# 2. Handle Missing Values
# -------------------------------------------------

print("\nMissing Values in Dataset:")
print(df.isnull().sum())

# Fill missing attendance with mean
df["Attendance"].fillna(df["Attendance"].mean(), inplace=True)

print("\nDataset after handling missing values:")
print(df)

# -------------------------------------------------
# 3. Encoding Categorical Data
# -------------------------------------------------

encoder = LabelEncoder()

df["Student_Name"] = encoder.fit_transform(df["Student_Name"])
df["Department"] = encoder.fit_transform(df["Department"])

print("\nDataset after Encoding Categorical Data:")
print(df)

# -------------------------------------------------
# 4. Normalization
# -------------------------------------------------

scaler = MinMaxScaler()

numeric_columns = ["Attendance","Marks","Study_Hours"]

df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

print("\nDataset after Normalization:")
print(df)

# -------------------------------------------------
# 5. Visualization
# -------------------------------------------------

# Histogram
print("\nDisplaying Histogram...")
df.hist(figsize=(8,6))
plt.suptitle("Histogram of Student Dataset")
plt.show()

# Scatter Plot
print("Displaying Scatter Plot...")
plt.scatter(df["Attendance"], df["Marks"])
plt.xlabel("Attendance")
plt.ylabel("Marks")
plt.title("Attendance vs Marks")
plt.show()

# Correlation Heatmap
print("Displaying Correlation Heatmap...")

plt.figure(figsize=(4,3))   # smaller figure size

sns.heatmap(df.corr(), 
            annot=True, 
            cmap="coolwarm",
            annot_kws={"size":8})   # smaller text

plt.title("Correlation Heatmap", fontsize=10)

plt.show()