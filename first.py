# import numpy as np

# # create array
# arr = np.array([10, 20, 30, 40, 50])

# print("Array:", arr)

# # basic operations
# print("Sum:", np.sum(arr))
# print("Mean:", np.mean(arr))
# print("Maximum:", np.max(arr))
# print("Minimum:", np.min(arr))
# import pandas as pd

# data = {
#     "Name": ["Aman", "Riya", "Rahul"],
#     "Age": [20, 21, 19],
#     "Marks": [85, 90, 88]
# }

# df = pd.DataFrame(data)

# print("Student Data")
# print(df)

# print("\nAverage Marks:", df["Marks"].mean())
# import matplotlib.pyplot as plt

# x = [1, 2, 3, 4, 5]
# y = [10, 20, 25, 30, 40]

# plt.plot(x, y, marker='o')
# plt.title("Simple Line Graph")
# plt.xlabel("X Values")
# plt.ylabel("Y Values")

# plt.show()
from sklearn.linear_model import LinearRegression
import numpy as np

# training data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

model = LinearRegression()

model.fit(X, y)

# prediction
prediction = model.predict([[6]])

print("Prediction for 6:", prediction)