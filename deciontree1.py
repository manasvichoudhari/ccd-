# Decision Tree using Online Dataset (URL)

# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Step 2: Load dataset from URL
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)

# Step 3: Features and target
X = df.drop("species", axis=1)
y = df["species"]

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Step 6: Visualize tree
plt.figure(figsize=(10,6))
plot_tree(model, filled=True, feature_names=X.columns, class_names=model.classes_)
plt.title("Decision Tree (Online Dataset)")
plt.show()