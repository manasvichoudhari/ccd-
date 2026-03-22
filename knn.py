# KNN on Iris Dataset

# Step 1: Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Create KNN model
knn = KNeighborsClassifier(n_neighbors=3)

# Step 5: Train the model
knn.fit(X_train, y_train)

# Step 6: Predict the output
y_pred = knn.predict(X_test)

# Step 7: Print accuracy
print("Accuracy of KNN on Iris dataset:", accuracy_score(y_test, y_pred))