# KNN on Handwritten Digits Dataset

# Step 1: Import libraries
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Create model
knn = KNeighborsClassifier(n_neighbors=5)

# Step 5: Train model
knn.fit(X_train, y_train)

# Step 6: Predict
y_pred = knn.predict(X_test)

# Step 7: Accuracy
print("Accuracy of KNN on Digits dataset:", accuracy_score(y_test, y_pred))