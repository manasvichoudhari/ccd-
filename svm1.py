# SVM - Binary Classification and Decision Boundary

# Step 1: Import libraries
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import numpy as np

# Step 2: Load dataset
iris = datasets.load_iris()

# Take only first 2 classes for binary classification
X = iris.data[:, :2]   # take only 2 features for plotting
y = iris.target

# Filter only class 0 and 1
X = X[y != 2]
y = y[y != 2]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Create SVM model
model = SVC(kernel='linear')

# Step 5: Train model
model.fit(X_train, y_train)

# Step 6: Plot decision boundary
def plot_decision_boundary(X, y, model):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("SVM Decision Boundary")
    plt.show()

# Step 7: Call function
plot_decision_boundary(X, y, model)