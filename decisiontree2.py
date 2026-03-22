# Check Overfitting by Varying Depth in Decision Tree

# Step 1: Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 2: Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Try different depths
depths = range(1, 11)
train_acc = []
test_acc = []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d)
    model.fit(X_train, y_train)
    
    # Training accuracy
    y_train_pred = model.predict(X_train)
    train_acc.append(accuracy_score(y_train, y_train_pred))
    
    # Testing accuracy
    y_test_pred = model.predict(X_test)
    test_acc.append(accuracy_score(y_test, y_test_pred))

    print("Depth =", d, "Train Acc =", train_acc[-1], "Test Acc =", test_acc[-1])

# Step 5: Plot graph
plt.plot(depths, train_acc, marker='o', label='Training Accuracy')
plt.plot(depths, test_acc, marker='o', label='Testing Accuracy')
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting Analysis (Decision Tree)")
plt.legend()
plt.show()