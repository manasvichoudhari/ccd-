from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Neural Network Model
mlp = MLPClassifier(hidden_layer_sizes=(50,50), max_iter=1000)

# Train
mlp.fit(X_train, y_train)

# Predict
y_pred = mlp.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))