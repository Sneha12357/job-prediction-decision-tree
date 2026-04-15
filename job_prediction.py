import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv('job_prediction_dataset.csv')

# Check dataset size
if len(data) < 100:
    print("Dataset must contain at least 100 records")
    exit()

# Convert target variable
data['Job'] = data['Job'].map({'Yes': 1, 'No': 0})

# Convert binary columns
data['Skills'] = data['Skills'].map({'Yes': 1, 'No': 0})
data['Internship'] = data['Internship'].map({'Yes': 1, 'No': 0})

# Features and target
X = data[['CGPA', 'Skills', 'Internship', 'Communication']]
y = data['Job']

# One-hot encoding
X = pd.get_dummies(X, columns=['Communication'], drop_first=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model (CART)
clf = DecisionTreeClassifier(criterion='gini', random_state=42)
clf.fit(X_train, y_train)

# Prediction
y_pred = clf.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')

# Show predictions
print("Sample Predictions:", y_pred[:10])

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Accuracy Plot
plt.bar(['Accuracy'], [accuracy])
plt.ylim(0, 1)
plt.title('Model Accuracy')
plt.show()

# Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(
    clf,
    filled=True,
    feature_names=X.columns,
    class_names=['No', 'Yes'],
    rounded=True
)
plt.title('Decision Tree')
plt.show()

# Feature Importance
importance = clf.feature_importances_
features = X.columns

plt.barh(features, importance)
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.show()