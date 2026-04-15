import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# Title
st.title("Job Prediction using Decision Tree (CART)")

# Load dataset
data = pd.read_csv('job_prediction_dataset.csv')

# Preprocessing
data['Job'] = data['Job'].map({'Yes': 1, 'No': 0})
data['Skills'] = data['Skills'].map({'Yes': 1, 'No': 0})
data['Internship'] = data['Internship'].map({'Yes': 1, 'No': 0})

X = data[['CGPA', 'Skills', 'Internship', 'Communication']]
y = data['Job']

X = pd.get_dummies(X, columns=['Communication'], drop_first=True)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
clf = DecisionTreeClassifier(criterion='gini', random_state=42)
clf.fit(X_train, y_train)

# Prediction
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Show accuracy
st.subheader(f"Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix
st.subheader("Confusion Matrix")
conf_matrix = confusion_matrix(y_test, y_pred)
fig1, ax1 = plt.subplots()
sns.heatmap(conf_matrix, annot=True, fmt='d', ax=ax1)
st.pyplot(fig1)

# Decision Tree
st.subheader("Decision Tree Visualization")
fig2, ax2 = plt.subplots(figsize=(12, 8))
plot_tree(
    clf,
    filled=True,
    feature_names=X.columns,
    class_names=['No', 'Yes'],
    ax=ax2
)
st.pyplot(fig2)

# Feature Importance
st.subheader("Feature Importance")
importance = clf.feature_importances_
features = X.columns

fig3, ax3 = plt.subplots()
ax3.barh(features, importance)
st.pyplot(fig3)

# User Input for Prediction
st.subheader("Try Your Own Input")

cgpa = st.slider("CGPA", 5, 10, 7)
skills = st.selectbox("Skills", ["Yes", "No"])
internship = st.selectbox("Internship", ["Yes", "No"])
communication = st.selectbox("Communication", ["Good", "Avg", "Poor"])

# Convert input
skills = 1 if skills == "Yes" else 0
internship = 1 if internship == "Yes" else 0

input_data = pd.DataFrame({
    'CGPA': [cgpa],
    'Skills': [skills],
    'Internship': [internship],
    'Communication': [communication]
})

input_data = pd.get_dummies(input_data)
input_data = input_data.reindex(columns=X.columns, fill_value=0)

prediction = clf.predict(input_data)

result = "Yes (Selected)" if prediction[0] == 1 else "No (Not Selected)"

st.subheader(f"Prediction: {result}")