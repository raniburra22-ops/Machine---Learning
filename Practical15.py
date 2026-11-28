import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score

# Load dataset
data = load_iris()

X = data.data
y = data.target

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define classification algorithms
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel='linear')
    ),

    "Gaussian Naive Bayes": GaussianNB(),

    "Neural Network": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(10, 10),
            max_iter=2000,
            random_state=42
        )
    )
}

# Store model performance
results = []

# Train and evaluate each model
for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Store results
    results.append({
        "Algorithm": name,
        "Accuracy": accuracy
    })

# Create comparison table
comparison = pd.DataFrame(results)

# Display results
print("Comparative Analysis of Classification Algorithms")
print("-------------------------------------------------")

print(comparison.to_string(index=False))

# Find the best performing algorithm
best_model = comparison.loc[
    comparison["Accuracy"].idxmax()
]

print("\nBest Performing Algorithm:")
print("Algorithm:", best_model["Algorithm"])
print("Accuracy:", best_model["Accuracy"])