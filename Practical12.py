from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Sample text dataset
texts = [
    "I love this movie",
    "This movie is amazing",
    "I enjoyed the film",
    "What a wonderful movie",
    "The movie is excellent",
    "I hate this movie",
    "This movie is boring",
    "The film is terrible",
    "I disliked the movie",
    "This is a bad movie"
]

# Labels: 1 = Positive, 0 = Negative
labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

# Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

y = labels

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Multinomial Naive Bayes model
model = MultinomialNB()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Multinomial Naive Bayes Classification")
print("--------------------------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Predict a new sentence
new_text = ["This movie is amazing"]
new_data = vectorizer.transform(new_text)

prediction = model.predict(new_data)

print("\nNew Text:", new_text[0])
print("Prediction:", "Positive" if prediction[0] == 1 else "Negative")