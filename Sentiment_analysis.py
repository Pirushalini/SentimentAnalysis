import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Create dataset
data = {
    "text": [
        "I love this product",
        "This is amazing",
        "Very good experience",
        "I am happy",
        "Excellent service",
        "I hate this",
        "Very bad product",
        "Worst experience",
        "I am disappointed",
        "Terrible service"
    ],
    "sentiment": [
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative"
    ]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# Step 2: Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])

y = df["sentiment"]

# Step 3: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 5: Predict
y_pred = model.predict(X_test)

# Step 6: Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Step 7: Confusion matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.show()

# Step 8: Test custom sentence
test_text = ["I love this service"]
test_vector = vectorizer.transform(test_text)

prediction = model.predict(test_vector)

print("\nTest sentence:", test_text)
print("Prediction:", prediction)
