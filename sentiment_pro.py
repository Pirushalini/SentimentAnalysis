import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ---------- Text Cleaning ----------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)   # remove symbols/numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------- Load Dataset ----------
df = pd.read_csv("dataset.csv")
df["text"] = df["text"].astype(str).apply(clean_text)

X = df["text"]
y = df["sentiment"]

# keep results stable
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ---------- Build Pipeline ----------
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),   # unigrams + bigrams
    ("clf", MultinomialNB())
])

# ---------- Train ----------
model.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n✅ Accuracy:", round(acc, 4))
print("\n📌 Classification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred, labels=["positive", "negative"])

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xticks([0, 1], ["positive", "negative"])
plt.yticks([0, 1], ["positive", "negative"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------- Save Model ----------
joblib.dump(model, "sentiment_model.pkl")
print("\n💾 Model saved as sentiment_model.pkl")
