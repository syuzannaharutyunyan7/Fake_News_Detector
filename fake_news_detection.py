import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ===============================
# Load datasets (YOUR PATHS)
# ===============================
fake = pd.read_csv("/Users/syuzannaharutyunyan/Desktop/ML_Project/ML_Data/Fake.csv")
true = pd.read_csv("/Users/syuzannaharutyunyan/Desktop/ML_Project/ML_Data/True.csv")

# Add labels
fake["label"] = 0   # Fake news
true["label"] = 1   # Real news

# Combine both datasets
data = pd.concat([fake, true], axis=0)

# Combine title and text into one column
data["content"] = data["title"] + " " + data["text"]

# ===============================
# Hardcoded English stopwords
# ===============================
stop_words = [
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours","yourself",
    "yourselves","he","him","his","himself","she","her","hers","herself","it","its",
    "itself","they","them","their","theirs","themselves","what","which","who","whom",
    "this","that","these","those","am","is","are","was","were","be","been","being","have",
    "has","had","having","do","does","did","doing","a","an","the","and","but","if","or",
    "because","as","until","while","of","at","by","for","with","about","against","between",
    "into","through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here","there",
    "when","where","why","how","all","any","both","each","few","more","most","other",
    "some","such","no","nor","not","only","own","same","so","than","too","very","s","t",
    "can","will","just","don","should","now"
]

# ===============================
# Text cleaning function
# ===============================
def clean_text(text):
    text = re.sub(r'\W', ' ', str(text))   # Remove special characters
    text = text.lower()                  # Convert to lowercase
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Apply cleaning
data["content"] = data["content"].apply(clean_text)

# ===============================
# Split into train and test
# ===============================
X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Convert text to numbers (TF-IDF)
# ===============================
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ===============================
# Train the ML model
# ===============================
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# ===============================
# Evaluate
# ===============================
y_pred = model.predict(X_test_vec)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Fake News Detection")
plt.show()

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ===============================
# Live News Testing
# ===============================
while True:
    news = input("\nEnter a news article (or type 'exit'): ")
    if news.lower() == "exit":
        break

    news = clean_text(news)
    news_vec = vectorizer.transform([news])
    result = model.predict(news_vec)

    if result[0] == 1:
        print("🟢 This news looks REAL")
    else:
        print("🔴 This news looks FAKE")
