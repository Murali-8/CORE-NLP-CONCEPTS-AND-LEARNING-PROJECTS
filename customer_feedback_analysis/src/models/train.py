import pandas as pd
import joblib
 
from sklearn.model_selection import ( train_test_split)
 
from sklearn.feature_extraction.text import (TfidfVectorizer)
 
from sklearn.linear_model import (LogisticRegression)
 
df = pd.read_csv("data/processed/cleaned_reviews.csv")


# Check for missing values
print("Missing reviews:", df["clean_review"].isna().sum())
print("Missing sentiments:", df["sentiment"].isna().sum())

# Remove rows with missing reviews or sentiment labels
df = df.dropna(subset=["clean_review", "sentiment"]).copy()
# Convert reviews to strings and remove empty reviews
df["clean_review"] = df["clean_review"].astype(str).str.strip()

df = df[df["clean_review"] != ""]

# Separate features and target
X = df["clean_review"]
y = df["sentiment"]
 
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
 
X = vectorizer.fit_transform(X)
 
X_train, X_test, y_train, y_test = (train_test_split(X,y,test_size=0.2,random_state=42))
 
model = LogisticRegression(class_weight="balanced",max_iter=1000)
 
model.fit(X_train,y_train)
 
joblib.dump(model,"models/sentiment_model.pkl")
 
joblib.dump(vectorizer,"models/tfidf_vectorizer.pkl")
 
print("Training Completed")







"""


import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load the cleaned dataset
df = pd.read_csv("data/processed/cleaned_reviews.csv")

# Check for missing values
print("Missing reviews:", df["clean_review"].isna().sum())
print("Missing sentiments:", df["sentiment"].isna().sum())

# Remove rows with missing reviews or sentiment labels
df = df.dropna(subset=["clean_review", "sentiment"]).copy()

# Convert reviews to strings and remove empty reviews
df["clean_review"] = df["clean_review"].astype(str).str.strip()

df = df[df["clean_review"] != ""]

# Separate features and target
X = df["clean_review"]
y = df["sentiment"]

# Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

# Split the raw text before fitting the vectorizer
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Fit TF-IDF only on training data to avoid data leakage
X_train = vectorizer.fit_transform(X_train_text)

# Transform test data using the fitted vectorizer
X_test = vectorizer.transform(X_test_text)

# Initialize the Logistic Regression model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

# Train the model
model.fit(X_train, y_train)

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save the trained model and vectorizer
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Training Completed")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("Number of TF-IDF features:", X_train.shape[1]) """