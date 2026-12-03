import pandas as pd
import joblib
 
from sklearn.feature_extraction.text import (TfidfVectorizer)
 
df = pd.read_csv("data/processed/cleaned_reviews.csv")
# Check missing values
print("Missing reviews:", df["clean_review"].isna().sum())
# Handle missing values
df["clean_review"] = df["clean_review"].fillna("")
# Remove rows where the review is empty
df = df[df["clean_review"].str.strip() != ""]
 
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
 
X = vectorizer.fit_transform( df["clean_review"])
 
joblib.dump( vectorizer,"models/tfidf_vectorizer.pkl")
 
print(X.shape)

