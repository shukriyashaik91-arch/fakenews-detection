import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

df_fake = pd.read_csv("Fake.csv")
df_true = pd.read_csv("True.csv")

df_fake["label"] = "FAKE"
df_true["label"] = "REAL"
df = pd.concat([df_fake, df_true], ignore_index=True)

df = df.dropna()
df = df.drop_duplicates()

if "text" not in df.columns:
    df["text"] = df["title"]

if "title" in df.columns:
    df["text"] = df["title"].astype(str) + " " + df["text"].astype(str)

df["text"] = df["text"].str.lower()


X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X_vec = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print(" Model trained successfully using Fake.csv + True.csv")
