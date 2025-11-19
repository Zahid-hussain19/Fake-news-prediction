import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.utils import resample
import pickle
import os

# Path to LIAR dataset
TRAIN_PATH = "liar_dataset/train.tsv"
if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError("Place train.tsv inside liar_dataset folder")

# Load data
col_names = [
    "id", "label", "statement", "subject", "speaker", "job_title",
    "state_info", "party_affiliation", "barely_true_ct", "false_ct",
    "half_true_ct", "mostly_true_ct", "pants_fire_ct", "context"
]
train_df = pd.read_csv(TRAIN_PATH, sep="\t", header=None, names=col_names)

# Keep only statement + label
df = train_df[["label", "statement"]].dropna()

# Map labels to Fake/Real
label_map = {
    "pants-fire": "fake",
    "false": "fake",
    "barely-true": "fake",
    "half-true": "real",
    "mostly-true": "real",
    "true": "real"
}
df["label"] = df["label"].map(label_map)
df = df.dropna()

# Balance dataset (upsample minority class)
fake_df = df[df["label"] == "fake"]
real_df = df[df["label"] == "real"]

min_len = min(len(fake_df), len(real_df))
fake_balanced = resample(fake_df, replace=True, n_samples=min_len, random_state=42)
real_balanced = resample(real_df, replace=True, n_samples=min_len, random_state=42)

balanced_df = pd.concat([fake_balanced, real_balanced])
print(f"✅ Balanced dataset: {len(balanced_df)} samples ({len(fake_balanced)} fake, {len(real_balanced)} real)")

# Split into train/val
X = balanced_df["statement"]
y = balanced_df["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

# TF-IDF vectorizer with bigrams/trigrams
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,3), max_features=20000)
X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

# Random Forest Classifier
model = RandomForestClassifier(n_estimators=1000, class_weight="balanced", random_state=42)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_val_vec)
print("\n📊 Validation Report:\n")
print(classification_report(y_val, y_pred))

# Save vectorizer + model
with open("model.pkl", "wb") as f:
    pickle.dump((vectorizer, model), f)

print("✅ Model trained & saved to model.pkl")
