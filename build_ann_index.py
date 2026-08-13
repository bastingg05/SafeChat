import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import joblib
import os

print("="*50)
print("BUILDING ANN (NEAREST NEIGHBORS) INDEX")
print("="*50)

# 1. Load Data
TRAIN_CSV = "train_only.csv"
if not os.path.exists(TRAIN_CSV):
    print(f"Error: {TRAIN_CSV} not found! Please run create_holdout.py first.")
    exit(1)

print(f"Loading {TRAIN_CSV}...")
df = pd.read_csv(TRAIN_CSV, sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)

texts = df['text'].tolist()
labels = df['label'].tolist()
print(f"Loaded {len(texts)} sentences.")

# 2. Vectorize the Dataset
print("Vectorizing dataset (this might take a few seconds)...")
# We use char n-grams as it's more robust to typos, max 20,000 features to keep RAM usage low.
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=20000)
X = vectorizer.fit_transform(texts)

# 3. Build Nearest Neighbors Index
print("Building the Nearest Neighbors Index...")
# Using brute-force with cosine metric is highly optimized for sparse TF-IDF matrices in scikit-learn
ann_model = NearestNeighbors(n_neighbors=5, metric='cosine', algorithm='brute')
ann_model.fit(X)

# 4. Save Artifacts
print("Saving artifacts to disk...")
artifacts = {
    'vectorizer': vectorizer,
    'ann_model': ann_model,
    'labels': labels,
    'texts': texts  # Save texts for debugging/explanation
}
joblib.dump(artifacts, 'ann_index.pkl')

print("Done! Saved to ann_index.pkl")
print("="*50)
