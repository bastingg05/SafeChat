import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os
from tqdm import tqdm

print("="*50)
print("BUILDING CHROMADB VECTOR DATABASE")
print("="*50)

TRAIN_CSV = "datasets/train_only.csv"
if not os.path.exists(TRAIN_CSV):
    print(f"Error: {TRAIN_CSV} not found! Please run create_holdout.py first.")
    exit(1)

print(f"1. Loading dataset {TRAIN_CSV}...")
df = pd.read_csv(TRAIN_CSV, sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)

# Filter out empty or whitespace-only strings
df = df[df['text'].str.strip() != '']

from preprocessing import preprocess_text

texts = df['text'].tolist()
labels = df['label'].tolist()
print(f"Total raw sentences loaded: {len(texts)}")

print("Preprocessing dataset (this may take a minute depending on dataset size)...")
processed_texts = []
for t in tqdm(texts, desc="Preprocessing"):
    processed_texts.append(preprocess_text(t))

print(f"Total preprocessed sentences to index: {len(processed_texts)}")

print("2. Initializing ChromaDB Client...")
# Persistent client that saves to disk
chroma_client = chromadb.PersistentClient(path="./chroma_data")

# Using a robust multilingual model
print("3. Loading Multilingual Embedding Model (This may download a ~400MB model)...")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2")

# Create (or recreate) the collection
try:
    chroma_client.delete_collection(name="safechat_history")
    print("Deleted existing collection 'safechat_history' for fresh build.")
except Exception:
    pass

collection = chroma_client.create_collection(
    name="safechat_history", 
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"}  # Use cosine similarity
)

print("4. Embedding and inserting documents into ChromaDB (This will take time)...")
batch_size = 5000
for i in tqdm(range(0, len(processed_texts), batch_size)):
    end_idx = min(i + batch_size, len(processed_texts))
    batch_texts = processed_texts[i:end_idx]
    batch_labels = labels[i:end_idx]
    
    # Create unique IDs for each document
    batch_ids = [f"doc_{idx}" for idx in range(i, end_idx)]
    
    # Create metadata
    batch_metadatas = [{"label": label} for label in batch_labels]
    
    # Add to ChromaDB (this automatically computes embeddings via the embedding function)
    collection.add(
        documents=batch_texts,
        metadatas=batch_metadatas,
        ids=batch_ids
    )

print("="*50)
print("SUCCESS: ChromaDB built and saved to ./chroma_data")
print(f"Total items in DB: {collection.count()}")
print("="*50)
