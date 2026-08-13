import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

print("Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path="./chroma_data")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2")
collection = chroma_client.get_collection(name="safechat_history", embedding_function=sentence_transformer_ef)
print(f"Connected successfully! Total indexed documents: {collection.count()}")

# Test a few phrases
test_phrases = [
    "ninte patti cute ahn",   # Safe context
    "ninte patti thendi ahn", # Toxic context
    "pooryum curryum",        # Safe context
    "nee oru poori ahn"       # Toxic context
]

for phrase in test_phrases:
    print(f"\n--- Testing: '{phrase}' ---")
    results = collection.query(
        query_texts=[phrase],
        n_results=1
    )
    
    distance = results['distances'][0][0]
    label = results['metadatas'][0][0]['label']
    nearest_text = results['documents'][0][0]
    
    print(f"Nearest Match in Database: '{nearest_text}'")
    print(f"Distance: {distance:.3f} (Lower is closer, < 0.15 is a strong match)")
    print(f"Label retrieved: {label}")
