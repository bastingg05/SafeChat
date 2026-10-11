import pandas as pd
from transformers import pipeline
import os
import sys
from preprocessing import preprocess_text
from datasets import Dataset
from transformers.pipelines.pt_utils import KeyDataset
import torch

sys.stdout.reconfigure(encoding='utf-8')

# %%
print("Loading training dataset...")
TRAIN_CSV = "datasets/train_only.csv"
if not os.path.exists(TRAIN_CSV):
    print(f"ERROR: {TRAIN_CSV} not found!")
    exit(1)

df = pd.read_csv(TRAIN_CSV, sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)
original_len = len(df)
print(f"Original dataset size: {original_len}")

SAFE_LABELS = {"Not_offensive", "Not_in_intended_language"}

# %%
print("Loading model for confident learning...")
MODEL_DIR = "./finetuned_model"
classifier = pipeline("text-classification", model=MODEL_DIR, top_k=None, device=0 if torch.cuda.is_available() else -1)

processed_texts = [preprocess_text(row["text"]) for _, row in df.iterrows()]
hf_dataset = Dataset.from_dict({"text": processed_texts})

# %%
print("Running inference to find noisy labels...")
results = []
for (_, row), preds in zip(df.iterrows(), classifier(KeyDataset(hf_dataset, "text"), batch_size=64)):
    safe_score = sum(r["score"] for r in preds if r["label"] in SAFE_LABELS)
    offensive_score = 1.0 - safe_score
    
    # Check if the label is highly likely to be wrong
    is_safe_label = row['label'] in SAFE_LABELS
    is_offensive_pred = offensive_score > 0.95
    is_safe_pred = safe_score > 0.95
    
    drop_row = False
    if is_safe_label and is_offensive_pred:
        drop_row = True # Labeled safe, model 95% sure it's offensive
    elif not is_safe_label and is_safe_pred:
        drop_row = True # Labeled offensive, model 95% sure it's safe
        
    results.append(drop_row)

df['is_noisy'] = results
clean_df = df[df['is_noisy'] == False].drop(columns=['is_noisy'])
noisy_df = df[df['is_noisy'] == True].drop(columns=['is_noisy'])

print(f"Dropped {len(noisy_df)} noisy rows.")
print(f"New dataset size: {len(clean_df)}")

noisy_df.to_csv("datasets/noisy_dropped.csv", sep='\t', header=False, index=False)
clean_df.to_csv("datasets/train_clean.csv", sep='\t', header=False, index=False)

print("Saved clean data to datasets/train_clean.csv")
print("Saved noisy dropped data to datasets/noisy_dropped.csv")
