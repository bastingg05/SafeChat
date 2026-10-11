import pandas as pd
from transformers import pipeline
import os
import sys
from preprocessing import preprocess_text
from datasets import Dataset
from transformers.pipelines.pt_utils import KeyDataset

sys.stdout.reconfigure(encoding='utf-8')

print("Loading holdout dataset...")
HOLDOUT_CSV = "datasets/test_holdout.csv"
if not os.path.exists(HOLDOUT_CSV):
    print(f"ERROR: {HOLDOUT_CSV} not found!")
    exit(1)

df = pd.read_csv(HOLDOUT_CSV, sep='\t', header=None, names=['text', 'label'], on_bad_lines='skip')
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)

SAFE_LABELS = {"Not_offensive", "Not_in_intended_language"}
df['true_binary'] = df['label'].apply(lambda x: "Not_offensive" if x in SAFE_LABELS else "Offensive")

print("Loading model...")
MODEL_DIR = "./finetuned_model"
classifier = pipeline("text-classification", model=MODEL_DIR, top_k=None)

processed_texts = [preprocess_text(row["text"]) for _, row in df.iterrows()]
hf_dataset = Dataset.from_dict({"text": processed_texts})

print("Running inference...")
results = []
for (_, row), preds in zip(df.iterrows(), classifier(KeyDataset(hf_dataset, "text"), batch_size=32)):
    safe_score = sum(r["score"] for r in preds if r["label"] in SAFE_LABELS)
    offensive_score = 1.0 - safe_score
    
    # We found 0.50 was the best threshold
    predicted = "Offensive" if offensive_score > 0.50 else "Not_offensive"
    
    results.append({
        "text": row["text"],
        "true_label": row["true_binary"],
        "predicted": predicted,
        "offensive_score": offensive_score
    })

df_results = pd.DataFrame(results)

# Extract False Positives (True = Not_offensive, Pred = Offensive)
fp_df = df_results[(df_results["true_label"] == "Not_offensive") & (df_results["predicted"] == "Offensive")]
fp_df = fp_df.sort_values(by="offensive_score", ascending=False)
fp_df.to_csv("false_positives.csv", index=False)
print(f"Saved {len(fp_df)} False Positives to false_positives.csv")

# Extract False Negatives (True = Offensive, Pred = Not_offensive)
fn_df = df_results[(df_results["true_label"] == "Offensive") & (df_results["predicted"] == "Not_offensive")]
fn_df = fn_df.sort_values(by="offensive_score", ascending=True)
fn_df.to_csv("false_negatives.csv", index=False)
print(f"Saved {len(fn_df)} False Negatives to false_negatives.csv")

print("Done extracting errors.")
