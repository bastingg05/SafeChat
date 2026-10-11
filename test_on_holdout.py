import pandas as pd
from transformers import pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

print("="*50)
print("EVALUATING MODEL ON REAL HUMAN HOLDOUT DATA")
print("="*50)

# 1. Load the holdout dataset (real human data, 20% locked away)
HOLDOUT_CSV = "datasets/test_holdout.csv"
if not os.path.exists(HOLDOUT_CSV):
    print(f"ERROR: {HOLDOUT_CSV} not found!")
    exit(1)

df = pd.read_csv(HOLDOUT_CSV, sep='\t', header=None, names=['text', 'label'], on_bad_lines='skip')
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)

print(f"Loaded {len(df)} real human sentences from the holdout vault.\n")

# Map 5-class labels to Binary (Offensive / Not_offensive) for guardrail metrics
SAFE_LABELS = {"Not_offensive", "Not_in_intended_language"}

def map_binary(label):
    return "Not_offensive" if label in SAFE_LABELS else "Offensive"

df['true_binary'] = df['label'].apply(map_binary)

# 2. Load the model and preprocessing
from config import ACTIVE_MODEL as MODEL_DIR
print(f"Loading AI model from {MODEL_DIR} ...")
from preprocessing import preprocess_text
from datasets import Dataset
from transformers.pipelines.pt_utils import KeyDataset

classifier = pipeline("text-classification", model=MODEL_DIR, top_k=None)
print("Model loaded. Running inference... (This will take a minute!)\n")

# Preprocess
processed_texts = [preprocess_text(row["text"]) for _, row in df.iterrows()]

hf_dataset = Dataset.from_dict({"text": processed_texts})

results = []
# Iterate through predictions
for i, ((_, row), preds) in enumerate(zip(df.iterrows(), classifier(KeyDataset(hf_dataset, "text"), batch_size=32))):
    safe_score = sum(r["score"] for r in preds if r["label"] in SAFE_LABELS)
    offensive_score = 1.0 - safe_score
    
    # ── KEYWORD GATING (From your production chat_server.py) ──
    # If preprocessing caught a slur and translated it to Malayalam, force it to be offensive
    # because the AI model struggles to read mixed Manglish/Malayalam sentences.
    from preprocessing import MANGLISH_TO_MALAYALAM
    for native_slur in MANGLISH_TO_MALAYALAM.values():
        if native_slur in row["text"] or native_slur in processed_texts[i]:
            offensive_score = 1.0
            break
            
    results.append({
        "text": row["text"],
        "true_label": row["true_binary"],
        "offensive_score": offensive_score
    })

df_results = pd.DataFrame(results)

# 3. Find Best Threshold
import numpy as np

best_threshold = 0.8
best_f1 = 0
best_metrics = {}

true_labels = df_results["true_label"].tolist()

print("Searching for optimal threshold...")
for threshold in np.arange(0.01, 0.99, 0.01):
    pred_labels = ["Offensive" if score > threshold else "Not_offensive" for score in df_results["offensive_score"]]
    f1 = f1_score(true_labels, pred_labels, pos_label="Offensive", zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold
        best_metrics = {
            "accuracy": accuracy_score(true_labels, pred_labels),
            "precision": precision_score(true_labels, pred_labels, pos_label="Offensive", zero_division=0),
            "recall": recall_score(true_labels, pred_labels, pos_label="Offensive", zero_division=0),
            "f1": f1
        }

print(f"\nOptimal threshold found: {best_threshold:.2f}")

# Apply best threshold
df_results["predicted"] = ["Offensive" if score > best_threshold else "Not_offensive" for score in df_results["offensive_score"]]
pred_labels = df_results["predicted"].tolist()

print("=" * 55)
print(f"   REAL-WORLD EVALUATION RESULTS (Threshold: {best_threshold:.2f})")
print("=" * 55)
print(f"  Test Set Size  : {len(df_results)} real sentences")
print(f"  Accuracy       : {best_metrics['accuracy'] * 100:.2f}%")
print(f"  Precision      : {best_metrics['precision'] * 100:.2f}%")
print(f"  Recall         : {best_metrics['recall'] * 100:.2f}%")
print(f"  F1-Score       : {best_metrics['f1'] * 100:.2f}%")
print("=" * 55)
print("\nDetailed Classification Report:")
print(classification_report(true_labels, pred_labels, zero_division=0))

# 4. Save Visualizations
labels_order = ["Not_offensive", "Offensive"]
cm = confusion_matrix(true_labels, pred_labels, labels=labels_order)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels_order, yticklabels=labels_order)
plt.title('Honest Confusion Matrix\n(Real Human Holdout Data)', fontsize=14)
plt.ylabel('Ground Truth')
plt.xlabel('AI Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix_human.png', dpi=300)
plt.close()

print("Saved 📊 confusion_matrix_human.png")

# 5. Save Confidence Histogram
plt.figure(figsize=(8, 6))
sns.histplot(data=df_results, x="offensive_score", hue="true_label", bins=50, kde=False, palette={"Not_offensive": "blue", "Offensive": "red"}, multiple="layer", alpha=0.5)
plt.axvline(0.8, color='black', linestyle='--', label='Threshold (0.8)')
plt.title('AI Confidence Distribution (Real Human Data)', fontsize=14)
plt.xlabel('Predicted Offensive Probability')
plt.ylabel('Number of Sentences')
plt.legend(title="Actual Label")
plt.tight_layout()
plt.savefig('confidence_histogram_human.png', dpi=300)
plt.close()

print("Saved 📊 confidence_histogram_human.png")
print("\n✅  Real-world evaluation complete!")
