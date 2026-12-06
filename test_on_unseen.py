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
print("EVALUATING MODEL ON REAL, HUMAN-LABELLED, UNSEEN DATA")
print("="*50)

# 1. Load the official DravidianCodeMix-2020 Malayalam offensive TEST split:
#    real YouTube comments with human labels, none of which are in the training pool.
#    (datasets/user_chat_dataset.csv was used before, but its labels were the model's own predictions.)
UNSEEN_CSV = "data_exploration/DravidianCodeMix-2020/DravidianCodeMix/mal_full_offensive_test.csv"
if not os.path.exists(UNSEEN_CSV):
    print(f"ERROR: {UNSEEN_CSV} not found!")
    exit(1)

df = pd.read_csv(UNSEEN_CSV, sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)
df['label'] = df['label'].replace({'not-malayalam': 'Not_in_intended_language'})

print(f"Loaded {len(df)} real human-labelled sentences.\n")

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
for i, ((_, row), preds) in enumerate(zip(df.iterrows(), classifier(KeyDataset(hf_dataset, "text"), batch_size=32, truncation=True, max_length=512))):
    safe_score = sum(r["score"] for r in preds if r["label"] in SAFE_LABELS)
    offensive_score = 1.0 - safe_score
    
    # ── KEYWORD GATING (From your production chat_server.py) ──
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

# 3. Apply the app's fixed threshold. Tuning a threshold on the test set would inflate the scores.
from config import OFFENSIVE_THRESHOLD as best_threshold

true_labels = df_results["true_label"].tolist()
df_results["predicted"] = ["Offensive" if score > best_threshold else "Not_offensive" for score in df_results["offensive_score"]]
pred_labels = df_results["predicted"].tolist()
best_metrics = {
    "accuracy": accuracy_score(true_labels, pred_labels),
    "precision": precision_score(true_labels, pred_labels, pos_label="Offensive", zero_division=0),
    "recall": recall_score(true_labels, pred_labels, pos_label="Offensive", zero_division=0),
    "f1": f1_score(true_labels, pred_labels, pos_label="Offensive", zero_division=0),
}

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
plt.title('Honest Confusion Matrix\n(DravidianCodeMix test set)', fontsize=14)
plt.ylabel('Ground Truth')
plt.xlabel('AI Predicted')
plt.tight_layout()
plt.savefig('results/confusion_matrix_unseen.png', dpi=300)
plt.close()

print("Saved 📊 results/confusion_matrix_unseen.png")

# 5. Save Confidence Histogram
plt.figure(figsize=(8, 6))
sns.histplot(data=df_results, x="offensive_score", hue="true_label", bins=50, kde=False, palette={"Not_offensive": "blue", "Offensive": "red"}, multiple="layer", alpha=0.5)
plt.axvline(best_threshold, color='black', linestyle='--', label=f'Threshold ({best_threshold})')
plt.title('AI Confidence Distribution (DravidianCodeMix test set)', fontsize=14)
plt.xlabel('Predicted Offensive Probability')
plt.ylabel('Number of Sentences')
plt.legend(title="Actual Label")
plt.tight_layout()
plt.savefig('results/confidence_histogram_unseen.png', dpi=300)
plt.close()

print("Saved 📊 results/confidence_histogram_unseen.png")
print("\n✅  Real-world evaluation complete!")
