import pandas as pd
import torch
import numpy as np
import os
import json
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch import nn

# %%
print("Loading datasets...")
# 1. The balanced dataset v2 (made by dataset_builder/merge_balanced.py): 50/50 offensive vs not,
#    from HASOC, DravidianCodeMix, meme captions and the hand-labelled SafeChat corpus.
#    Its own train / val / test split is used: train to learn, val to pick the checkpoint,
#    test is scored once at the end. Two classes: Not_offensive / Offensive.
#    (The old 5-class train_only.csv is no longer used.)
V2 = 'datasets/text_collected/safechat_text_balanced_v2.csv'
if not os.path.exists(V2):
    raise SystemExit(f"{V2} not found - run dataset_builder/merge_balanced.py first.")
v2 = pd.read_csv(V2, encoding='utf-8-sig')
v2['label'] = v2['label'].map({'offensive': 'Offensive', 'not_offensive': 'Not_offensive'})
df_raw = v2[v2['split'] == 'train'][['text', 'label']]
df_val = v2[v2['split'] == 'val'][['text', 'label']]
df_test = v2[v2['split'] == 'test'][['text', 'label']]

# Holdout texts: any extra data below is filtered against these so nothing leaks in.
HOLDOUT_TEXTS = set()
if os.path.exists('datasets/test_holdout.csv'):
    _ho = pd.read_csv('datasets/test_holdout.csv', sep='\t', header=None, names=['text', 'label'], on_bad_lines='skip')
    HOLDOUT_TEXTS = set(_ho['text'].astype(str).str.strip())
    print(f"Holdout guard active: {len(HOLDOUT_TEXTS)} test sentences will be kept out of training.")
# The real DravidianCodeMix test set (used by test_on_unseen.py) must never be trained on either.
_DCM_TEST = 'data_exploration/DravidianCodeMix-2020/DravidianCodeMix/mal_full_offensive_test.csv'
if os.path.exists(_DCM_TEST):
    HOLDOUT_TEXTS |= set(pd.read_csv(_DCM_TEST, sep='\t', header=None, on_bad_lines='skip')[0].astype(str).str.strip())

def drop_holdout(df):
    before = len(df)
    df = df[~df['text'].astype(str).str.strip().isin(HOLDOUT_TEXTS)]
    if before - len(df):
        print(f"  removed {before - len(df)} rows that are in the holdout set")
    return df

df_raw = drop_holdout(df_raw)

# 2. Synthetic and translated data are left out: they are almost all offensive and would
#    undo the 50/50 balance of v2.

# 3. Human verified labels (older 5-class names are folded into the two classes).
SAFE_NAMES = {'Not_offensive', 'Not_in_intended_language', 'not-malayalam'}
if os.path.exists("human_verified_labels.json"):
    print("Loading human verified data...")
    with open("human_verified_labels.json", "r", encoding="utf-8") as f:
        human_data = json.load(f)
    df_human = drop_holdout(pd.DataFrame(list(human_data.items()), columns=["text", "label"]))
    df_human['label'] = np.where(df_human['label'].isin(SAFE_NAMES), 'Not_offensive', 'Offensive')
    # We still oversample human data slightly because it's manually verified gold-standard
    df_human = pd.concat([df_human] * 3, ignore_index=True)
    df_raw = pd.concat([df_raw, df_human], ignore_index=True)

# %%
# Drop exact duplicates, keeping the LAST instance (so human labels override)
df = df_raw.dropna(subset=['text', 'label']).drop_duplicates(subset=['text'], keep='last')
# nothing that is in val or test may be trained on
eval_texts = set(df_val['text'].astype(str).str.strip()) | set(df_test['text'].astype(str).str.strip())
df = df[~df['text'].astype(str).str.strip().isin(eval_texts)]

# Map model string labels to IDs
id2label = {0: 'Not_offensive', 1: 'Offensive'}
label2id = {v: k for k, v in id2label.items()}
NUM_LABELS = len(id2label)

def to_dataset(frame):
    frame = frame.assign(label=frame['label'].map(label2id))
    return Dataset.from_pandas(frame[['text', 'label']].reset_index(drop=True))

print(f"Training examples: {len(df)}  ({(df['label'] == 'Offensive').mean():.1%} offensive);  "
      f"val {len(df_val)}, test {len(df_test)}")

from datasets import DatasetDict
dataset = DatasetDict({'train': to_dataset(df), 'validation': to_dataset(df_val), 'test': to_dataset(df_test)})

from config import ACTIVE_MODEL, AVAILABLE_MODELS
import sys
# Optional: python train_model.py ./finetuned_model   (train that folder instead of config.ACTIVE_MODEL)
if len(sys.argv) > 1:
    if sys.argv[1] not in AVAILABLE_MODELS:
        raise SystemExit(f"Unknown model folder. Choose one of: {list(AVAILABLE_MODELS)}")
    ACTIVE_MODEL = sys.argv[1]
print(f"Training into {ACTIVE_MODEL}")

# %%
# Define the base model we want to finetune based on the active config
if "mbert" in ACTIVE_MODEL.lower():
    BASE_MODEL = "bert-base-multilingual-cased"
else:
    # domain_adapted_model is built from an mBERT checkpoint, so it is NOT MuRIL — use the real MuRIL base.
    BASE_MODEL = "google/muril-base-cased"

# Always start from the clean base model. The old fine-tuned folders were trained on the
# holdout rows, so continuing from them would carry that leak into the new model.
model_id = BASE_MODEL
print(f"Loading tokenizer and model from: {model_id}")

tokenizer = AutoTokenizer.from_pretrained(model_id)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

print("Tokenizing dataset...")
tokenized_datasets = dataset.map(tokenize_function, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=NUM_LABELS, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True)

# Small GPUs (< 8 GB, e.g. a 4 GB laptop RTX 3050): freeze the word-embedding table.
# MuRIL's 197k-word vocabulary is ~150M of its ~238M parameters; training it needs ~4.5 GB,
# frozen it needs ~2.7 GB and runs ~7x faster. All transformer layers are still fine-tuned.
if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 8 * 2**30:
    model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Small GPU detected: word embeddings frozen ({n_train/1e6:.0f}M trainable parameters)")

# %%
# ==========================================
# CALCULATE CLASS WEIGHTS
# ==========================================
# Instead of duplicating sentences (which causes cheating/leakage), we penalize the model mathematically
train_labels = np.array(dataset['train']['label'])
class_counts = np.bincount(train_labels, minlength=NUM_LABELS)
total_samples = len(train_labels)

# Calculate weight: (Total samples) / (Number of classes * Count of this class)
# v2 is balanced, so these stay close to 1; they only correct the small tilt from human labels.
class_weights = total_samples / (NUM_LABELS * np.maximum(class_counts, 1))
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Computed Class Weights for Penalty: {class_weights}")

# Create a Custom Trainer that applies the penalty weights
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# %%
training_args = TrainingArguments(
    output_dir=ACTIVE_MODEL,
    eval_strategy="epoch",
    learning_rate=2e-5, # Slightly higher for MuRIL base
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    save_strategy="epoch",
    save_total_limit=1,          # keep only the latest checkpoint (each one is ~2.8 GB)
    load_best_model_at_end=True, # the epoch with the lowest validation loss is the one saved
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_steps=50,
    fp16=torch.cuda.is_available(),
    use_cpu=not torch.cuda.is_available()
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
)

# %%
print("Starting professional Fine-tuning with Class Weights...")
trainer.train()

# Score the untouched v2 test split once, at the end.
from sklearn.metrics import classification_report
pred = trainer.predict(tokenized_datasets["test"])
print("\nv2 test split:")
print(classification_report(pred.label_ids, pred.predictions.argmax(-1),
                            target_names=[id2label[i] for i in range(NUM_LABELS)], digits=3))

print(f"Saving Fine-tuned model to {ACTIVE_MODEL}...")
trainer.save_model(ACTIVE_MODEL)
tokenizer.save_pretrained(ACTIVE_MODEL)
print(f"Done! Model saved to {ACTIVE_MODEL}")
