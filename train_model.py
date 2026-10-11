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
# 1. Load the main cleaned dataset
df_raw = pd.read_csv('datasets/train_clean.csv', sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')

# 2. Add the mal_full_offensive_train.csv to broaden the model's vocabulary
if os.path.exists('datasets/mal_full_offensive_train.csv'):
    print("Loading mal_full_offensive_train data...")
    df_mal_full = pd.read_csv('datasets/mal_full_offensive_train.csv', sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
    df_raw = pd.concat([df_raw, df_mal_full], ignore_index=True)

# 3. Load synthetic & translated data if it exists
if os.path.exists('datasets/train_translated.csv'):
    print("Loading Machine Translated augmented data...")
    df_translated = pd.read_csv('datasets/train_translated.csv', sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
    df_raw = pd.concat([df_raw, df_translated], ignore_index=True)

if os.path.exists('datasets/train_synthetic.csv'):
    print("Loading Synthetic augmented data...")
    df_synthetic = pd.read_csv('datasets/train_synthetic.csv', sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')
    df_raw = pd.concat([df_raw, df_synthetic], ignore_index=True)

# 4. Load human verified labels (High priority)
print("Loading human verified data...")
if os.path.exists("human_verified_labels.json"):
    with open("human_verified_labels.json", "r", encoding="utf-8") as f:
        human_data = json.load(f)
    df_human = pd.DataFrame(list(human_data.items()), columns=["text", "label"])
    # We still oversample human data slightly because it's manually verified gold-standard
    df_human = pd.concat([df_human] * 3, ignore_index=True)
    df_raw = pd.concat([df_raw, df_human], ignore_index=True)

# %%
# Drop exact duplicates, keeping the LAST instance (so user feedback overrides)
df = df_raw.dropna(subset=['text', 'label']).drop_duplicates(subset=['text'], keep='last')

# %%
# Map dataset string labels to model expected string labels
label_mapping = {
    'Not_offensive': 'Not_offensive',
    'not-malayalam': 'Not_in_intended_language',
    'Offensive_Targeted_Insult_Group': 'Off_target_group',
    'Offensive_Untargetede': 'Profanity',
    'Offensive_Targeted_Insult_Individual': 'Off_target_ind',
    'Profanity': 'Profanity',
    'Off_target_group': 'Off_target_group',
    'Off_target_ind': 'Off_target_ind',
    'Not_in_intended_language': 'Not_in_intended_language'
}

df['mapped_label'] = df['label'].map(label_mapping)
df = df.dropna(subset=['mapped_label'])

# Map model string labels to IDs
id2label = {0: 'Not_offensive', 1: 'Not_in_intended_language', 2: 'Off_target_group', 3: 'Profanity', 4: 'Off_target_ind'}
label2id = {v: k for k, v in id2label.items()}

df['label_id'] = df['mapped_label'].map(label2id)

print(f"Total valid unique training examples: {len(df)}")

dataset = Dataset.from_pandas(df[['text', 'label_id']].rename(columns={'label_id': 'label'}))

# %%
# ==========================================
# CRITICAL FIX: Split data BEFORE anything else
# ==========================================
dataset = dataset.train_test_split(test_size=0.05, seed=99)

from config import ACTIVE_MODEL

# %%
# Define the base model we want to finetune based on the active config
if "mbert" in ACTIVE_MODEL.lower():
    BASE_MODEL = "bert-base-multilingual-cased"
else:
    BASE_MODEL = "./domain_adapted_model" if os.path.exists("./domain_adapted_model") else "google/muril-base-cased"

model_id = ACTIVE_MODEL if os.path.exists(ACTIVE_MODEL) else BASE_MODEL
print(f"Loading tokenizer and model from: {model_id}")

tokenizer = AutoTokenizer.from_pretrained(model_id)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

print("Tokenizing dataset...")
tokenized_datasets = dataset.map(tokenize_function, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=5, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True)

# %%
# ==========================================
# CALCULATE CLASS WEIGHTS
# ==========================================
# Instead of duplicating sentences (which causes cheating/leakage), we penalize the model mathematically
train_labels = np.array(dataset['train']['label'])
class_counts = np.bincount(train_labels, minlength=5)
total_samples = len(train_labels)

# Calculate weight: (Total samples) / (Number of classes * Count of this class)
# This makes rare offensive words have a massive penalty if the model misses them.
class_weights = total_samples / (5.0 * np.maximum(class_counts, 1))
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
    num_train_epochs=2,
    weight_decay=0.01,
    save_strategy="epoch",
    logging_dir="./logs",
    logging_steps=50,
    fp16=torch.cuda.is_available(),
    use_cpu=not torch.cuda.is_available()
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)

# %%
print("Starting professional Fine-tuning with Class Weights...")
trainer.train()

print(f"Saving Fine-tuned model to {ACTIVE_MODEL}...")
trainer.save_model(ACTIVE_MODEL)
tokenizer.save_pretrained(ACTIVE_MODEL)
print(f"Done! Model saved to {ACTIVE_MODEL}")
