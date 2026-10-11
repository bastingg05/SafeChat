import pandas as pd
import json
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from datasets import Dataset

print("="*50)
print("MASKED LANGUAGE MODELING (DOMAIN ADAPTATION)")
print("="*50)

# Load existing datasets
df_clean = pd.read_csv('datasets/train_clean.csv', sep='\t', header=None, names=['text', 'label', 'extra'], on_bad_lines='skip')

try:
    with open("human_verified_labels.json", "r", encoding="utf-8") as f:
        human_data = json.load(f)
    df_human = pd.DataFrame(list(human_data.items()), columns=["text", "label"])
except FileNotFoundError:
    df_human = pd.DataFrame(columns=["text", "label"])

# Combine text for MLM
all_text = pd.concat([df_clean['text'], df_human['text']]).dropna().drop_duplicates().tolist()
print(f"Loaded {len(all_text)} unique sentences for domain adaptation.")

dataset = Dataset.from_dict({"text": all_text})

model_id = "ramesh070/mbert-hatespeechdetection-malayalam"
tokenizer = AutoTokenizer.from_pretrained(model_id)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64, return_special_tokens_mask=True)

tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

model = AutoModelForMaskedLM.from_pretrained(model_id)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15
)

training_args = TrainingArguments(
    output_dir="./domain_adapted_model",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    save_steps=1000,
    save_total_limit=2,
    logging_steps=50,
    fp16=torch.cuda.is_available(),
    use_cpu=not torch.cuda.is_available()
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_datasets,
)

print("Starting MLM Pre-training...")
trainer.train()
trainer.save_model("./domain_adapted_model")
tokenizer.save_pretrained("./domain_adapted_model")
print("\n✅ Successfully saved domain-adapted base model to './domain_adapted_model'")
