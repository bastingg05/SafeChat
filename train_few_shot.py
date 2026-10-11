import pandas as pd
from setfit import SetFitModel, Trainer, TrainingArguments
from datasets import Dataset

# %%
print("="*50)
print("FEW-SHOT LEARNING WITH SETFIT")
print("="*50)

# %%
# Load minimal high-quality examples (e.g. from human verified)
import json
try:
    with open("human_verified_labels.json", "r", encoding="utf-8") as f:
        human_data = json.load(f)
    df_human = pd.DataFrame(list(human_data.items()), columns=["text", "label"])
except FileNotFoundError:
    print("No human verified labels found. FSL needs a few high-quality examples.")
    exit(1)

if len(df_human) < 10:
    print("Need at least 10 human verified labels for FSL.")
    exit(1)

# Sample a few shots per class
df_few_shot = df_human.groupby('label').apply(lambda x: x.sample(n=min(len(x), 8))).reset_index(drop=True)

# %%
# Map labels to IDs
label_mapping = {
    'Not_offensive': 0,
    'Not_in_intended_language': 1,
    'Offensive_Targeted_Insult_Group': 2,
    'Off_target_group': 2,
    'Profanity': 3,
    'Offensive_Untargetede': 3,
    'Offensive_Targeted_Insult_Individual': 4,
    'Off_target_ind': 4,
    'not-malayalam': 1
}

df_few_shot['label_id'] = df_few_shot['label'].map(label_mapping)
df_few_shot = df_few_shot.dropna(subset=['label_id'])
df_few_shot['label_id'] = df_few_shot['label_id'].astype(int)

train_dataset = Dataset.from_pandas(df_few_shot[['text', 'label_id']].rename(columns={'label_id': 'label'}))

print(f"Training on {len(df_few_shot)} few-shot examples...")

# %%
# Use a sentence-transformers base
model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
model = SetFitModel.from_pretrained(model_id, multi_target_strategy="one-vs-rest")

# %%
args = TrainingArguments(
    batch_size=8,
    num_epochs=1,
    evaluation_strategy="no",
    save_strategy="no",
    load_best_model_at_end=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
)

# %%
trainer.train()

model.save_pretrained("./few_shot_model")
print("\n✅ Successfully saved few-shot model to './few_shot_model'")
