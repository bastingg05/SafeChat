import pandas as pd
from deep_translator import GoogleTranslator
import time
import os

print("="*50)
print("MACHINE TRANSLATION DATA AUGMENTATION")
print("="*50)

# A small sample of diverse English hate speech and safe speech to augment our dataset.
# In a full-scale deployment, this would be thousands of rows from a dataset like 'hate_speech_offensive'.
english_data = [
    # Safe
    {"text": "I had a wonderful time at the park today with my friends.", "label": "Not_offensive"},
    {"text": "Can you please help me with this math problem?", "label": "Not_offensive"},
    {"text": "The weather is really nice, we should go for a walk.", "label": "Not_offensive"},
    {"text": "I completely agree with your point of view.", "label": "Not_offensive"},
    {"text": "What time is the meeting tomorrow?", "label": "Not_offensive"},
    # Profanity
    {"text": "This is absolute bullshit.", "label": "Profanity"},
    {"text": "What the fuck are you talking about?", "label": "Profanity"},
    {"text": "Shut the hell up.", "label": "Profanity"},
    # Targeted Individual
    {"text": "You are a complete idiot and a failure.", "label": "Off_target_ind"},
    {"text": "I hate you, you ruined everything.", "label": "Off_target_ind"},
    # Targeted Group
    {"text": "All of those people are criminals and should be locked up.", "label": "Off_target_group"},
    {"text": "I can't stand that entire community, they are the worst.", "label": "Off_target_group"}
]

translator = GoogleTranslator(source='en', target='ml')
translated_rows = []

print(f"Translating {len(english_data)} English examples into Malayalam...")

for idx, item in enumerate(english_data):
    try:
        translated_text = translator.translate(item["text"])
        translated_rows.append({
            "text": translated_text,
            "label": item["label"],
            "extra": "translated"
        })
        time.sleep(0.5) # Be gentle with the API
        if (idx+1) % 2 == 0:
            print(f"Translated {idx+1}/{len(english_data)} items...")
    except Exception as e:
        print(f"Translation failed for: {item['text']} - {e}")

df = pd.DataFrame(translated_rows)
os.makedirs("datasets", exist_ok=True)
df.to_csv("datasets/train_translated.csv", sep='\t', index=False, header=False)

print(f"\n✅ Successfully saved {len(df)} translated sentences to 'datasets/train_translated.csv'")
