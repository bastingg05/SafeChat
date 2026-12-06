"""
cleanup_checkpoints.py
----------------------
Deletes old training checkpoints (checkpoint-*/ folders) inside the model folders.
The final model files in each folder (model.safetensors, config.json, tokenizer files) are kept.

Run:  python cleanup_checkpoints.py
It lists what it would delete and asks you to type DELETE before removing anything.
"""
import os
import shutil

MODEL_FOLDERS = ["finetuned_model", "finetuned_model_mbert", "domain_adapted_model"]
BASE = os.path.dirname(os.path.abspath(__file__))


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


targets = []
for folder in MODEL_FOLDERS:
    full = os.path.join(BASE, folder)
    if not os.path.isdir(full):
        continue
    for name in sorted(os.listdir(full)):
        if name.startswith("checkpoint-") and os.path.isdir(os.path.join(full, name)):
            targets.append(os.path.join(full, name))

if not targets:
    print("No checkpoint folders found. Nothing to delete.")
    raise SystemExit(0)

grand = 0
for t in targets:
    size = folder_size(t)
    grand += size
    print(f"{size / 1e9:6.2f} GB  {os.path.relpath(t, BASE)}")
print(f"\nTotal: {grand / 1e9:.1f} GB in {len(targets)} checkpoint folders.")
print("The final model in each folder is NOT touched.")

if input("\nType DELETE to remove these folders permanently: ").strip() != "DELETE":
    print("Cancelled. Nothing was deleted.")
    raise SystemExit(0)

for t in targets:
    shutil.rmtree(t, ignore_errors=True)
    print(f"deleted {os.path.relpath(t, BASE)}")
print("Done.")
