"""
prepare_meme_dataset.py
-----------------------
Phase 3, step 1. Turns a folder of labelled memes into one clean index file.

  python prepare_meme_dataset.py <dataset_folder> [--labels labels.csv]

Labels are read from either
  (a) sub-folder names, e.g. offensive/ and not_offensive/ (also: hate, non_hate, safe, abusive ...), or
  (b) a CSV / Excel file with an image-name column and a label column (auto-detected).

What it does
  1. audit      counts, labels, file types, unreadable files
  2. de-dup     perceptual hash; near-identical images become one group (kept together in one split)
  3. split      70 / 15 / 15 train / val / test, same label ratio in each, no group across splits
  4. OCR        caption text + confidence for every image (same OCR as the live app)

Output: datasets/memes/meme_index.csv and datasets/memes/audit.txt
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import image_moderation as im

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".webm", ".mp4"}
OUT_DIR = os.path.join("datasets", "memes")

POS_WORDS = ("offensive", "hate", "abusive", "abuse", "toxic", "troll", "misogyn", "vulgar")
NEG_WORDS = ("safe", "normal", "clean", "benign")


def label_from_name(name: str):
    """Map a folder name or label value to offensive / not_offensive, or None if unclear."""
    n = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if n in ("0", "0.0", "no", "false", "n"):
        return "not_offensive"
    if n in ("1", "1.0", "yes", "true", "y"):
        return "offensive"
    negated = any(n.startswith(w) or f"_{w}" in n for w in ("not_", "non_", "no_", "not", "non"))
    has_pos = any(w in n for w in POS_WORDS)
    if has_pos and negated:
        return "not_offensive"
    if has_pos:
        return "offensive"
    if any(w in n for w in NEG_WORDS):
        return "not_offensive"
    return None


def find_images(root):
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMAGE_EXT and not f.startswith("._"):
                yield os.path.join(dirpath, f)


def labels_from_table(path):
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}

    def pick(keys, default):
        # first key wins, so the most specific names are tried first
        for k in keys:
            for c in cols:
                if k in c:
                    return cols[c]
        return default

    img_col = pick(("filename", "file", "image", "path", "name", "id"), df.columns[0])
    lab_col = pick(("offensive", "label", "class", "category", "tag"), df.columns[1])
    mapping = {}
    for name, lab in zip(df[img_col], df[lab_col]):
        mapped = label_from_name(lab)
        if mapped:
            mapping[os.path.basename(str(name)).strip()] = mapped
            mapping[os.path.splitext(os.path.basename(str(name)).strip())[0]] = mapped
    print(f"Label table: image column '{img_col}', label column '{lab_col}', {len(df)} rows")
    return mapping, df


def union_find_groups(phashes, dhashes, max_dist):
    """Group near-identical images. Two images match only if BOTH their perceptual hash and
    difference hash are within max_dist bits, which avoids chaining unrelated plain images."""
    n = len(phashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pb = np.array([h.hash.flatten() for h in phashes], dtype=np.uint8)
    db = np.array([h.hash.flatten() for h in dhashes], dtype=np.uint8)
    for i in range(n):
        dp = (pb[i + 1:] != pb[i]).sum(axis=1)
        dd = (db[i + 1:] != db[i]).sum(axis=1)
        for j in np.nonzero((dp <= max_dist) & (dd <= max_dist))[0]:
            a, b = find(i), find(i + 1 + j)
            if a != b:
                parent[b] = a
    return [find(i) for i in range(n)]


def group_split(df, seed=42, val=0.15, test=0.15):
    """Stratified split by label, keeping every near-duplicate group on one side.
    Groups are dealt in random order; a group that would overfill test or val goes to train."""
    rng = np.random.default_rng(seed)
    split = {}
    for label, part in df.groupby("label"):
        groups = part.groupby("group").size()
        order = rng.permutation(groups.index.values)
        total = groups.sum()
        want = {"test": round(total * test), "val": round(total * val)}
        have = {"test": 0, "val": 0}
        for g in order:
            size = groups[g]
            if g in split:            # group already placed via the other label (label conflict)
                continue
            for name in ("test", "val"):
                if have[name] + size <= max(want[name], 1) * 1.1 and have[name] < want[name]:
                    split[g] = name
                    have[name] += size
                    break
            else:
                split[g] = "train"
    return df["group"].map(split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--labels", help="CSV/XLSX with image name + label (if labels are not folder names)")
    ap.add_argument("--max-dist", type=int, default=5, help="pHash distance for near-duplicates")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="parallel OCR processes")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    table, extra_info = {}, {}
    if args.labels:
        table, label_df = labels_from_table(args.labels)
        # Optional human transcription + language columns (used for the OCR error rate and an
        # "ideal OCR" comparison). Matched by file name.
        cols = {c.lower(): c for c in label_df.columns}
        name_c = next((cols[c] for c in cols if "filename" in c), None)
        text_c = next((cols[c] for c in cols if "text_original" in c or c in ("caption", "text")), None)
        lang_c = next((cols[c] for c in cols if c.startswith("language")), None)
        if name_c:
            for _, r in label_df.iterrows():
                extra_info[str(r[name_c]).strip()] = {
                    "true_text": "" if text_c is None or pd.isna(r[text_c]) else str(r[text_c]),
                    "language": "" if lang_c is None or pd.isna(r[lang_c]) else str(r[lang_c]),
                }

    rows, unreadable, unlabeled = [], [], []
    paths = sorted(find_images(args.folder))
    print(f"Found {len(paths)} image files")
    for i, p in enumerate(paths, 1):
        rel = os.path.relpath(p, args.folder)
        base = os.path.basename(p)
        label = table.get(base) or table.get(os.path.splitext(base)[0])
        if not label:
            for part in reversed(rel.replace("\\", "/").split("/")[:-1]):
                label = label_from_name(part)
                if label:
                    break
        if not label:
            unlabeled.append(rel)
            continue
        try:
            frames = im.normalise(p)
            first = frames[0]
            w, h = first.size
        except Exception as e:
            unreadable.append((rel, str(e)[:80]))
            continue
        ext = os.path.splitext(p)[1].lower()
        rows.append({"image_path": rel.replace("\\", "/"), "label": label, "ext": ext,
                     "kind": "sticker" if ext in (".webp", ".webm") else "meme",
                     "width": w, "height": h, "frames": len(frames), "_img": first,
                     **extra_info.get(base, {})})
        if i % 250 == 0:
            print(f"  read {i}/{len(paths)}")

    if not rows:
        sys.exit("No labelled images found. Check the folder names or pass --labels.")

    df = pd.DataFrame(rows)

    # 2. near-duplicates
    import imagehash
    phashes = [imagehash.phash(r) for r in df["_img"]]
    dhashes = [imagehash.dhash(r) for r in df["_img"]]
    df["phash"] = [str(h) for h in phashes]
    df["group"] = union_find_groups(phashes, dhashes, args.max_dist)
    conflict_groups = df.groupby("group")["label"].nunique()
    conflicts = conflict_groups[conflict_groups > 1].index
    n_dup = len(df) - df["group"].nunique()

    # 3. split
    # a fixed split file wins (shared with the text dataset), else a fresh group split
    fixed = os.path.join(OUT_DIR, "meme_split.csv")
    if os.path.exists(fixed):
        fs = pd.read_csv(fixed)
        by_name = dict(zip(fs["Image_Filename"].astype(str), fs["split"]))
        df["split"] = [by_name.get(os.path.basename(p)) for p in df["image_path"]]
        missing = df["split"].isna()
        if missing.any():
            df.loc[missing, "split"] = group_split(df[missing])
        crossing = df.groupby("group")["split"].nunique()
        print(f"Using fixed split {fixed}; {int((crossing > 1).sum())} duplicate groups span two splits (listed in audit)")
    else:
        df["split"] = group_split(df)

    # 4. OCR
    if not args.no_ocr:
        # Tesseract runs as a separate process per call, so threads give real parallelism.
        from concurrent.futures import ThreadPoolExecutor
        imgs = list(df["_img"])
        results = [None] * len(imgs)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, res in enumerate(pool.map(im.ocr, imgs), 1):
                results[i - 1] = res
                if i % 100 == 0:
                    print(f"  OCR {i}/{len(df)}", flush=True)
        texts = [t for t, _ in results]
        confs = [round(c, 1) for _, c in results]
        df["ocr_text"], df["ocr_conf"] = texts, confs
        df["script"] = ["malayalam" if any("ഀ" <= ch <= "ൿ" for ch in t)
                        else ("latin" if t.strip() else "none") for t in texts]
    else:
        df["ocr_text"], df["ocr_conf"], df["script"] = "", 0.0, "none"

    df.drop(columns=["_img"]).to_csv(os.path.join(OUT_DIR, "meme_index.csv"), index=False, encoding="utf-8")

    # audit report
    lines = [
        "MEME DATASET AUDIT",
        "==================",
        f"Image files found        : {len(paths)}",
        f"Unlabelled (skipped)     : {len(unlabeled)}",
        f"Unreadable (skipped)     : {len(unreadable)}",
        f"Usable images            : {len(df)}",
        f"Near-duplicate images    : {n_dup} (kept, but grouped so copies never cross splits)",
        f"Groups with BOTH labels  : {len(conflicts)} (same image labelled two ways - check these)",
        "",
        "Labels:", *[f"  {k:15s} {v:5d}  ({v / len(df):.1%})" for k, v in df["label"].value_counts().items()],
        "",
        "Split x label:", df.pivot_table(index="split", columns="label", values="image_path", aggfunc="count").to_string(),
        "",
        "File types:", *[f"  {k:6s} {v}" for k, v in Counter(df["ext"]).most_common()],
        "",
        "Caption script (from OCR):", *[f"  {k:10s} {v}" for k, v in df["script"].value_counts().items()],
    ]
    if unreadable:
        lines += ["", "Unreadable files (first 20):", *[f"  {a}: {b}" for a, b in unreadable[:20]]]
    if unlabeled:
        lines += ["", "Unlabelled files (first 20):", *[f"  {a}" for a in unlabeled[:20]]]
    crossing_groups = df.groupby("group")["split"].nunique()
    crossing_groups = crossing_groups[crossing_groups > 1].index
    if len(crossing_groups):
        lines += ["", "Near-duplicates that sit in different splits (first 20 groups):"]
        for g in list(crossing_groups)[:20]:
            part = df[df["group"] == g]
            lines.append("  " + " | ".join(f"{p} [{s}]" for p, s in zip(part["image_path"], part["split"])))
    if len(conflicts):
        lines += ["", "Label conflicts (first 20 groups):"]
        for g in list(conflicts)[:20]:
            part = df[df["group"] == g]
            lines.append("  " + " | ".join(f"{p} = {l}" for p, l in zip(part["image_path"], part["label"])))
    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "audit.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    print(f"\nSaved {OUT_DIR}/meme_index.csv and {OUT_DIR}/audit.txt")


if __name__ == "__main__":
    main()
