"""
train_meme_model.py
-------------------
Phase 3, step 2. Trains and compares the meme models on the split made by prepare_meme_dataset.py.

  python train_meme_model.py <dataset_folder>

Five setups, all scored on the same untouched TEST split:
  1. Zero-shot CLIP           picture vs text prompts, no training
  2. Text only (current app)  OCR caption -> the live text classifier, no training
  3. Picture only (trained)   CLIP image vector -> logistic regression
  4. Text only (trained)      text-model vector of the OCR caption -> logistic regression
  5. Combined (trained)       both vectors -> logistic regression   <- saved for the live app

CLIP and the text model stay frozen; only the small classifiers learn, so this runs on a CPU.
Every cutoff is chosen on the VALIDATION split (best macro-F1), never on the test split.

Outputs
  meme_model/meme_classifier.joblib      combined model + its cutoff (loaded by image_moderation.py)
  results/meme_comparison.csv            the main results table
  results/meme_results.json              all numbers, incl. breakdowns and learning curve
  results/meme_model_comparison.png      bar chart of test F1 per setup
  results/meme_confusion_*.png           confusion matrices (combined, text-only current)
  results/meme_learning_curve.png        test F1 vs number of training images
  results/meme_test_errors.csv           every test mistake of the combined model, for error analysis
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

import config
import image_moderation as im

INDEX = os.path.join("datasets", "memes", "meme_index.csv")
CACHE = os.path.join("datasets", "memes", "features.npz")
RESULTS = "results"
MODEL_DIR = getattr(config, "ACTIVE_MEME_MODEL", "./meme_model")


# ─────────────────────────────────────────────
# Features (cached: the slow part runs once)
# ─────────────────────────────────────────────
def load_first_frames(paths, root):
    return [im.normalise(os.path.join(root, p))[0] for p in paths]


def extract_features(df, root, batch=16, preprocess=None):
    if os.path.exists(CACHE):
        c = np.load(CACHE, allow_pickle=True)
        if list(c["paths"]) == list(df["image_path"]):
            print("Using cached features:", CACHE)
            return c["img"], c["txt"], c["zs"]
    texts = [preprocess(t) if (preprocess and isinstance(t, str) and t.strip()) else (t if isinstance(t, str) else "")
             for t in df["ocr_text"]]
    img_f, txt_f, zs = [], [], []
    for i in range(0, len(df), batch):
        frames = load_first_frames(df["image_path"].iloc[i:i + batch], root)
        img_f.append(im.clip_image_features(frames))
        zs.append(im.clip_zero_shot(frames))
        txt_f.append(im.text_features(texts[i:i + batch]))
        print(f"  features {min(i + batch, len(df))}/{len(df)}", end="\r")
    print()
    img, txt, zs = np.vstack(img_f), np.vstack(txt_f), np.concatenate(zs)
    np.savez(CACHE, paths=np.array(df["image_path"]), img=img, txt=txt, zs=zs)
    return img, txt, zs


def true_text_features(df, preprocess=None, batch=32):
    """Text vectors of the HUMAN-typed captions ("perfect OCR"), cached separately."""
    cache = CACHE.replace(".npz", "_true_text.npz")
    if os.path.exists(cache):
        c = np.load(cache, allow_pickle=True)
        if list(c["paths"]) == list(df["image_path"]):
            return c["txt"]
    texts = [preprocess(t) if (preprocess and t.strip()) else t for t in df["true_text"]]
    txt = np.vstack([im.text_features(texts[i:i + batch]) for i in range(0, len(texts), batch)])
    np.savez(cache, paths=np.array(df["image_path"]), txt=txt)
    return txt


def ocr_error_rates(df):
    """Character error rate of OCR against the human captions, overall and per caption language."""
    import jiwer

    def norm(s):
        return " ".join(str(s).replace("/", " ").split()).lower()

    rows = []
    for truth, read, lang in zip(df["true_text"], df["ocr_text"], df.get("language", [""] * len(df))):
        t, r = norm(truth), norm(read)
        if t:
            rows.append((lang, min(1.0, jiwer.cer(t, r)) if r else 1.0))
    out = pd.DataFrame(rows, columns=["language", "cer"])
    res = {"all": {"n": len(out), "mean_cer": round(float(out["cer"].mean()), 4),
                   "median_cer": round(float(out["cer"].median()), 4)}}
    for lang, part in out.groupby("language"):
        res[str(lang)] = {"n": len(part), "mean_cer": round(float(part["cer"].mean()), 4),
                          "median_cer": round(float(part["cer"].median()), 4)}
    return res


def current_text_scores(df):
    """Score each OCR caption with the live app's classify() (rules + model), 0 when no caption."""
    import chat_server  # loads the active text model exactly as the app does
    out = []
    for t in df["ocr_text"].fillna(""):
        out.append(chat_server.classify(t, is_audio=True)["offensive_score"] if len(t.strip()) >= 2 else 0.0)
    return np.array(out)


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
def best_threshold(y, p):
    """Cutoff with the best macro-F1 on validation (both classes count, so a weak model
    cannot 'win' by calling everything offensive)."""
    grid = np.unique(np.round(np.concatenate([np.linspace(0.02, 0.98, 97), p]), 4))
    scores = [(f1_score(y, p >= t, average="macro", zero_division=0), -abs(t - 0.5), t) for t in grid]
    return max(scores)[2]


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    m = {"threshold": round(float(t), 3),
         "accuracy": accuracy_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0),
         "f1": f1_score(y, pred, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}
    try:
        m["roc_auc"] = roc_auc_score(y, p)
    except ValueError:
        m["roc_auc"] = float("nan")
    return {k: (round(float(v), 4) if k != "threshold" else v) for k, v in m.items()}


def fit_lr(X, y, Xv, yv):
    """Logistic regression; regularisation strength picked on validation F1."""
    best = None
    for C in (0.03, 0.1, 0.3, 1, 3, 10):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(X, y)
        pv = clf.predict_proba(Xv)[:, 1]
        t = best_threshold(yv, pv)
        f = f1_score(yv, pv >= t, average="macro", zero_division=0)
        if best is None or f > best[0]:
            best = (f, clf, t, C)
    return best[1], best[2], best[3]


# ─────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────
def plot_all(table, cms, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    order = table.sort_values("macro_f1")
    colors = ["#2b6cb0" if n.startswith("Combined") else "#a0aec0" for n in order["model"]]
    ax.barh(order["model"], order["macro_f1"], color=colors)
    for y, v in enumerate(order["macro_f1"]):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 on the test set")
    ax.set_title("Meme moderation: test macro-F1 by setup")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "meme_model_comparison.png"), dpi=160)
    plt.close(fig)

    for name, cm in cms.items():
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["Not offensive", "Offensive"])
        ax.set_yticks([0, 1], ["Not offensive", "Offensive"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, f"meme_confusion_{name.split()[0].lower()}.png"), dpi=160)
        plt.close(fig)

    if curve:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        xs = [c["train_images"] for c in curve]
        ax.errorbar(xs, [c["f1_mean"] for c in curve], yerr=[c["f1_std"] for c in curve],
                    marker="o", capsize=4, color="#2b6cb0")
        ax.set_xlabel("Training images")
        ax.set_ylabel("Test macro-F1 (combined model)")
        ax.set_title("Learning curve")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "meme_learning_curve.png"), dpi=160)
        plt.close(fig)


# ─────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="the dataset folder given to prepare_meme_dataset.py")
    ap.add_argument("--skip-current-text", action="store_true",
                    help="skip baseline 2 (needs the full chat_server models)")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(INDEX, encoding="utf-8")
    df["ocr_text"] = df["ocr_text"].fillna("").astype(str)
    y_all = (df["label"] == "offensive").astype(int).values
    sp = df["split"].values
    tr, va, te = sp == "train", sp == "val", sp == "test"
    print(f"Images: train {tr.sum()}, val {va.sum()}, test {te.sum()}")

    from preprocessing import preprocess_text
    img, txt, zs = extract_features(df, args.folder, preprocess=preprocess_text)
    has = (df["ocr_text"].str.strip().str.len() > 0).values.astype(float)[:, None]
    X = {"Picture only (trained)": img,
         "Text only (trained)": np.hstack([txt, has]),
         "Combined (trained)": np.hstack([img, txt, has])}

    # Reference only (not deployable): the same models on human-typed captions instead of OCR.
    # The gap to the OCR versions is what better OCR could gain at most.
    ocr_cer = None
    if "true_text" in df.columns:
        df["true_text"] = df["true_text"].fillna("").astype(str)
        ttxt = true_text_features(df, preprocess=preprocess_text)
        thas = (df["true_text"].str.strip().str.len() > 0).values.astype(float)[:, None]
        X["Text only (human captions, reference)"] = np.hstack([ttxt, thas])
        X["Combined (human captions, reference)"] = np.hstack([img, ttxt, thas])
        ocr_cer = ocr_error_rates(df)
        print("OCR character error rate vs human captions:", json.dumps(ocr_cer))

    rows, preds, saved = [], {}, {}

    # 1. zero-shot CLIP
    t = best_threshold(y_all[va], zs[va])
    rows.append({"model": "Zero-shot CLIP", "trained": "no", **metrics(y_all[te], zs[te], t)})
    preds["Zero-shot CLIP"] = zs

    # 2. current text path
    if not args.skip_current_text:
        cur = current_text_scores(df)
        t = best_threshold(y_all[va], cur[va])
        rows.append({"model": "Text only (current app)", "trained": "no", **metrics(y_all[te], cur[te], t)})
        rows.append({"model": "Text only (current app, cutoff 0.8)", "trained": "no",
                     **metrics(y_all[te], cur[te], config.OFFENSIVE_THRESHOLD)})
        preds["Text only (current app)"] = cur

    # 3-5. trained classifiers
    for name, feats in X.items():
        clf, t, C = fit_lr(feats[tr], y_all[tr], feats[va], y_all[va])
        p = clf.predict_proba(feats)[:, 1]
        rows.append({"model": name, "trained": "yes", **metrics(y_all[te], p[te], t)})
        preds[name] = p
        saved[name] = (clf, t, C)

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, "meme_comparison.csv"), index=False)
    print("\nTEST RESULTS (cutoffs chosen on validation)\n" + table.to_string(index=False))

    # save the combined model for the live app
    clf, thr, C = saved["Combined (trained)"]
    import joblib
    joblib.dump({"model": clf, "threshold": float(thr), "C": C,
                 "features": "clip_image(512) | text_vector | has_text",
                 "clip_model": getattr(config, "CLIP_MODEL", "openai/clip-vit-base-patch32"),
                 "text_model": config.ACTIVE_MODEL,
                 "trained_on": int(tr.sum()), "date": datetime.now().isoformat(timespec="seconds")},
                os.path.join(MODEL_DIR, "meme_classifier.joblib"))
    print(f"\nSaved combined model -> {MODEL_DIR}/meme_classifier.joblib (cutoff {thr:.3f})")

    # confusion matrices
    cms = {"Combined (trained)": confusion_matrix(y_all[te], preds["Combined (trained)"][te] >= thr)}
    if "Text only (current app)" in preds:
        cms["Text-only current app"] = confusion_matrix(
            y_all[te], preds["Text only (current app)"][te] >= config.OFFENSIVE_THRESHOLD)

    # breakdowns on the test set
    breakdown = {}
    test_df = df[te].copy()
    test_df["p_combined"] = preds["Combined (trained)"][te]
    for col in [c for c in ("script", "kind", "language") if c in test_df.columns]:
        breakdown[col] = {}
        for val, part in test_df.groupby(col):
            yy = (part["label"] == "offensive").astype(int).values
            if len(part) >= 10 and 0 < yy.sum() < len(yy):
                breakdown[col][val] = {"n": int(len(part)), **metrics(yy, part["p_combined"].values, thr)}

    # learning curve (combined), 3 random subsets per size
    curve = []
    Xc = X["Combined (trained)"]
    tr_idx = np.nonzero(tr)[0]
    for frac in (0.25, 0.5, 0.75, 1.0):
        f1s = []
        for seed in (0, 1, 2) if frac < 1 else (0,):
            rng = np.random.default_rng(seed)
            sub = rng.choice(tr_idx, size=max(20, int(len(tr_idx) * frac)), replace=False)
            if len(np.unique(y_all[sub])) < 2:
                continue
            c2 = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Xc[sub], y_all[sub])
            t2 = best_threshold(y_all[va], c2.predict_proba(Xc[va])[:, 1])
            f1s.append(f1_score(y_all[te], c2.predict_proba(Xc[te])[:, 1] >= t2, average="macro", zero_division=0))
        curve.append({"train_images": int(len(tr_idx) * frac), "f1_mean": round(float(np.mean(f1s)), 4),
                      "f1_std": round(float(np.std(f1s)), 4)})
    print("\nLearning curve:", curve)

    # errors for analysis
    test_df["predicted"] = np.where(test_df["p_combined"] >= thr, "offensive", "not_offensive")
    errs = test_df[test_df["predicted"] != test_df["label"]]
    errs[["image_path", "label", "predicted", "p_combined", "ocr_text", "script", "kind"]].to_csv(
        os.path.join(RESULTS, "meme_test_errors.csv"), index=False, encoding="utf-8")

    with open(os.path.join(RESULTS, "meme_results.json"), "w", encoding="utf-8") as f:
        json.dump({"splits": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
                   "results": rows, "combined_C": C, "combined_threshold": float(thr),
                   "confusion_matrices": {k: v.tolist() for k, v in cms.items()},
                   "breakdown": breakdown, "learning_curve": curve, "ocr_cer": ocr_cer,
                   "date": datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    plot_all(table[~table["model"].str.contains("cutoff 0.8")], cms, curve)
    print(f"\nFigures and tables written to {RESULTS}/ ; {len(errs)} test mistakes in meme_test_errors.csv")


if __name__ == "__main__":
    main()
