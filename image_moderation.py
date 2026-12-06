"""
image_moderation.py
-------------------
Moderation for memes and stickers. Used by chat_server.py (/api/send_image) and by the
training / evaluation scripts, so the live app and the experiments share one pipeline.

Pipeline for one image:
  1. normalise()      any photo / GIF / sticker -> 1..4 RGB frames
  2. hash_lookup()    reported images are blocked at once (perceptual hash, survives resizing)
  3. read_captions()  caption text with Surya (ocr_service.py) or Tesseract, then the normal text classifier
  4. visual check     trained meme model if present (Phase 3), else zero-shot CLIP + NSFW model
  5. decision         highest offensive score vs the configured cutoffs, plus which check decided

Heavy models (CLIP, NSFW, meme classifier) load lazily the first time an image arrives.
"""

import json
import os
import subprocess
import tempfile
from datetime import datetime

import numpy as np
from PIL import Image, ImageSequence

import config

try:
    import imagehash
except ImportError:  # hash blocklist simply switches off
    imagehash = None

try:
    import pytesseract
    if getattr(config, "TESSERACT_CMD", "") and os.path.exists(config.TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    if getattr(config, "TESSDATA_DIR", "") and os.path.isdir(config.TESSDATA_DIR):
        os.environ["TESSDATA_PREFIX"] = config.TESSDATA_DIR
except ImportError:
    pytesseract = None

try:
    import cv2
except ImportError:
    cv2 = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HASH_DB = os.path.join(BASE_DIR, "datasets", "image_hashes.json")

# Zero-shot CLIP prompts. Offensive prompts first; their probabilities are summed.
CLIP_OFFENSIVE_PROMPTS = [
    "an obscene or vulgar hand gesture",
    "a sexually explicit or nude image",
    "a hateful or racist symbol",
    "a meme insulting or humiliating a person",
    "a violent or gory image",
]
CLIP_SAFE_PROMPTS = [
    "a normal funny meme",
    "a scene from a movie with a caption",
    "a cute cartoon sticker",
    "an ordinary photo of people",
    "a picture of food, animals or nature",
]

MAX_FRAMES = 4
VIDEO_EXT = {".webm", ".mp4", ".mov", ".mkv"}


# ─────────────────────────────────────────────
# 1. Normalise
# ─────────────────────────────────────────────
def _sample(seq, n):
    if len(seq) <= n:
        return list(seq)
    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return [seq[i] for i in idx]


def normalise(path: str) -> list:
    """Return up to MAX_FRAMES RGB PIL images for a photo, GIF, webp sticker or video sticker."""
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXT:
        return _video_frames(path)
    img = Image.open(path)
    frames = []
    if getattr(img, "is_animated", False):
        all_frames = [f.copy() for f in ImageSequence.Iterator(img)]
        frames = _sample(all_frames, MAX_FRAMES)
    else:
        frames = [img]
    out = []
    for f in frames:
        f = f.convert("RGBA")
        bg = Image.new("RGBA", f.size, (255, 255, 255, 255))  # stickers are transparent: put on white
        out.append(Image.alpha_composite(bg, f).convert("RGB"))
    return out


def _video_frames(path: str) -> list:
    """Video stickers (.webm): pull MAX_FRAMES evenly spaced frames with ffmpeg."""
    tmp = tempfile.mkdtemp()
    try:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", path, "-vf", "fps=2", "-frames:v", "12",
             os.path.join(tmp, "f_%02d.png")],
            check=True, timeout=30)
        files = sorted(os.listdir(tmp))
        return [Image.open(os.path.join(tmp, f)).convert("RGB") for f in _sample(files, MAX_FRAMES)]
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


# ─────────────────────────────────────────────
# 2. Perceptual-hash blocklist
# ─────────────────────────────────────────────
class HashBlocklist:
    def __init__(self, path=HASH_DB, max_distance=8):
        self.path = path
        self.max_distance = max_distance
        self.items = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.items = json.load(f)
        self._hashes = [imagehash.hex_to_hash(i["hash"]) for i in self.items] if imagehash else []

    def lookup(self, img):
        """Return the stored entry if a near-identical image was reported, else None."""
        if not imagehash or not self._hashes:
            return None
        h = imagehash.phash(img)
        dists = [h - k for k in self._hashes]
        best = int(np.argmin(dists))
        return self.items[best] if dists[best] <= self.max_distance else None

    def add(self, img, label, note=""):
        if not imagehash:
            return
        h = imagehash.phash(img)
        self.items.append({"hash": str(h), "label": label, "note": note,
                           "added": datetime.now().isoformat(timespec="seconds")})
        self._hashes.append(h)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=1)


# ─────────────────────────────────────────────
# 3. OCR
# ─────────────────────────────────────────────
def _ocr_candidates(img):
    """Several black-on-white versions of the image; the OCR keeps whichever reads best.
      white_text  - meme captions: bright, colourless letters (usually with a dark outline)
      dark_text   - black captions on a white strip
      otsu        - general fallback
    """
    rgb = np.array(img.convert("RGB"))
    if cv2 is None:
        return [Image.fromarray(rgb).convert("L")]
    scale = 2 if max(rgb.shape[:2]) < 1200 else 1
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((2, 2), np.uint8)

    white = ((hsv[..., 2] > 200) & (hsv[..., 1] < 45)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
    dark = ((hsv[..., 2] < 60)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)

    g = 255 - gray if gray.mean() < 127 else gray
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return [Image.fromarray(255 - white), Image.fromarray(255 - dark), Image.fromarray(otsu)]


def _clean_token(w):
    """Keep real words: at least 2 letters (Latin or Malayalam), mostly letters, and for Malayalam
    at least one full syllable (a vowel, or a consonant not silenced by a virama), which drops
    the common OCR junk like 'ക്' read from background texture."""
    letters = sum(ch.isalpha() or "\u0D00" <= ch <= "\u0D7F" for ch in w)
    if letters < 2 or letters < 0.6 * len(w):
        return False
    mal = [ch for ch in w if "\u0D00" <= ch <= "\u0D7F"]
    if mal and len(mal) >= len(w) / 2:
        for i, ch in enumerate(w):
            if "\u0D05" <= ch <= "\u0D14" or "\u0D7A" <= ch <= "\u0D7F":   # vowel or chillu
                return True
            if "\u0D15" <= ch <= "\u0D39" and (i + 1 == len(w) or w[i + 1] != "\u0D4D"):
                return True
        return False
    return True


# Tesseract writes chillu letters in the old form (consonant + virama + ZWJ). Convert to the
# atomic chillu characters the text model saw in training, and drop stray joiners.
_CHILLU = {"ണ്‍": "ൺ", "ന്‍": "ൻ", "ര്‍": "ർ", "ല്‍": "ൽ", "ള്‍": "ൾ", "ക്‍": "ൿ"}


def normalise_malayalam(text: str) -> str:
    for old, new in _CHILLU.items():
        text = text.replace(old, new)
    return text.replace("‍", "").replace("‌", "").strip()


def _tesseract(img, lang, psm, min_conf):
    data = pytesseract.image_to_data(img, lang=lang, config=f"--psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for w, c in zip(data["text"], data["conf"]):
        c = float(c)
        w = w.strip().strip(".,:;!?'\"‘’“”()[]{}|")
        if w and c >= min_conf and _clean_token(w):
            words.append(w)
            confs.append(c)
    return normalise_malayalam(" ".join(words)), confs


def ocr(img, min_conf=60):
    """Read the caption. Returns (text, mean_confidence 0-100).
    Tries each cleaned version of the image with both language orders and keeps the read
    with the most confident real words in total."""
    if pytesseract is None:
        return "", 0.0
    best_text, best_confs = "", []
    for prepared in _ocr_candidates(img):
        for lang in ("mal+eng", "eng+mal"):
            text, confs = _tesseract(prepared, lang, 6, min_conf)
            if sum(confs) > sum(best_confs):
                best_text, best_confs = text, confs
    if not best_text:  # nothing found as a block: try sparse-text mode once
        text, confs = _tesseract(_ocr_candidates(img)[0], "mal+eng", 11, min_conf)
        best_text, best_confs = text, confs
    return best_text, (float(np.mean(best_confs)) if best_confs else 0.0)


# Surya OCR runs as a separate local service (ocr_service.py, its own Python environment).
_surya_down_until = 0.0


def surya_ocr(images):
    """List of caption texts from the Surya service, or None if it is not reachable."""
    global _surya_down_until
    import base64
    import io
    import time
    import urllib.request
    if time.time() < _surya_down_until:
        return None
    encoded = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, "PNG")
        encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    url = getattr(config, "SURYA_URL", "http://127.0.0.1:5055") + "/ocr"
    req = urllib.request.Request(url, data=json.dumps({"images": encoded}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=getattr(config, "SURYA_TIMEOUT", 60)) as resp:
            return [r["text"] for r in json.loads(resp.read())["results"]]
    except Exception as e:
        print(f"Surya OCR service not available ({e}); using Tesseract for the next minute.")
        _surya_down_until = time.time() + 60
        return None


def read_captions(frames):
    """Caption text per frame and the engine that read it ("surya" or "tesseract").
    Surya when config.OCR_ENGINE == "surya" and the service answers, else Tesseract."""
    if getattr(config, "OCR_ENGINE", "tesseract") == "surya":
        texts = surya_ocr(frames)
        if texts is not None:
            return texts, "surya"
    return [ocr(f)[0] for f in frames], "tesseract"


# ─────────────────────────────────────────────
# 4. Visual models (loaded on first use)
# ─────────────────────────────────────────────
_models = {}


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_clip():
    if "clip" not in _models:
        from transformers import CLIPModel, CLIPProcessor
        name = getattr(config, "CLIP_MODEL", "openai/clip-vit-base-patch32")
        model = CLIPModel.from_pretrained(name).to(_device()).eval()
        proc = CLIPProcessor.from_pretrained(name)
        _models["clip"] = (model, proc)
    return _models["clip"]


def clip_image_features(images):
    """L2-normalised CLIP image vectors, shape (n, 512)."""
    import torch
    model, proc = get_clip()
    with torch.no_grad():
        inputs = proc(images=images, return_tensors="pt").to(_device())
        feats = model.get_image_features(**inputs)
        if not torch.is_tensor(feats):       # transformers 5.x returns an output object
            feats = feats.pooler_output      # = projected image embedding (512)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()


def clip_zero_shot(images):
    """Offensive probability per image from the prompt lists (sum over offensive prompts)."""
    import torch
    model, proc = get_clip()
    prompts = CLIP_OFFENSIVE_PROMPTS + CLIP_SAFE_PROMPTS
    with torch.no_grad():
        inputs = proc(text=prompts, images=images, return_tensors="pt", padding=True).to(_device())
        probs = model(**inputs).logits_per_image.softmax(dim=-1).cpu().numpy()
    return probs[:, :len(CLIP_OFFENSIVE_PROMPTS)].sum(axis=1)


def nsfw_scores(images):
    if "nsfw" not in _models:
        from transformers import pipeline
        name = getattr(config, "NSFW_MODEL", "Falconsai/nsfw_image_detection")
        _models["nsfw"] = pipeline("image-classification", model=name,
                                   device=0 if _device() == "cuda" else -1)
    out = _models["nsfw"](images)
    return np.array([next((r["score"] for r in res if r["label"].lower() == "nsfw"), 0.0) for res in out])


def get_text_encoder(model_path=None):
    """Encoder of a text model (classification head dropped) for OCR-text vectors.
    model_path defaults to the active text model; a trained meme model passes the one it was trained with."""
    model_path = model_path or config.ACTIVE_MODEL
    key = f"text_enc:{model_path}"
    if key not in _models:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path)
        enc = AutoModel.from_pretrained(model_path).to(_device()).eval()
        _models[key] = (tok, enc)
    return _models[key]


def text_features(texts, model_path=None):
    """Mean-pooled, L2-normalised vectors for OCR texts, shape (n, hidden). Empty text -> zeros."""
    import torch
    tok, enc = get_text_encoder(model_path)
    safe = [t if t.strip() else "[EMPTY]" for t in texts]
    with torch.no_grad():
        batch = tok(safe, padding=True, truncation=True, max_length=64, return_tensors="pt").to(_device())
        hidden = enc(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vec = (hidden * mask).sum(1) / mask.sum(1)
        vec = vec / vec.norm(dim=-1, keepdim=True)
    vec = vec.cpu().numpy()
    vec[[not t.strip() for t in texts]] = 0.0
    return vec


def combined_features(images, texts, preprocess=None, text_model=None):
    """Feature row used by the trained meme model: [CLIP image (512) | text vector | has_text].
    text_model must be the text model the meme classifier was trained with (stored in its joblib)."""
    if preprocess:
        texts = [preprocess(t) if t else "" for t in texts]
    img = clip_image_features(images)
    txt = text_features(texts, text_model)
    has_text = np.array([[1.0 if t.strip() else 0.0] for t in texts])
    return np.hstack([img, txt, has_text])


def get_meme_model(engine="tesseract"):
    """Trained classifier from train_meme_model.py, or None before Phase 3.
    Each OCR engine has its own model (trained on that engine's captions):
    meme_classifier.joblib (Tesseract) and meme_classifier_surya.joblib (Surya)."""
    key = f"meme_{engine}"
    if key not in _models:
        folder = os.path.join(BASE_DIR, getattr(config, "ACTIVE_MEME_MODEL", "./meme_model"))
        name = "meme_classifier_surya.joblib" if engine == "surya" else "meme_classifier.joblib"
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            path = os.path.join(folder, "meme_classifier.joblib")
        if os.path.exists(path):
            import joblib
            _models[key] = joblib.load(path)  # {"model", "threshold", "features", ...}
        else:
            _models[key] = None
    return _models[key]


# ─────────────────────────────────────────────
# 5. Decision
# ─────────────────────────────────────────────
def _result(score, decided_by, label, display, ocr_text, details):
    thr = config.OFFENSIVE_THRESHOLD
    offensive = score > thr
    if not offensive:
        bucket = "safe"
    elif score < 0.95:
        bucket = "high"
    else:
        bucket = "extreme"
    return {
        "label": label if offensive else "Not_offensive",
        "label_display": display if offensive else "Safe",
        "offensive_score": round(float(score), 4),
        "safe_score": round(1 - float(score), 4),
        "is_offensive": bool(offensive),
        "bucket": bucket,
        "decided_by": decided_by if offensive else "",
        "ocr_text": ocr_text,
        "all_scores": {k: round(float(v), 4) for k, v in details.items()},
    }


class ImageModerator:
    """Wraps the whole pipeline. text_classify = chat_server.classify (text, is_audio) -> dict."""

    def __init__(self, text_classify, preprocess=None):
        self.text_classify = text_classify
        self.preprocess = preprocess
        self.blocklist = HashBlocklist()

    def classify_image(self, path: str) -> dict:
        frames = normalise(path)
        if not frames:
            return _result(0.0, "", "Not_offensive", "Safe", "", {})

        # 2. reported before? block immediately
        for f in frames:
            hit = self.blocklist.lookup(f)
            if hit:
                return _result(1.0, "reported_image", hit.get("label", "Profanity"),
                               "Reported image", "", {"hash_match": 1.0})

        # 3. caption -> existing text path (OCR text is noisy like voice, hence is_audio=True)
        texts, engine = read_captions(frames)
        caption = max(texts, key=len)
        text_res = None
        text_score = 0.0
        if len(caption.strip()) >= 2:
            text_res = self.text_classify(caption, is_audio=True)
            text_score = text_res["offensive_score"]

        details = {"caption_text": text_score}

        # 4. picture (the meme model trained on the same OCR engine's captions)
        meme = get_meme_model(engine)
        if meme is not None:
            # The caption vector must come from the text model this meme classifier was trained with,
            # not whichever chat model is active (the classifier only knows that model's vectors).
            X = combined_features(frames, [caption] * len(frames), self.preprocess,
                                  text_model=meme.get("text_model", "./finetuned_model_mbert"))
            meme_score = float(meme["model"].predict_proba(X)[:, 1].max())
            # rescale so the trained cutoff lines up with the shared threshold
            details["meme_model"] = meme_score
            picture_score = _rescale(meme_score, meme["threshold"], config.OFFENSIVE_THRESHOLD)
            picture_source = "meme_model"
        else:
            clip_score = float(clip_zero_shot(frames).max())
            details["clip_zero_shot"] = clip_score
            picture_score = _rescale(clip_score, getattr(config, "CLIP_ZERO_SHOT_THRESHOLD", 0.7),
                                     config.OFFENSIVE_THRESHOLD)
            picture_source = "clip_zero_shot"

        nsfw = float(nsfw_scores(frames).max())
        details["nsfw"] = nsfw
        nsfw_score = _rescale(nsfw, getattr(config, "NSFW_THRESHOLD", 0.8), config.OFFENSIVE_THRESHOLD)

        # 5. the strongest signal decides
        candidates = [
            (text_score, "caption",
             text_res["label"] if text_res else "Profanity",
             "Offensive caption"),
            (picture_score, picture_source, "Offensive_image", "Offensive image"),
            (nsfw_score, "nsfw", "Explicit_image", "Explicit image"),
        ]
        score, by, label, display = max(candidates, key=lambda c: c[0])
        res = _result(score, by, label, display, caption, details)
        res["ocr_engine"] = engine
        return res

    def report(self, path: str, label: str, note=""):
        """Add a reported image (all its frames) to the hash blocklist."""
        for f in normalise(path):
            self.blocklist.add(f, label, note)


def _rescale(score, own_threshold, shared_threshold):
    """Map a score so that its own cutoff lands exactly on the shared cutoff (piecewise linear)."""
    score = float(score)
    if score <= own_threshold:
        return score / own_threshold * shared_threshold if own_threshold > 0 else 0.0
    return shared_threshold + (score - own_threshold) / (1 - own_threshold) * (1 - shared_threshold)
