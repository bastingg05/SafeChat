# config.py — one place for every setting the SafeChat scripts share.
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# TEXT MODEL
# ==========================================
# Folders the server is allowed to load. /api/switch_model only accepts these keys.
AVAILABLE_MODELS = {
    "./finetuned_model": "MuRIL",
    "./finetuned_model_mbert": "mBERT",
}
# The model used across the whole application (must be a key above).
ACTIVE_MODEL = "./finetuned_model_mbert"

# ==========================================
# MEME / STICKER MODERATION
# ==========================================
# "surya": Surya OCR through ocr_service.py (about half Tesseract's error on Malayalam);
# falls back to Tesseract automatically while that service is not running.
OCR_ENGINE = "surya"
SURYA_URL = "http://127.0.0.1:5055"
SURYA_TIMEOUT = 60                  # seconds; the first request after start can be slow
OFFENSIVE_THRESHOLD = 0.8           # shared cutoff for text, voice and images
ACTIVE_MEME_MODEL = "./meme_model"  # trained combined classifier (Phase 3); zero-shot CLIP until it exists
CLIP_MODEL = "openai/clip-vit-base-patch32"
NSFW_MODEL = "Falconsai/nsfw_image_detection"
CLIP_ZERO_SHOT_THRESHOLD = 0.7      # tune on the validation set (Phase 3)
NSFW_THRESHOLD = 0.8

# ==========================================
# EXTERNAL PROGRAMS (Windows paths; leave "" if already on PATH)
# ==========================================
FFMPEG_BIN = r"C:\Users\basti\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin"
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Language files (eng + mal). Kept in a user folder because Program Files needs admin rights.
# Leave "" to use Tesseract's own tessdata folder.
TESSDATA_DIR = r"C:\Users\basti\tessdata"

# ==========================================
# SERVER
# ==========================================
HOST = "127.0.0.1"   # use "0.0.0.0" only when other devices on your network must connect
PORT = 5000
DEBUG = False
# Browsers allowed to call the API. "null" = chat.html opened directly as a file.
ALLOWED_ORIGINS = ["http://127.0.0.1:5000", "http://localhost:5000", "null"]
