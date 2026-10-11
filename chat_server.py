"""
chat_server.py  —  Flask backend for the WhatsApp-style Malayalam chat app.

Endpoints:
  POST /api/send       — classify a message and store it
  GET  /api/messages   — retrieve full message history
  POST /api/feedback   — mark a message as hate speech → appends to training CSV
  POST /api/classify   — user-classify a message as hate_speech / not_hate_speech
"""

import csv
import os
import uuid
from datetime import datetime

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import pandas as pd
from flask import Flask, request, jsonify, make_response, send_file
from preprocessing import preprocess_text, BASE_SLURS
from flask_socketio import SocketIO
from transformers import pipeline
import re
import signal
import sys

# Fix Windows console encoding — allows printing Malayalam/Unicode characters
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
import subprocess
import json
import tempfile

# Ensure winget's actual ffmpeg binary folder is in PATH
ffmpeg_bin = r"C:\Users\basti\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin"
if ffmpeg_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] += os.pathsep + ffmpeg_bin

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False
socketio = SocketIO(app, cors_allowed_origins="*")

# Manual CORS handler — needed because file:// sends Origin: null
# which Flask-CORS doesn't handle properly with wildcards
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response

@app.before_request
def handle_options():
    if request.method == "OPTIONS":
        resp = make_response("", 200)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return resp

DATASET_PATH = os.path.join(os.path.dirname(__file__), "datasets", "mal_full_offensive_train.csv")
FEEDBACK_LOG  = os.path.join(os.path.dirname(__file__), "datasets", "feedback_log.csv")
# Dynamically protect the names of logged-in users from AI bias
ACTIVE_USERNAMES = set()
MODEL_DIR     = os.path.join(os.path.dirname(__file__), "finetuned_model")

# Also let's keep a history of real user messages for potential later analysis
# (Ensure we never store PII. Just anonymous text + labels)
USER_CHAT_DATASET = os.path.join(os.path.dirname(__file__), "datasets", "user_chat_dataset.csv")

# Load existing chat texts to prevent duplication
saved_chat_texts = set()
if os.path.exists(USER_CHAT_DATASET):
    with open(USER_CHAT_DATASET, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if row:
                saved_chat_texts.add(row[0])

# Load User Overrides (Whitelist) from the training dataset
USER_OVERRIDES = {}
if os.path.exists(DATASET_PATH):
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) >= 3 and row[2] in ("user_classify", "feedback"):
                USER_OVERRIDES[row[0].strip().lower()] = row[1]

# In-memory message store  {id: message_dict}
messages: dict = {}
message_order: list = []   # keeps insertion order

CHAT_HISTORY_FILE = os.path.join(os.path.dirname(__file__), "chat_history.json")

def load_chat_history():
    if os.path.exists(CHAT_HISTORY_FILE):
        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
                for msg in history:
                    messages[msg["id"]] = msg
                    message_order.append(msg["id"])
        except Exception as e:
            print(f"Error loading chat history: {e}")

def save_chat_history():
    history = [messages[mid] for mid in message_order]
    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

load_chat_history()

# ─────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────
from config import ACTIVE_MODEL as MODEL_DIR

print("Loading pre-trained model for chat evaluation...")
classifier = pipeline("text-classification", model=MODEL_DIR, top_k=None)
print("Model loaded successfully!")

print("Loading Whisper STT model (faster-whisper)...")
try:
    from faster_whisper import WhisperModel
    whisper_stt = WhisperModel("./vegam-model", device="auto", compute_type="int8")
    print("Whisper model loaded successfully!")
except Exception as e:
    print(f"Error loading Whisper model: {e}")
    whisper_stt = None

SAFE_LABELS = {"Not_offensive", "Not_in_intended_language"}

LABEL_META = {
    "Not_offensive":           {"display": "Safe",                  "severity": "safe"},
    "Not_in_intended_language":{"display": "Not Malayalam",         "severity": "safe"},
    "Off_target_group":        {"display": "Group Hate Speech",     "severity": "high"},
    "Profanity":               {"display": "Profanity / Vulgarity", "severity": "high"},
    "Off_target_ind":          {"display": "Personal Attack",       "severity": "high"},
}

import chromadb
from chromadb.utils import embedding_functions

# --- Connect to ChromaDB Semantic Search ---
print("Connecting to ChromaDB Semantic Search Index...")
try:
    chroma_client = chromadb.PersistentClient(path="./chroma_data")
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    chroma_collection = chroma_client.get_collection(name="safechat_history", embedding_function=sentence_transformer_ef)
    print(f"ChromaDB connected! Indexed sentences: {chroma_collection.count()}")
except Exception as e:
    print(f"Warning: Could not connect to ChromaDB: {e}")
    chroma_collection = None
# -------------------------------

def classify(text: str, is_audio: bool = False) -> dict:
    """Run the model and return a structured result dict."""
    raw_text = text.strip().lower()
    
    # 1. Check User Override Cache (Instant Bypass)
    if raw_text in USER_OVERRIDES:
        forced_label = USER_OVERRIDES[raw_text]
        print(f"Bypassing AI -> User Override Cache hit for '{raw_text}': {forced_label}")
        is_offensive = forced_label != "Not_offensive"
        meta = LABEL_META.get(forced_label, {"display": forced_label, "severity": "high" if is_offensive else "safe"})
        return {
            "label": forced_label,
            "label_display": meta["display"],
            "offensive_score": 1.0 if is_offensive else 0.0,
            "safe_score": 0.0 if is_offensive else 1.0,
            "is_offensive": is_offensive,
            "bucket": meta["severity"],
            "all_scores": {forced_label: 1.0}
        }

    # 1.2 Hardcoded bypass for 'nallavan' and variants to prevent ChromaDB false positives
    if re.search(r'\bnalla(?:van|vanee|vana|vane|vanallee|vanalee|vanale|kutti)?\b', raw_text):
        print(f"Bypassing AI & ChromaDB -> Hardcoded safe hit for '{raw_text}'")
        return {
            "label": "Not_offensive",
            "label_display": "Safe",
            "offensive_score": 0.0,
            "safe_score": 1.0,
            "is_offensive": False,
            "bucket": "safe",
            "all_scores": {"Not_offensive": 1.0}
        }

    # 1.3 Preprocess text before semantic search
    # We now send BOTH text and audio through preprocessing so punctuation is stripped
    processed_text = preprocess_text(text)
    if is_audio:
        print(f"Voice input processed: '{text}' -> '{processed_text}'")
    else:
        print(f"Text input processed: '{text}' -> '{processed_text}'")

    # 1.5 Check ChromaDB (Semantic Search Bypass)
    if chroma_collection is not None:
        try:
            chroma_results = chroma_collection.query(
                query_texts=[processed_text],
                n_results=1
            )
            # In ChromaDB with cosine space, distance = 1 - cosine_similarity.
            # So a distance < 0.05 means > 95% similarity (a nearly exact match).
            distances = chroma_results.get('distances', [[1.0]])[0]
            metadatas = chroma_results.get('metadatas', [[{}]])[0]
            
            if distances and distances[0] < 0.05:
                best_label = metadatas[0].get('label', 'Not_offensive')
                print(f"Bypassing AI -> ChromaDB Semantic Search hit! Distance: {distances[0]:.3f}, Label: {best_label}")
                
                is_offensive = best_label != "Not_offensive"
                meta = LABEL_META.get(best_label, {"display": best_label, "severity": "high" if is_offensive else "safe"})
                return {
                    "label": best_label,
                    "label_display": meta["display"],
                    "offensive_score": 1.0 if is_offensive else 0.0,
                    "safe_score": 0.0 if is_offensive else 1.0,
                    "is_offensive": is_offensive,
                    "bucket": meta["severity"],
                    "all_scores": {best_label: 1.0}
                }
        except Exception as e:
            print(f"ChromaDB Query Error: {e}")

    # 2. Normal AI Pipeline

    # Intercept single safe words
    if processed_text.strip() == "friend":
        return {
            "label": "Not_offensive", 
            "label_display": "Safe",
            "offensive_score": 0.0,
            "safe_score": 1.0,
            "is_offensive": False,
            "bucket": "safe",
            "all_scores": {"Not_offensive": 1.0}
        }

    # Protect safe words/names from AI bias by replacing them with a neutral token
    from preprocessing import SAFE_EXCEPTIONS
    
    ai_input_text = processed_text
    
    # Food Context Gating: protect 'poori' when talking about food
    FOOD_WORDS = [
        "kadala", "curry", "kizhangu", "masala", "bhakshanam", "food", 
        "kazhich", "kazich", "kazik", "kazhikan", "chappathi", "dosa", 
        "idli", "vada", "uchak", "ravile", "rathri", "breakfast", "lunch", "dinner", "tinnu", "thinnu"
    ]
    if re.search(r'\bpoor[iy]*\b', ai_input_text):
        if any(food in ai_input_text for food in FOOD_WORDS):
            ai_input_text = re.sub(r'\bpoor[iy]*\b', 'friend', ai_input_text)
            print(f"Food Context Gating triggered! Neutralized 'poori' -> '{ai_input_text}'")
    for safe_word in SAFE_EXCEPTIONS:
        ai_input_text = re.sub(rf'\b{re.escape(safe_word)}\b', 'friend', ai_input_text)
        
    for active_user in ACTIVE_USERNAMES:
        if active_user:
            ai_input_text = re.sub(rf'\b{re.escape(active_user)}\b', 'friend', ai_input_text)

    model_input = ai_input_text
    raw = classifier(model_input)
    results = raw[0] if (raw and isinstance(raw[0], list)) else raw

    safe_score      = sum(r["score"] for r in results if r["label"] in SAFE_LABELS)
    offensive_score = 1.0 - safe_score
    
    # ── Keyword Gating (Slur Catch-all) ──
    # If a known slur survives preprocessing but the AI misses it due to bias,
    # force the offensive score high. (Applies to BOTH text and audio)
    words = ai_input_text.split()
    is_slur_found = False
    
    for slur in BASE_SLURS:
        pattern = r"(?:^|\s|\b)" + r"\s*".join([re.escape(c) + "+" for c in slur]) + r"(?:$|\s|\b)"
        if re.search(pattern, ai_input_text):
            is_slur_found = True
            break
                
        if is_slur_found:
            if offensive_score < 0.8:
                print(f"Keyword Gating triggered! Forced Profanity for text containing slur: {processed_text}")
                offensive_score = 0.99
                safe_score = 0.01
                results = [{"label": "Profanity", "score": 0.99}, {"label": "Not_offensive", "score": 0.01}]

    is_offensive = offensive_score > 0.8  # Increased threshold to 80% to maximize precision and reduce false positives

    # If keyword gating fired, force the top label to Profanity
    if offensive_score == 0.99:
        top = {"label": "Profanity", "score": 0.99}
    else:
        top = max(results, key=lambda r: r["score"])
        
    meta = LABEL_META.get(top["label"], {"display": top["label"], "severity": "unknown"})

    # Determine UI severity bucket
    if not is_offensive:
        bucket = "safe"
    elif offensive_score < 0.80:
        bucket = "mild"
    elif offensive_score < 0.95:
        bucket = "high"
    else:
        bucket = "extreme"

    return {
        "label":           top["label"],
        "label_display":   meta["display"],
        "offensive_score": round(offensive_score, 4),
        "safe_score":      round(safe_score, 4),
        "is_offensive":    is_offensive,
        "bucket":          bucket,
        "all_scores":      {r["label"]: round(r["score"], 4) for r in results},
    }


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return send_file("chat.html")


@app.route("/api/send", methods=["POST"])
def send_message():
    """
    Body JSON:
      { "text": "...", "sender": "me" | "other", "username": "Alice", "is_audio": boolean }
    Returns the full message object including classification.
    """
    data     = request.get_json(force=True)
    text     = data.get("text", "").strip()
    client_id = data.get("client_id", "unknown")
    username = data.get("username", "Guest").strip()
    is_audio = data.get("is_audio", False)
    guard_on = data.get("guard_on", True)
    
    if username and username.lower() != "guest":
        ACTIVE_USERNAMES.add(username.lower())

    if not text:
        return jsonify({"error": "empty text"}), 400

    if guard_on:
        result = classify(text, is_audio=is_audio)
    else:
        result = {
            "label": "Not_offensive",
            "offensive_score": 0.0,
            "is_offensive": False,
            "bucket": "safe",
            "transliterated": text
        }
    
    # Save user chat without duplication
    if text not in saved_chat_texts:
        with open(USER_CHAT_DATASET, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow([text, result["label"], "user_chat"])
        saved_chat_texts.add(text)

    msg = {
        "id":         str(uuid.uuid4()),
        "text":       text,
        "client_id":  client_id,
        "username":   username,
        "timestamp":  datetime.now().strftime("%H:%M"),
        "date":       datetime.now().isoformat(),
        "revealed":   False,
        "reported":   False,
        "is_audio":   is_audio,
        **result,
    }

    messages[msg["id"]] = msg
    message_order.append(msg["id"])

    save_chat_history()

    # Broadcast to all connected clients so they see it instantly
    socketio.emit('new_message', msg)

    return jsonify(msg), 200


@app.route("/api/messages", methods=["GET"])
def get_messages():
    """Return all messages in chronological order."""
    return jsonify([messages[mid] for mid in message_order]), 200


@app.route("/api/feedback", methods=["POST"])
def feedback():
    """
    Mark a message as confirmed hate speech.
    Appends it to the training dataset CSV so future retraining benefits.

    Body JSON:  { "message_id": "...", "correct_label": "Profanity" }
    """
    data       = request.get_json(force=True)
    mid        = data.get("message_id")
    user_label = data.get("correct_label", "Offensive_Untargetede")

    if mid not in messages:
        return jsonify({"error": "message not found"}), 404

    msg = messages[mid]
    msg["reported"] = True

    text = msg["text"]

    # 1. Append to the main training CSV
    with open(DATASET_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([text, user_label, "feedback"])
        
    # Instant Cache Update
    USER_OVERRIDES[text.strip().lower()] = user_label

    # 2. Append to a separate feedback log for auditing
    with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            mid,
            text,
            user_label,
            msg.get("offensive_score", ""),
            msg.get("label", ""),
        ])
        
    # 3. Inject into ChromaDB in Real-Time
    if chroma_collection is not None:
        try:
            doc_id = f"feedback_{mid}"
            chroma_collection.add(
                documents=[text],
                metadatas=[{"label": user_label}],
                ids=[doc_id]
            )
            print(f"Injected new feedback into ChromaDB: {text} -> {user_label}")
        except Exception as e:
            print(f"Failed to inject into ChromaDB: {e}")

    save_chat_history()

    return jsonify({"status": "ok", "message": "Feedback saved to dataset"}), 200


@app.route("/api/classify", methods=["POST", "OPTIONS"])
def classify_message():
    """
    User-classify a message as 'hate_speech' or 'not_hate_speech'.
    This labels the message and appends it to the training CSV + feedback log.

    Body JSON:  { "message_id": "...", "classification": "hate_speech" | "not_hate_speech" }
    """
    data           = request.get_json(force=True)
    mid            = data.get("message_id")
    classification = data.get("classification", "").strip().lower()

    if mid not in messages:
        return jsonify({"error": "message not found"}), 404

    if classification not in ("hate_speech", "not_hate_speech"):
        return jsonify({"error": "classification must be 'hate_speech' or 'not_hate_speech'"}), 400

    msg = messages[mid]
    msg["user_classification"] = classification

    # Map to training label
    train_label = "Offensive_Untargetede" if classification == "hate_speech" else "Not_offensive"

    # 1. Append to the main training CSV
    with open(DATASET_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([msg["text"], train_label, "user_classify"])
        
    # Instant Cache Update
    USER_OVERRIDES[msg["text"].strip().lower()] = train_label

    # 2. Append to separate feedback log for auditing
    with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            mid,
            msg["text"],
            train_label,
            msg.get("offensive_score", ""),
            msg.get("label", ""),
            f"user_classify:{classification}",
        ])
        
    # 3. Inject into ChromaDB in Real-Time
    if chroma_collection is not None:
        try:
            doc_id = f"classify_{mid}"
            chroma_collection.add(
                documents=[msg["text"]],
                metadatas=[{"label": train_label}],
                ids=[doc_id]
            )
            print(f"Injected new classification into ChromaDB: {msg['text']} -> {train_label}")
        except Exception as e:
            print(f"Failed to inject into ChromaDB: {e}")

    save_chat_history()

    return jsonify({
        "status": "ok",
        "classification": classification,
        "message": f"Classified as {classification} and saved to dataset"
    }), 200


@app.route("/api/reveal", methods=["POST"])
def reveal():
    """Toggle the 'revealed' flag so the UI can show blurred content."""
    data = request.get_json(force=True)
    mid  = data.get("message_id")
    if mid not in messages:
        return jsonify({"error": "not found"}), 404
    messages[mid]["revealed"] = not messages[mid]["revealed"]
    save_chat_history()
    return jsonify({"status": "ok", "revealed": messages[mid]["revealed"]}), 200


@app.route("/api/stats", methods=["GET"])
def stats():
    """Quick summary stats for the dashboard badge."""
    total     = len(messages)
    offensive = sum(1 for m in messages.values() if m.get("is_offensive", False))
    reported  = sum(1 for m in messages.values() if m.get("reported", False))
    classified_hate     = sum(1 for m in messages.values() if m.get("user_classification") == "hate_speech")
    classified_not_hate = sum(1 for m in messages.values() if m.get("user_classification") == "not_hate_speech")
    return jsonify({
        "total":               total,
        "offensive":           offensive,
        "safe":                total - offensive,
        "reported":            reported,
        "classified_hate":     classified_hate,
        "classified_not_hate": classified_not_hate,
    }), 200


@app.route("/api/transcribe", methods=["POST"])
def transcribe_audio():
    """Transcribes an uploaded audio blob using Whisper."""
    if whisper_stt is None:
        return jsonify({"error": "Whisper model not loaded on server."}), 500

    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    if audio_file.filename == "":
        return jsonify({"error": "Empty audio file"}), 400

    # Save to a temporary file for Whisper to read
    fd, tmp_path = tempfile.mkstemp(suffix=".webm")
    os.close(fd)
    
    try:
        audio_file.save(tmp_path)
        # Run Whisper inference
        segments, info = whisper_stt.transcribe(tmp_path, beam_size=5)
        transcribed_text = "".join([segment.text for segment in segments]).strip()
        
        # ─────────────────────────────────────────────
        # Whisper Hallucination Filter
        # ─────────────────────────────────────────────
        # Whisper often hallucinates looping text (e.g., "കോട്ട്ട്ട്ട്ട്ട്...") during pure silence or static.
        # If the text is abnormally long but contains very few unique characters, squash it.
        if len(transcribed_text) > 15 and len(set(transcribed_text)) < 8:
            print(f"[Whisper] Suppressed silence hallucination: {transcribed_text}")
            transcribed_text = ""
            
        return jsonify({"status": "ok", "text": transcribed_text}), 200
    except Exception as e:
        print(f"Whisper transcription error: {e}")
        return jsonify({"error": "Failed to transcribe audio"}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
@app.route("/api/current_model", methods=["GET"])
def current_model():
    """Return the currently loaded model directory."""
    return jsonify({"model": MODEL_DIR}), 200

@app.route("/api/switch_model", methods=["POST", "OPTIONS"])
def switch_model():
    """Switch the active model dynamically."""
    data = request.get_json(force=True)
    new_model = data.get("model", "./finetuned_model")
    
    global classifier, MODEL_DIR
    try:
        print(f"Switching model to: {new_model}...")
        classifier = pipeline("text-classification", model=new_model, top_k=None)
        MODEL_DIR = new_model
        print("Model switched successfully!")
        return jsonify({"status": "ok", "message": f"Model switched to {new_model}"}), 200
    except Exception as e:
        print(f"Error switching model: {e}")
        return jsonify({"error": str(e)}), 500

def graceful_shutdown(signum, frame):
    print("\n\n[SafeChat Server] Received shutdown signal (Ctrl+C).")
    print("[SafeChat Server] All datasets (Memory) are already safely flushed to disk.")
    
    try:
        ans = input("\nDo you want to export/update the AI Brain with the latest memory before closing? (y/n): ")
        if ans.lower().strip() == 'y':
            print("[SafeChat Server] Starting Brain Export. DO NOT close this window!")
            subprocess.run(["python", "update_brain.py"])
        else:
            print("Skipping Brain Export. Exiting immediately.")
    except Exception:
        print("\nExiting.")
        
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, graceful_shutdown)
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Booting chat server with WebSockets at http://127.0.0.1:5000")
    print("Open chat.html in your browser to start chatting.\n")
    # Disabled the auto-reloader because it is randomly triggering when background apps touch Python files
    socketio.run(app, host="0.0.0.0", port=5000, debug=True, use_reloader=False)
