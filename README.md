# SafeChat
**Context-Aware Hate Speech Detection Platform for Code Mixed and Malayalam**

SafeChat is an advanced AI-powered moderation system specifically built to detect and filter offensive, toxic, and hate speech in Malayalam and Code-Mixed 

Traditional moderation bots struggle with "Code-Mixed" languages (e.g., Malayalam written in English letters) because they rely on simple keyword blocking. SafeChat solves this by using a deep-learning AI brain (MuRIL) that actually understands the *context* of a sentence, allowing it to differentiate between a friendly slang word and a toxic insult. 

It actively monitors chat rooms (via a Web App or Telegram Bot) and intercepts offensive text and voice notes in real-time.

---

### Key Features
* **Telegram Bot Integration**: Acts as an automated group admin on Telegram, instantly deleting or censoring toxic messages the moment they are sent.
* **Web Chat Interface**: A modern, real-time web application where users can chat safely. The AI acts as a live moderator, replacing offensive words with censor bars and providing a percentage confidence score on toxicity.
* **Voice Note Processing (STT)**: Uses Whisper Speech-to-Text to actively transcribe and moderate voice messages sent in chat.
* **Context-Aware AI**: Powered by a fine-tuned transformer (mBERT by default, MuRIL selectable in `config.py`) that understands conversational Manglish, native Malayalam script, and English.

---

### Technical Specifications
* **Based on** : mBERT (active by default) or MuRIL (Multilingual Representations for Indian Languages); switch with `ACTIVE_MODEL` in `config.py`
* **Multi-Lingual recognition** : English + Malayalam (Code-Mixed / Manglish) + Native Malayalam Script
* **Input methods** : Text messages, Voice Notes (Audio)
* **Output actions** : Moderated Text, Telegram Censor Bars, Real-time API response

## Prerequisites
To run this project locally, you will need:
* **Python 3.8+** installed on your system.
* **FFmpeg** installed and added to your system PATH (required for processing Voice Notes).
* A valid **Telegram Bot Token** (if using the Telegram integration).

## Dependencies
* Python 3.8+
* FFmpeg
* PyTorch & Transformers (HuggingFace)
* PyPI dependencies listed in `requirements.txt`

Installation of PyPI dependencies:
```bash
pip install -r requirements.txt  
```

## Configuration
All settings live in `config.py`: active model, offensive threshold (0.8), ffmpeg and Tesseract paths, server host/port, and the browser origins allowed to call the API.

## Meme OCR (Surya)
Meme captions are read with [Surya OCR](https://github.com/datalab-to/surya), which needs transformers 4.x, so it runs in its own environment as a small local service:

1. One-time setup: `python -m venv C:\Users\basti\venvs\ocr`, then in it `pip install surya-ocr==0.17.1 "transformers<5" requests` and the CUDA build of torch.
2. Start the service (port 5055, this computer only) before or after the chat server:
   `C:\Users\basti\venvs\ocr\Scripts\python.exe ocr_service.py`

`config.OCR_ENGINE = "surya"` uses it. While it is not running the app falls back to Tesseract and to the meme model trained on Tesseract captions (`meme_model/meme_classifier.joblib`); with Surya it uses `meme_model/meme_classifier_surya.joblib`.
To rebuild the Surya captions for training: `ocr_index_surya.py <dataset_folder>` (in the OCR environment), then `python ocr_index_surya.py --apply` and `python train_meme_model.py <dataset_folder>`.
Surya's model weights are free for research and personal use; larger commercial use needs a licence from Datalab.

## Retraining the text model (honest evaluation)
1. `python create_holdout.py` — splits the data into `datasets/train_only.csv` (80%) and `datasets/test_holdout.csv` (20%).
2. `python train_model.py` — trains from the clean base model on `train_only.csv` only; any extra data is filtered against the holdout.
3. `python test_on_holdout.py` — scores the model on sentences it has never seen (note: this holdout is mostly synthetic template sentences).
4. `python test_on_unseen.py` — scores the model on the real, human-labelled DravidianCodeMix-2020 Malayalam test set at the app's 0.8 threshold.
5. Optional: `python cleanup_checkpoints.py` — removes old `checkpoint-*` folders (asks before deleting).

## Built With
* **MuRIL** : The underlying NLP framework used for the AI brain
* **Whisper STT** : Used for Speech-to-Text transcription of voice notes
* **Flask** : Web Development and API server backend
* **python-telegram-bot** : Telegram integration

## Creators
* **Bastin George** – Student Intern, ICFOSS

## Mentor And Contributor
* **Albin D. Mamachen** – ML/DL Intern, Language Technology, ICFOSS 

## Project Guidance and Support
* **Dr. Rajeev R. R.** – Programme Head, Language Technology, ICFOSS

## Developers
This project is Developed by **Bastin George, ICFOSS**

---

## Screenshots
**Web UI Chat Section**
<p align="center">
  <img src="https://github.com/user-attachments/assets/f31461da-a1c3-4558-9952-44da40e9c4a6"
       alt="SafeChat Interface"
       width="900">
</p>

*(The real-time web interface where the AI flags hate speech and applies censor bars.)*

**Telegram Bot Moderation**
<p align="center">
  <img src="https://github.com/user-attachments/assets/727583b5-68a0-405c-8dbc-8b59b36cb072"
       alt="SafeChat Screenshot"
       width="700">
</p>
*(The Telegram bot actively monitoring a group and warning users for offensive messages.)*

## License
This project is licensed under the GNU - GPL v3 - see the (https://www.gnu.org/licenses/gpl-3.0.en.html) file for details.
