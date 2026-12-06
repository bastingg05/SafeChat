import logging
import requests
import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, MessageHandler, filters
import html

# Load environment variables from .env file
load_dotenv()

# --- CONFIGURATION ---
# The token is now securely loaded from the .env file
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")

# The local URL of your SafeChat Flask server
SAFECHAT_API_URL = "http://127.0.0.1:5000/api/send"

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
# httpx logs every request URL at INFO, and Telegram URLs contain the bot token. Keep only its warnings/errors.
logging.getLogger("httpx").setLevel(logging.WARNING)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Intercepts messages, checks them with SafeChat, and deletes if offensive."""
    if not update.message or not update.message.text:
        return

    user = update.message.from_user
    username = user.first_name if user else "TelegramUser"
    text = update.message.text

    logging.info(f"Received message from {username}: {text}")

    # 1. Forward the message to the SafeChat AI Brain
    try:
        payload = {
            "text": text,
            "sender": "other",  # Treat as incoming
            "username": f"[Telegram] {username}",
            "is_audio": False
        }
        response = requests.post(SAFECHAT_API_URL, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            
            # 2. Check if AI flagged it as offensive
            if result.get("is_offensive"):
                logging.warning(f"Offensive message detected! Label: {result.get('label')}")
                
                # Try to delete the original message (Bot must have delete permissions in the group)
                try:
                    await update.message.delete()
                    safe_username = html.escape(username)
                    # Create a permanent censor bar covering the entire length of the sentence
                    censored_text = "█" * len(text)
                    
                    spoiler_message = (
                        f"⚠️ <b>{safe_username}</b> sent an offensive message:\n"
                        f"{censored_text}"
                    )
                    
                    await context.bot.send_message(
                        chat_id=update.effective_chat.id,
                        text=spoiler_message,
                        parse_mode="HTML"
                    )
                except Exception as e:
                    logging.error(f"Failed to delete/repost message. Does the bot have Admin rights? Error: {e}")
                    
    except Exception as e:
        logging.error(f"Failed to connect to SafeChat API: {e}")

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Intercepts voice notes and audio, transcribes them, and checks for offensive content."""
    if not update.message or not (update.message.voice or update.message.audio):
        return
        
    user = update.message.from_user
    username = user.first_name if user else "TelegramUser"
    logging.info(f"Received audio/voice note from {username}")

    try:
        # Download the voice/audio file from Telegram
        audio_obj = update.message.voice or update.message.audio
        file = await audio_obj.get_file()
        audio_bytes = await file.download_as_bytearray()
        
        # Send to SafeChat API for Transcription
        transcribe_url = "http://127.0.0.1:5000/api/transcribe"
        mime_type = audio_obj.mime_type if hasattr(audio_obj, 'mime_type') and audio_obj.mime_type else 'audio/ogg'
        files = {'audio': ('audio_file', bytes(audio_bytes), mime_type)}
        
        response = requests.post(transcribe_url, files=files)
        
        if response.status_code == 200:
            result = response.json()
            transcribed_text = result.get("text", "").strip()
            
            if not transcribed_text:
                return
                
            logging.info(f"Transcribed voice note from {username}: {transcribed_text}")
            
            # Now send the transcribed text to the normal /api/send endpoint
            payload = {
                "text": transcribed_text,
                "sender": "other", 
                "username": f"[Telegram Audio] {username}",
                "is_audio": True
            }
            send_response = requests.post(SAFECHAT_API_URL, json=payload)
            
            if send_response.status_code == 200:
                send_result = send_response.json()
                
                # Check if AI flagged it as offensive
                if send_result.get("is_offensive"):
                    logging.warning(f"Offensive voice note detected! Label: {send_result.get('label')}")
                    
                    try:
                        await update.message.delete()
                        
                        safe_username = html.escape(username)
                        # Create a permanent censor bar covering the entire length of the voice transcript
                        censored_text = "█" * len(transcribed_text)
                        
                        spoiler_message = (
                            f"⚠️ <b>{safe_username}</b> sent an offensive voice note:\n"
                            f"{censored_text}"
                        )
                        
                        await context.bot.send_message(
                            chat_id=update.effective_chat.id,
                            text=spoiler_message,
                            parse_mode="HTML"
                        )
                    except Exception as e:
                        logging.error(f"Failed to delete/repost voice note. Error: {e}")
    except Exception as e:
        logging.error(f"Failed to process voice note: {e}")

SEND_IMAGE_URL = "http://127.0.0.1:5000/api/send_image"


async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Memes (photos, GIFs) and stickers: send to SafeChat, delete if offensive."""
    msg = update.message
    if not msg:
        return
    user = msg.from_user
    username = user.first_name if user else "TelegramUser"

    try:
        if msg.sticker:
            st = msg.sticker
            kind = "sticker"
            if st.is_animated:
                # .tgs animations are not images: use the still thumbnail Telegram provides
                if not st.thumbnail:
                    logging.info("Animated sticker without thumbnail; skipped")
                    return
                tg_file, name = await st.thumbnail.get_file(), "sticker_thumb.webp"
            elif st.is_video:
                tg_file, name = await st.get_file(), "sticker.webm"
            else:
                tg_file, name = await st.get_file(), "sticker.webp"
        elif msg.photo:
            kind = "meme"
            tg_file, name = await msg.photo[-1].get_file(), "photo.jpg"   # largest size
        elif msg.animation:
            kind = "meme"
            tg_file, name = await msg.animation.get_file(), "animation.mp4"
        else:
            return

        data = await tg_file.download_as_bytearray()
        logging.info(f"Received {kind} from {username} ({len(data)} bytes)")
        response = requests.post(
            SEND_IMAGE_URL,
            files={"image": (name, bytes(data))},
            data={"username": f"[Telegram] {username}", "kind": kind},
            timeout=60,
        )
        if response.status_code != 200:
            logging.error(f"SafeChat image API error {response.status_code}: {response.text[:200]}")
            return
        result = response.json()
        if result.get("is_offensive"):
            reason = result.get("label_display", "Offensive content")
            logging.warning(f"Offensive {kind} detected: {reason} (by {result.get('decided_by')})")
            try:
                await msg.delete()
                await context.bot.send_message(
                    chat_id=update.effective_chat.id,
                    text=f"⚠️ <b>{html.escape(username)}</b> sent an offensive {kind} ({html.escape(reason)}). It was removed.",
                    parse_mode="HTML",
                )
            except Exception as e:
                logging.error(f"Failed to delete {kind}. Does the bot have admin rights? Error: {e}")
    except Exception as e:
        logging.error(f"Failed to process image: {e}")


if __name__ == '__main__':
    if TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN_HERE":
        print("ERROR: You must replace YOUR_TELEGRAM_BOT_TOKEN_HERE with your actual bot token!")
        exit(1)
        
    print("Starting SafeChat Telegram Bot...")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    
    # Listen for all text messages
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    
    # Listen for voice notes and audio
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))

    # Listen for memes (photos, GIFs) and stickers
    app.add_handler(MessageHandler(filters.PHOTO | filters.Sticker.ALL | filters.ANIMATION, handle_image))
    
    print("Bot is listening! Press Ctrl+C to stop.")
    app.run_polling()
