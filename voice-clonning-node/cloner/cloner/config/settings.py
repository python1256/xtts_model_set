import os
from mongoengine import connect
from dotenv import load_dotenv

load_dotenv()


class Settings:
    STREAM_CHUNK_SIZE = 320
    STREAM_SLEEP = 0.025
    SPEAKER_DIR = os.getenv("SPEAKER_DIR")
    CACHE_DIR = os.getenv("CACHE_DIR")
    DB_URI = os.getenv("DB_URI")
    
    # Which voice cloning TTS model to download
    TTS_MODEL_NAME = os.getenv(
        "TTS_MODEL_NAME", "tts_models/multilingual/multi-dataset/xtts_v2"
    )
    # Optional: use a separate (or default) vocoder model
    TTS_VOCODER_NAME = os.getenv("TTS_VOCODER_NAME", None)  #

# Initialize connection
try:
    connect(host=Settings.DB_URI)
    print("✅ MongoDB connected successfully.")
except Exception as e:
    print("❌ MongoDB connection failed:", e)

# Make sure folders exist at startup
os.makedirs(Settings.SPEAKER_DIR, exist_ok=True)
os.makedirs(Settings.CACHE_DIR, exist_ok=True)
