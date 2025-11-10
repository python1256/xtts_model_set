import os

from dotenv import load_dotenv


class Config:
    def __init__(self):
        load_dotenv()

        # Kafka / Task Topics
        base = "pipeline-"
        self.BROKER_URL = os.getenv("BROKER_URL", "localhost:9092")
        self.TOPIC_PENDING = base + os.getenv("TOPIC_PENDING", "pending")
        self.TOPIC_INPROGRESS = base + os.getenv("TOPIC_INPROGRESS", "inprogress")
        self.TOPIC_COMPLETED = base + os.getenv("TOPIC_COMPLETED", "completed")
        self.TOPIC_FAILED = base + os.getenv("TOPIC_FAILED", "failed")
        # self.TOPIC_STARTED = base + os.getenv("TOPIC_STARTED","Call_Started")

        # Master Socket.IO server
        self.MASTER_URL = os.getenv("MASTER_URL")

        # Twilio
        self.TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
        self.TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
        self.TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")

        # Gemini / Google AI
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

        # Publicly exposed HTTPS domain (e.g., ngrok)
        self.PUBLIC_URL = os.getenv("PUBLIC_URL")
        self.PUBLIC_DOMAIN = os.getenv("PUBLIC_DOMAIN", "")
        self.CACHE_DIR = os.getenv(
            "CACHE_DIR",
        )
        self.WhisperModel_ID = os.getenv("WhisperModel_ID")
        self.HF_TOKEN = os.getenv("HF_TOKEN")
