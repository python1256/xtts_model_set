# cloner/models/voice.py

from mongoengine import Document, StringField, IntField, BinaryField, DateTimeField
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from io import BytesIO 


class Voice(Document):
    voice_id = IntField(required=True)
    voice_name = StringField(required=True)
    voice_code = StringField(required=True)
    lang_id = StringField(required=True)  # ✅ changed from lang_id
    gender = StringField(choices=["male", "female"])
    speed = StringField()
    audio_data = BinaryField(required=True)

    created_at = DateTimeField(default=lambda: datetime.now(timezone.utc))
    updated_at = DateTimeField(default=lambda: datetime.now(timezone.utc))

    meta = {"collection": "voices", "indexes": ["voice_id"]}

    def save(self, *args, **kwargs):
        self.updated_at = datetime.now(timezone.utc)
        return super().save(*args, **kwargs)

    def get_audio_stream(self) -> BytesIO:
        """Return audio data as a BytesIO stream."""
        if not self.audio_data:
            raise ValueError("No audio data found in the document.")
        return BytesIO(self.audio_data)
