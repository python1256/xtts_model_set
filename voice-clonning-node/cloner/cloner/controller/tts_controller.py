# import os
# import tempfile
# import numpy as np
# from pydub import AudioSegment
# from cloner.config.settings import Settings
# from cloner.services.streaming_service import StreamingService
# from ..services.tts_service import TTSService
# from cloner.views.logger import Logger
# from cloner.models.voice import Voice

# class TTSController:
#     def __init__(self):
#         self.tts_service = TTSService()

#     async def handle_tts_8khz(self, websocket, text, voice_id, language, is_predefined_speaker):
#         try:
#             if is_predefined_speaker:
#                 speaker_path = voice_id
#                 Logger.log(f"Received text: {text} for predefined speaker: {voice_id}")
#             else:
#                 voice = Voice.objects(voice_code=voice_id).first()
#                 if not voice:
#                     raise Exception(f"Voice not found for code: {voice_id}")
#                 speaker_path = voice.get_audio_stream()
#                 Logger.log(f"Received text: {text} for voice: {voice.voice_name}")

#             with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_wav:
#                 self.tts_service.synthesize_to_file(
#                     text, speaker_path, tmp_wav.name, language, is_predefined_speaker
#                 )

#                 audio = AudioSegment.from_wav(tmp_wav.name)
#                 audio = audio.low_pass_filter(3500)
#                 audio = audio.set_frame_rate(8000).set_channels(1).set_sample_width(2)
#                 audio = audio.normalize()
#                 pcm = np.array(audio.get_array_of_samples(), dtype=np.int16).tobytes()

#             await StreamingService.stream_pcm(websocket, pcm, ulaw=True)

#         except Exception as e:
#             Logger.log(f"TTS error: {e}")
#             await websocket.send_json({"event": "error", "message": str(e)})

#     async def handle_tts_16khz_opus(self, websocket, text, voice_id, language, is_predefined_speaker):
#         try:
#             if is_predefined_speaker:
#                 speaker_path = voice_id
#                 Logger.log(f"Received text: {text} for predefined speaker: {voice_id}")
#             else:
#                 voice = Voice.objects(voice_code=voice_id).first()
#                 if not voice:
#                     raise Exception(f"Voice not found for code: {voice_id}")
#                 speaker_path = voice.get_audio_stream()
#                 Logger.log(f"Received text: {text} for voice: {voice.voice_name}")

#             with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_wav:
#                 self.tts_service.synthesize_to_file(
#                     text, speaker_path, tmp_wav.name, language, is_predefined_speaker
#                 )

#                 audio = AudioSegment.from_wav(tmp_wav.name)
#                 audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
#                 audio = audio.normalize()
#                 pcm = np.array(audio.get_array_of_samples(), dtype=np.int16).tobytes()

#             await StreamingService.stream_opus(websocket, pcm, sample_rate=16000)

#         except Exception as e:
#             Logger.log(f"TTS error: {e}")
#             await websocket.send_json({"event": "error", "message": str(e)})



# controllers/tts_controller.py (modified)
import io
import numpy as np
import soundfile as sf
import asyncio
from cloner.services.streaming_service import StreamingService
from cloner.services.tts_service import get_tts_service
from cloner.views.logger import Logger
from cloner.models.voice import Voice
# If you need resampling to 8k/16k, use a fast resampler (torchaudio or resampy)
import resampy

class TTSController:
    def __init__(self):
        # use singleton
        self.tts_service = get_tts_service()

    async def handle_tts_8khz(self, websocket, text, voice_id, language, is_predefined_speaker):
        try:
            if is_predefined_speaker:
                speaker_path = voice_id
                Logger.log(f"Received text: {text} for predefined speaker: {voice_id}")
            else:
                voice = Voice.objects(voice_code=voice_id).first()
                if not voice:
                    raise Exception(f"Voice not found for code: {voice_id}")
                speaker_path = voice.get_audio_stream()
                Logger.log(f"Received text: {text} for voice: {voice.voice_name}")

            wav_bytes, sr = await self.tts_service.synthesize_to_bytes(text, speaker_path, language, is_predefined_speaker)

            # read wav from bytes
            audio_buf = io.BytesIO(wav_bytes)
            data, in_sr = sf.read(audio_buf, dtype="int16")
            # data is int16; convert to float32 [-1,1] for resampler
            if data.dtype == np.int16:
                data = data.astype(np.float32) / 32767.0

            # resample to 8000 using resampy (fast, pure-python + C)
            if in_sr != 8000:
                data = resampy.resample(data, in_sr, 8000)

            # convert to PCM16 bytes
            pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

            await StreamingService.stream_pcm(websocket, pcm16, ulaw=True)

        except Exception as e:
            Logger.log(f"TTS error: {e}")
            await websocket.send_json({"event": "error", "message": str(e)})

    async def handle_tts_16khz_opus(self, websocket, text, voice_id, language, is_predefined_speaker):
        try:
            if is_predefined_speaker:
                speaker_path = voice_id
                Logger.log(f"Received text: {text} for predefined speaker: {voice_id}")
            else:
                voice = Voice.objects(voice_code=voice_id).first()
                if not voice:
                    raise Exception(f"Voice not found for code: {voice_id}")
                speaker_path = voice.get_audio_stream()
                Logger.log(f"Received text: {text} for voice: {voice.voice_name}")

            wav_bytes, sr = await self.tts_service.synthesize_to_bytes(text, speaker_path, language, is_predefined_speaker)

            audio_buf = io.BytesIO(wav_bytes)
            data, in_sr = sf.read(audio_buf, dtype="int16")
            if data.dtype == np.int16:
                data = data.astype(np.float32) / 32767.0

            if in_sr != 16000:
                data = resampy.resample(data, in_sr, 16000)

            pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            await StreamingService.stream_opus(websocket, pcm16, sample_rate=16000)

        except Exception as e:
            Logger.log(f"TTS error: {e}")
            await websocket.send_json({"event": "error", "message": str(e)})
