# controllers/tts_controller_fast.py
import io
import os
import tempfile
import asyncio
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import resampy

from cloner.config.settings import Settings
from cloner.services.streaming_service import StreamingService
from ..services.tts_service import TTSService
from cloner.views.logger import Logger

# A small thread pool for blocking tasks; tune max_workers as needed
_EXECUTOR = ThreadPoolExecutor(max_workers=4)

class TTSController:
    def __init__(self):
        # Keep using existing service (no change)
        self.tts_service = TTSService()
        self.sounds_dir = Path(__file__).resolve().parents[2] / "sounds"

    def _resolve_speaker_path(self, voice_id: str, is_predefined_speaker: bool) -> str:
        if is_predefined_speaker:
            return voice_id
        direct = self.sounds_dir / voice_id
        if direct.exists():
            return str(direct)
        for ext in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
            candidate = self.sounds_dir / f"{voice_id}{ext}"
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError(f"Speaker audio not found for id '{voice_id}' in {self.sounds_dir}")

    async def _synthesize_and_process(self, text, speaker_path, language, is_predefined_speaker, target_sr):
        """
        Blocking-heavy work moved to executor: calls TTSService.synthesize_to_file to a fast tmp file in RAM,
        reads it with soundfile, resamples, and returns PCM16 bytes and sample rate.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_EXECUTOR, self._blocking_synthesize, text, speaker_path, language, is_predefined_speaker, target_sr)

    def _blocking_synthesize(self, text, speaker_path, language, is_predefined_speaker, target_sr):
        # Prefer tmp in RAM
        tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
        kwargs = {"suffix": ".wav"}
        if tmp_dir:
            kwargs["dir"] = tmp_dir

        # Synthesize to a (fast, ideally in-RAM) temporary file
        with tempfile.NamedTemporaryFile(**kwargs) as tmp_wav:
            # call existing service (blocking)
            self.tts_service.synthesize_to_file(
                text, speaker_path, tmp_wav.name, language, is_predefined_speaker
            )

            # read with soundfile (fast, pure python + C)
            data, sr = sf.read(tmp_wav.name, dtype="float32")  # float32 normalized to [-1,1]
            # If stereo, convert to mono quickly (average channels)
            if data.ndim > 1 and data.shape[1] > 1:
                data = np.mean(data, axis=1)

        # Optional: light low-pass (if you really need it). Resampy won't add new high freq.
        # Resample to target_sr if needed (resampy is fast)
        if sr != target_sr:
            data = resampy.resample(data, sr, target_sr)

        # Normalize amplitude (simple peak normalization) - optional but fast
        peak = np.max(np.abs(data)) if data.size else 0.0
        if peak > 0.0:
            data = data / peak * 0.95  # avoid clipping

        # Convert to PCM16 little-endian
        pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        return pcm16, target_sr

    async def handle_tts_8khz(self, websocket, text, voice_id, language, is_predefined_speaker):
        try:
            speaker_path = self._resolve_speaker_path(voice_id, is_predefined_speaker)
            Logger.log(f"Received text: {text} using speaker path: {speaker_path}")

            pcm16, sr = await self._synthesize_and_process(
                text, speaker_path, language, is_predefined_speaker, target_sr=8000
            )

            # stream PCM; StreamingService handles ulaw if requested
            await StreamingService.stream_pcm(websocket, pcm16, ulaw=True)

        except Exception as e:
            Logger.log(f"TTS error: {e}")
            await websocket.send_json({"event": "error", "message": str(e)})

    async def handle_tts_16khz_opus(self, websocket, text, voice_id, language, is_predefined_speaker):
        try:
            speaker_path = self._resolve_speaker_path(voice_id, is_predefined_speaker)
            Logger.log(f"Received text: {text} using speaker path: {speaker_path}")

            pcm16, sr = await self._synthesize_and_process(
                text, speaker_path, language, is_predefined_speaker, target_sr=16000
            )

            await StreamingService.stream_opus(websocket, pcm16, sample_rate=sr)

        except Exception as e:
            Logger.log(f"TTS error: {e}")
            await websocket.send_json({"event": "error", "message": str(e)})
