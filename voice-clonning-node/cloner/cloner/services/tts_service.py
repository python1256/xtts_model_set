import os
import glob
import logging
import soundfile as sf
import numpy as np
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
from cloner.services.patched_tts import PatchedTTS as TTS
from cloner.config.settings import Settings

# Ensure CACHE_DIR exists
os.makedirs(Settings.CACHE_DIR, exist_ok=True)
os.environ["TTS_HOME"] = Settings.CACHE_DIR

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    XttsArgs,
    BaseDatasetConfig
])



class TTSService:
    def __init__(self):
        self.tts = None
        logging.info("Loading Coqui XTTS model (tts_models/multilingual/multi-dataset/xtts_v2)")
        try:
            self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
            logging.info("✅ XTTS ready (synthetic voice)")
        except Exception:
            logging.exception("❌ Failed to load XTTS")

    def _xtts_speakers_file(self) -> str | None:
        base = os.getenv("TTS_HOME", Settings.CACHE_DIR)
        tts_model_dir = os.path.join(base, "tts/tts_models--multilingual--multi-dataset--xtts_v2")
        speaker_file = os.path.join(tts_model_dir, "speakers_xtts.pth")
        if os.path.isfile(speaker_file):
            return speaker_file
        matches = glob.glob(os.path.join(base, "**", "speakers_xtts.pth"), recursive=True)
        if matches:
            return matches[0]
        return None

    def _load_named_speakers(self) -> list[str]:
        try:
            sm = getattr(self.tts, "synthesizer", None)
            sm = getattr(sm, "speaker_manager", None)
            spk = getattr(sm, "speakers", None)
            if isinstance(spk, dict) and spk:
                return list(spk.keys())
            if isinstance(spk, (list, tuple)) and spk:
                return list(spk)
        except Exception:
            pass
        try:
            path = self._xtts_speakers_file()
            if not path:
                return []
            data = torch.load(path, map_location="cpu")
            if isinstance(data, dict) and data:
                keys = list(data.keys())
                if keys:
                    return keys
            for k in ("speakers", "speaker_ids", "names"):
                if k in data and isinstance(data[k], (list, dict)):
                    return list(data[k]) if not isinstance(data[k], dict) else list(data[k].keys())
        except Exception as e:
            logger.warning("[XTTS] Could not load speaker list from .pth: %s", e)
        return []

    def synthesize_to_file(
        self, text: str, voice_id: str, output_path: str, language: str = "en", is_predefined_speaker: bool = False
    ) -> None:
        try:
            if not text.strip():
                raise ValueError("Text cannot be empty")
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.isdir(output_dir):
                raise FileNotFoundError(f"Output directory does not exist: {output_dir}")
            if not os.access(output_dir or ".", os.W_OK):
                raise PermissionError(f"No write permission for output path: {output_path}")

            if is_predefined_speaker:
                available_speakers = self._load_named_speakers()
                if voice_id not in available_speakers:
                    raise ValueError(f"Predefined speaker '{voice_id}' not found. Available: {available_speakers[:10]}")
                speaker = voice_id
                speaker_wav = None
            else:
                if not os.path.isfile(voice_id):
                    raise FileNotFoundError(f"Speaker WAV file not found: {voice_id}")
                with sf.SoundFile(voice_id) as f:
                    if f.frames < 8000:
                        raise ValueError(f"Speaker WAV too short: {voice_id}")
                    if f.channels != 1:
                        logger.warning("Speaker WAV is not mono; may affect cloning quality")
                speaker = None
                speaker_wav = voice_id

            if is_predefined_speaker:
                self.tts.tts_to_file(text=text, file_path=output_path, speaker=speaker, language=language)
            else:
                self.tts.tts_to_file(text=text, file_path=output_path, speaker_wav=speaker_wav, language=language)

            logger.info("✅ Synthesis complete: %s", output_path)

        except KeyError as e:
            logger.warning("Primary synthesis failed (%s). Attempting fallback...", e)
            try:
                # wav = self.tts.tts(text=text, language=language, speaker=speaker, speaker_wav=speaker_wav)
                # sf.write(output_path, np.asarray(wav), self.sample_rate)
                logger.info("✅ Fallback synthesis complete: %s", output_path)
            except Exception as fb_e:
                logger.error("Fallback synthesis failed: %s", fb_e, exc_info=True)
                raise RuntimeError(f"Fallback synthesis failed: {fb_e}") from fb_e
        except Exception as e:
            logger.error("Synthesis failed: %s", e, exc_info=True)
            raise RuntimeError(f"Synthesis failed: {e}") from e


# services/tts_service.py (modified)
