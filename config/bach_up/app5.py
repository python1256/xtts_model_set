import os
import queue
import sounddevice as sd
import webrtcvad
import simpleaudio as sa
import logging
import threading
import time
import tempfile
import wave
import re
from transformers import pipeline
from dotenv import load_dotenv
from TTS.api import TTS

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
import torch

torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    XttsArgs,
    BaseDatasetConfig
])
from TTS.api import TTS

# ---------------- CONFIG ----------------
load_dotenv()
CACHE_DIR = os.getenv("CACHE_DIR", "agent_cache/cache/")
ULTRAVOX_MODEL = os.getenv("ULTRAVOX_MODEL", "fixie-ai/ultravox-v0_4")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
FRAME_MS = int(os.getenv("FRAME_MS", "30"))
SILENCE_MS = int(os.getenv("SILENCE_MS", "1000"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "350"))
TTS_POST_COOLDOWN_MS = int(os.getenv("TTS_POST_COOLDOWN_MS", "250"))

TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")
TTS_GENDER = os.getenv("TTS_GENDER", "female")
SPEAKER_WAV = os.getenv("SPEAKER_WAV", "")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
    force=True
)

# ---------------- Helpers ----------------
def chunk_text_by_sentences(text: str, max_chars: int = 1500):
    text = text.strip()
    if not text:
        return []
    pieces = re.split(r'(?<=[.!?])\s+', text)
    chunks, cur = [], ""
    for p in pieces:
        if len(cur) + len(p) + 1 <= max_chars:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i:i+max_chars])
                cur = ""
            else:
                cur = p
    if cur:
        chunks.append(cur)
    return chunks

# ---------------- VoiceAssistant ----------------
class VoiceAssistant:
    def __init__(self,
                 sample_rate=SAMPLE_RATE,
                 frame_ms=FRAME_MS,
                 silence_ms=SILENCE_MS,
                 min_speech_ms=MIN_SPEECH_MS,
                 cache_dir=CACHE_DIR,
                 vad_mode: int = 1):

        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        if frame_ms not in (10, 20, 30):
            raise ValueError("frame_ms must be one of (10,20,30)")
        self.frame_samples = int(self.sample_rate * self.frame_ms / 1000)
        self.frame_bytes = self.frame_samples * 2
        self.silence_frames = int(max(1, round(silence_ms / self.frame_ms)))
        self.min_speech_frames = int(max(1, round(min_speech_ms / self.frame_ms)))
        self.tts_post_cooldown_s = TTS_POST_COOLDOWN_MS / 1000.0

        self.q = queue.Queue()
        self.vad = webrtcvad.Vad(vad_mode)
        self.isSpeaking = False
        self.ultravox = None
        self.tts = None

        # NEW: readiness flags
        self.ultravox_ready = threading.Event()
        self.xtts_ready = threading.Event()

        self.speaker_id = f"{TTS_GENDER.lower()}-{TTS_LANGUAGE.lower()}-1"

        # ---- Background load for Ultravox ----
        threading.Thread(target=self._load_ultravox, args=(cache_dir,), daemon=True).start()

        # ---- Load XTTS immediately ----
        self._load_xtts()

    def wait_until_ready(self, timeout: float | None = 180.0):
        """
        Block until both Ultravox and XTTS are loaded (or timeout).
        """
        start = time.time()
        def left():
            return None if timeout is None else max(0.0, timeout - (time.time() - start))

        logging.info("⏳ Waiting for models to load...")
        if not self.xtts_ready.wait(timeout=left()):
            logging.error("❌ XTTS failed to become ready within timeout.")
            return False
        logging.info("✅ XTTS is ready.")

        if not self.ultravox_ready.wait(timeout=left()):
            logging.error("❌ Ultravox failed to become ready within timeout.")
            return False
        logging.info("✅ Ultravox is ready.")

        logging.info("🎉 All models loaded.")
        return True

    def _load_ultravox(self, cache_dir):
        logging.info("Loading Ultravox model: %s", ULTRAVOX_MODEL)
        try:
            self.ultravox = pipeline(
                model=ULTRAVOX_MODEL,
                trust_remote_code=True,
                device_map="auto",
                torch_dtype="auto",
                cache_dir=cache_dir
            )
            logging.info("✅ Ultravox model loaded!")
            self.ultravox_ready.set()
        except Exception:
            logging.exception("❌ Failed to load Ultravox")

    def _load_xtts(self):
        logging.info("Loading Coqui XTTS model (tts_models/multilingual/multi-dataset/xtts_v2)")
        try:
            self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
            if SPEAKER_WAV:
                logging.info("✅ XTTS ready (voice cloning from %s)", SPEAKER_WAV)
            else:
                try:
                    sm = self.tts.synthesizer.speaker_manager
                    logging.info("Available XTTS speakers: %s", list(sm.speakers.keys()))
                except Exception:
                    logging.warning("Could not inspect available XTTS speakers.")
                logging.info("✅ XTTS ready (synthetic voice: %s)", self.speaker_id)
            self.xtts_ready.set()
        except Exception:
            logging.exception("❌ Failed to load XTTS")

    # ---------------- Audio callback ----------------
    def audio_callback(self, indata, frames, time_info, status):
        if status:
            logging.debug(f"[Mic Status] {status}")
        try:
            self.q.put_nowait(indata.tobytes())
        except queue.Full:
            logging.warning("[Mic] Audio queue full, dropping frame")

    # ---------------- Ultravox transcription ----------------
    def ultrabox_process_audio(self, pcm_bytes: bytes) -> str:
        if self.ultravox is None:
            logging.warning("[Ultravox] Model not ready yet")
            return ""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(pcm_bytes)

            import librosa
            audio, _ = librosa.load(tmp_path, sr=self.sample_rate)
            logging.info("[Ultravox] Sending %.2fs audio for transcription...", len(audio) / self.sample_rate)

            resp = self.ultravox({
                "audio": audio,
                "turns": [{"role": "system", "content": "You are a helpful assistant."}]
            }, max_new_tokens=128)

            if isinstance(resp, str):
                text = resp
            elif isinstance(resp, list) and len(resp) > 0:
                if isinstance(resp[0], dict) and "generated_text" in resp[0]:
                    text = resp[0]["generated_text"]
                else:
                    text = str(resp[0])
            else:
                text = ""

            logging.info("[STT Transcript] %s", text)
            return text.strip()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    # ---------------- XTTS helpers ----------------
    def _resolve_xtts_speaker(self):
        if SPEAKER_WAV and os.path.isfile(SPEAKER_WAV):
            return True, SPEAKER_WAV
        try:
            sm = self.tts.synthesizer.speaker_manager
            available = sm.speakers if sm else {}
            if self.speaker_id in available:
                return False, self.speaker_id
            if available:
                fallback = next(iter(available.keys()))
                logging.warning("[XTTS] Preferred speaker id '%s' not found. Falling back to '%s'",
                                self.speaker_id, fallback)
                return False, fallback
        except Exception:
            logging.exception("[XTTS] Error resolving speaker; using default")
        return False, "random"   # Always safe fallback

    def xtts_tts_play(self, text: str):
        if self.tts is None:
            logging.warning("[XTTS] Model not ready yet")
            return
        logging.info("[TTS] Synthesizing reply: %s", text)
        self.isSpeaking = True
        wav_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            use_wav, speaker_arg = self._resolve_xtts_speaker()

            try:
                if use_wav:
                    self.tts.tts_to_file(text=text, file_path=wav_path,
                                         speaker_wav=speaker_arg, language=TTS_LANGUAGE)
                else:
                    self.tts.tts_to_file(text=text, file_path=wav_path,
                                         speaker=speaker_arg, language=TTS_LANGUAGE)
            except (KeyError, ValueError) as e:
                logging.warning("[XTTS] Speaker issue (%s). Retrying with 'random'.", e)
                self.tts.tts_to_file(text=text, file_path=wav_path,
                                     speaker="random", language=TTS_LANGUAGE)

            logging.info("[TTS] Playing synthesized audio...")
            wave_obj = sa.WaveObject.from_wave_file(wav_path)
            play = wave_obj.play()
            play.wait_done()
            logging.info("[TTS] Playback finished.")
        finally:
            self.isSpeaking = False
            if wav_path:
                try:
                    os.remove(wav_path)
                except Exception:
                    pass

    # ---------------- Main loop ----------------
    def run(self):
        logging.info("Available audio devices:")
        for idx, dev in enumerate(sd.query_devices()):
            logging.info(f"  [{idx}] {dev['name']} ({dev['max_input_channels']} in channels)")

        logging.info("Opening microphone stream...")
        with sd.InputStream(samplerate=self.sample_rate, dtype="int16", channels=1, callback=self.audio_callback):
            logging.info("🎤 Microphone active! Voice detection started — speak now...")
            frame_buffer = bytearray()
            speech_buffer = bytearray()
            silence_count = 0
            in_speech = False

            while True:
                if self.isSpeaking:
                    try:
                        while True:
                            self.q.get_nowait()
                    except queue.Empty:
                        pass
                    frame_buffer.clear()
                    speech_buffer.clear()
                    silence_count = 0
                    in_speech = False
                    time.sleep(0.05)
                    continue

                try:
                    data = self.q.get(timeout=1.0)
                except queue.Empty:
                    continue

                frame_buffer.extend(data)
                while len(frame_buffer) >= self.frame_bytes:
                    frame = bytes(frame_buffer[:self.frame_bytes])
                    del frame_buffer[:self.frame_bytes]

                    try:
                        is_speech = self.vad.is_speech(frame, self.sample_rate)
                    except Exception:
                        is_speech = False

                    if not in_speech:
                        if is_speech:
                            in_speech = True
                            speech_buffer.extend(frame)
                            silence_count = 0
                            logging.info("[VAD] Voice detected — recording...")
                    else:
                        if is_speech:
                            speech_buffer.extend(frame)
                            silence_count = 0
                        else:
                            silence_count += 1

                        if silence_count >= self.silence_frames:
                            speech_frames = max(0, len(speech_buffer) // self.frame_bytes)
                            dur_sec = speech_frames * (self.frame_ms / 1000.0)
                            logging.info(f"[VAD] Utterance captured ({dur_sec:.2f} s, {speech_frames} frames)")

                            if speech_frames >= self.min_speech_frames:
                                try:
                                    transcript = self.ultrabox_process_audio(bytes(speech_buffer))
                                except Exception:
                                    logging.exception("Ultravox processing failed")
                                    transcript = ""

                                reply = transcript if transcript else "Sorry, I didn't catch that."
                                logging.info(f"[Assistant Reply] {reply}")

                                tts_thread = threading.Thread(target=self.xtts_tts_play, args=(reply,), daemon=True)
                                tts_thread.start()
                            else:
                                logging.info("[VAD] Ignored short utterance")

                            speech_buffer.clear()
                            silence_count = 0
                            in_speech = False

# ---------------- Run ----------------
if __name__ == "__main__":
    assistant = VoiceAssistant()
    if not assistant.wait_until_ready(timeout=180):
        logging.error("Exiting because models did not load in time.")
        raise SystemExit(1)
    assistant.run()
