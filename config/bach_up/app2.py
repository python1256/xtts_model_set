import os
import queue
import sounddevice as sd
import webrtcvad
import subprocess  # kept in case you still want it elsewhere
import simpleaudio as sa
import logging
import threading
import time
import tempfile
import wave
import shutil
import re
import numpy as np
from transformers import pipeline
from dotenv import load_dotenv

# NEW: Coqui TTS (XTTS-v2)
from TTS.api import TTS
import soundfile as sf  # coqui uses this under the hood; import ensures it's present

# NEW: we'll pre-download with HF hub into agent_cache
from huggingface_hub import snapshot_download

# Load .env if present
load_dotenv()

# ---------------- CONFIG ----------------
CACHE_DIR = os.getenv("CACHE_DIR", "agent_cache/cache/")  # central cache root

ULTRAVOX_MODEL = os.getenv("ULTRAVOX_MODEL", "fixie-ai/ultravox-v0_4")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
FRAME_MS = int(os.getenv("FRAME_MS", "30"))
SILENCE_MS = int(os.getenv("SILENCE_MS", "1000"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "350"))
TTS_POST_COOLDOWN_MS = int(os.getenv("TTS_POST_COOLDOWN_MS", "250"))

# Reuse your existing env knob for chunk size to avoid breaking changes
KOKORO_MAX_CHARS = int(os.getenv("KOKORO_MAX_CHARS", "1500"))

# XTTS options
XTTS_LANGUAGE = os.getenv("XTTS_LANGUAGE", "en")
XTTS_SPEAKER_WAV = os.getenv("XTTS_SPEAKER_WAV", "")

# Paths inside CACHE_DIR
HF_HOME = os.path.join(CACHE_DIR, "hf")
HF_HUB_CACHE = os.path.join(HF_HOME, "hub")
HF_TRANSFORMERS_CACHE = os.path.join(HF_HOME, "transformers")
COQUI_HOME = os.path.join(CACHE_DIR, "coqui")
XTTS_LOCAL_DIR = os.path.join(COQUI_HOME, "XTTS-v2")

# Ensure dirs exist
os.makedirs(HF_HUB_CACHE, exist_ok=True)
os.makedirs(HF_TRANSFORMERS_CACHE, exist_ok=True)
os.makedirs(COQUI_HOME, exist_ok=True)
os.makedirs(XTTS_LOCAL_DIR, exist_ok=True)

# Force all caches to agent_cache
os.environ["HF_HOME"] = HF_HOME
os.environ["HUGGINGFACE_HUB_CACHE"] = HF_HUB_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_TRANSFORMERS_CACHE

# Coqui cache home + accept ToS non-interactively
os.environ["TTS_HOME"] = COQUI_HOME
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["COQUI_NO_TOS_PROMPT"] = "1"

# Optional: faster downloads for first-time fetches
if os.getenv("HF_HUB_ENABLE_HF_TRANSFER") is None:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

logging.basicConfig(
    level=logging.DEBUG,  # DEBUG to capture all details
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------- Helpers ----------------
def chunk_text_by_sentences(text: str, max_chars: int = 1500):
    text = text.strip()
    if not text:
        return []
    pieces = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    cur = ""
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

def which_cmd(name: str):
    return shutil.which(name)

# ---------------- VoiceAssistant ----------------
class VoiceAssistant:
    def __init__(self,
                 sample_rate=SAMPLE_RATE,
                 frame_ms=FRAME_MS,
                 silence_ms=SILENCE_MS,
                 min_speech_ms=MIN_SPEECH_MS,
                 ultravox_model=ULTRAVOX_MODEL,
                 cache_dir=CACHE_DIR,
                 vad_mode: int = 3):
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

        # --- Load Ultravox (ASR) ---
        logging.info("Loading Ultravox model %s...", ultravox_model)
        self.ultravox = pipeline(
            model=ultravox_model,
            trust_remote_code=True,
            device_map="auto",
            dtype="auto",           # torch_dtype is deprecated; use dtype
            cache_dir=cache_dir     # this points to agent_cache/cache/
        )
        logging.info("Ultravox model ready.")

        # --- Pre-download XTTS-v2 into agent_cache and load from there ---
        logging.info("Ensuring XTTS-v2 is available in %s ...", XTTS_LOCAL_DIR)
        # If the directory is empty or missing key file, fetch snapshot (resumable)
        need_download = True
        for fname in ("model.pth", "config.json"):
            if os.path.exists(os.path.join(XTTS_LOCAL_DIR, fname)):
                need_download = False  # weak check; we’ll still trust existing contents
        try:
            # Always run snapshot_download with resume=True; it’s a no-op if already present
            snapshot_download(
                repo_id="coqui/XTTS-v2",
                local_dir=XTTS_LOCAL_DIR,
                local_dir_use_symlinks=False,
                resume_download=True,
            )
        except Exception:
            logging.exception("XTTS-v2 snapshot_download encountered an error (will still try to load if present).")

        # --- Load Coqui from local path (no ToS prompt, no further downloads) ---
        logging.info("Loading Coqui XTTS-v2 from local path: %s", XTTS_LOCAL_DIR)
        self.tts = TTS(model_path=XTTS_LOCAL_DIR, progress_bar=False)

        # Configure language & optional reference voice
        self.xtts_lang = XTTS_LANGUAGE
        self.xtts_speaker_wav = XTTS_SPEAKER_WAV if os.path.isfile(XTTS_SPEAKER_WAV) else None
        if XTTS_SPEAKER_WAV and not self.xtts_speaker_wav:
            logging.warning("XTTS_SPEAKER_WAV set but file not found: %s", XTTS_SPEAKER_WAV)
        logging.info("XTTS-v2 ready (language=%s, voice_clone=%s)", self.xtts_lang, bool(self.xtts_speaker_wav))

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            logging.debug(f"Input stream status: {status}")
        try:
            self.q.put_nowait(indata.tobytes())
        except queue.Full:
            logging.warning("Audio queue full, dropping frame")

    def ultrabox_process_audio(self, pcm_bytes: bytes) -> str:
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
            logging.debug("[DEBUG] Sending audio of length %.2fs to Ultravox", len(audio)/self.sample_rate)

            resp = self.ultravox({
                "audio": audio,
                "turns": [{"role": "system", "content": "You are a helpful assistant."}]
            }, max_new_tokens=128)

            # --- Handle different response formats ---
            if isinstance(resp, str):  # direct string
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

    # --- XTTS synthesis & playback ---
    def _xtts_generate_and_play(self, text_chunk: str) -> bool:
        """
        Synthesize and play a single chunk with Coqui XTTS-v2.
        Supports optional voice cloning via `speaker_wav`.
        """
        try:
            fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)  # Coqui will write using the path

            # Generate with Coqui TTS
            # tts_to_file supports: text, file_path, speaker_wav (optional), language
            self.tts.tts_to_file(
                text=text_chunk,
                file_path=wav_path,
                language=self.xtts_lang,
                speaker_wav=self.xtts_speaker_wav
            )

            # Play it back (simpleaudio)
            wave_obj = sa.WaveObject.from_wave_file(wav_path)
            play = wave_obj.play()
            play.wait_done()
            return True
        except Exception:
            logging.exception("[TTS] XTTS synthesis/playback failed")
            return False
        finally:
            try:
                if 'wav_path' in locals() and os.path.exists(wav_path):
                    os.remove(wav_path)
            except Exception:
                pass

    def xtts_tts_play(self, text: str):
        logging.info(f"[TTS] Starting synthesis/playback for reply: {text}")
        self.isSpeaking = True
        chunks = chunk_text_by_sentences(text, max_chars=KOKORO_MAX_CHARS)
        if not chunks:
            self.isSpeaking = False
            return
        for i, ch in enumerate(chunks):
            logging.info("[TTS] Chunk %d/%d", i+1, len(chunks))
            ok = self._xtts_generate_and_play(ch)
            if not ok:
                logging.warning("[TTS] Failed to synthesize chunk %d", i+1)
        time.sleep(self.tts_post_cooldown_s)
        self.isSpeaking = False

    def run(self):
        frame_bytes = self.frame_bytes
        silence_frames = self.silence_frames
        min_speech_frames = self.min_speech_frames

        logging.info("Opening microphone stream...")
        with sd.InputStream(samplerate=self.sample_rate, dtype="int16", channels=1, callback=self.audio_callback):
            logging.info("Assistant started — waiting for your voice.")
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
                while len(frame_buffer) >= frame_bytes:
                    frame = bytes(frame_buffer[:frame_bytes])
                    del frame_buffer[:frame_bytes]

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

                        if silence_count >= silence_frames:
                            speech_frames = max(0, len(speech_buffer) // frame_bytes)
                            dur_sec = speech_frames * (self.frame_ms / 1000.0)
                            logging.info(f"[VAD] Utterance captured ({dur_sec:.3f} s, {speech_frames} frames)")

                            if speech_frames >= min_speech_frames:
                                try:
                                    transcript = self.ultrabox_process_audio(bytes(speech_buffer))
                                except Exception:
                                    logging.exception("Ultravox processing failed")
                                    transcript = ""

                                reply = transcript if transcript else "Sorry, I didn't catch that."
                                logging.info(f"[Assistant Reply] {reply}")

                                self.isSpeaking = True
                                try:
                                    while True:
                                        self.q.get_nowait()
                                except queue.Empty:
                                    pass
                                tts_thread = threading.Thread(target=self.xtts_tts_play, args=(reply,), daemon=True)
                                tts_thread.start()
                            else:
                                logging.info("[VAD] Ignored short utterance")

                            speech_buffer.clear()
                            silence_count = 0
                            in_speech = False


if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run()
