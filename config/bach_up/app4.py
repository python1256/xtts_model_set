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
import argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor, TimeoutError

from importlib import import_module
from transformers import pipeline
from dotenv import load_dotenv
from TTS.api import TTS  # Coqui TTS
import torch

# ---------------- CONFIG ----------------
load_dotenv()
CACHE_DIR = os.getenv("CACHE_DIR", "agent_cache/cache/")
ULTRAVOX_MODEL = os.getenv("ULTRAVOX_MODEL", "fixie-ai/ultravox-v0_4")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
FRAME_MS = int(os.getenv("FRAME_MS", "30"))  # must be 10, 20, or 30
SILENCE_MS = int(os.getenv("SILENCE_MS", "1000"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "350"))
TTS_POST_COOLDOWN_MS = int(os.getenv("TTS_POST_COOLDOWN_MS", "250"))

# TTS defaults
# NOTE: We’re switching to a single-speaker English model (no cloning).
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")
TTS_MODEL_NAME = os.getenv("TTS_MODEL_NAME", "tts_models/en/ljspeech/tacotron2-DDC")  # simple, safe model
SPEAKER_WAV = os.getenv("SPEAKER_WAV", "")  # not used by this model, but we keep the option for future

# Threading / timeouts
STT_TIMEOUT_SEC = float(os.getenv("STT_TIMEOUT_SEC", "8.0"))

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
    force=True
)

# Small helper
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


class VoiceAssistant:
    def __init__(
        self,
        sample_rate=SAMPLE_RATE,
        frame_ms=FRAME_MS,
        silence_ms=SILENCE_MS,
        min_speech_ms=MIN_SPEECH_MS,
        cache_dir=CACHE_DIR,
        vad_mode: int = 1,
        barge_in: bool = False,
    ):
        if frame_ms not in (10, 20, 30):
            raise ValueError("FRAME_MS must be one of (10, 20, 30)")

        # Torch hygiene (avoid CPU oversubscription)
        try:
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        except Exception:
            pass

        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(self.sample_rate * self.frame_ms / 1000)  # 160/320/480 at 16k
        self.frame_bytes = self.frame_samples * 2  # int16 mono
        self.silence_frames = int(max(1, round(silence_ms / self.frame_ms)))
        self.min_speech_frames = int(max(1, round(min_speech_ms / self.frame_ms)))
        self.tts_post_cooldown_s = TTS_POST_COOLDOWN_MS / 1000.0

        # Audio queue with backpressure
        self.q = queue.Queue(maxsize=50)

        # VAD and state flags
        self.vad = webrtcvad.Vad(vad_mode)
        self.isSpeaking = False
        self.barge_in = barge_in
        self.current_playback = None

        # Models
        self.ultravox = None
        self.tts = None
        self.speaker_id = "LJ"  # tacotron2-DDC is LJ Speech (female)

        # Readiness event
        self.models_ready = threading.Event()

        # Executors
        self.stt_pool = ThreadPoolExecutor(max_workers=1)

        # Load models in background
        threading.Thread(target=self._load_all_models, args=(cache_dir,), daemon=True).start()

    # ---------- Model loading & warmup ----------
    def _load_all_models(self, cache_dir):
        ok_tts = self._load_tts_simple()
        ok_uvx = self._load_ultravox_with_retries(cache_dir)
        if ok_tts and ok_uvx:
            self._warmup_models()
            self.models_ready.set()
            logging.info("✅ All models ready.")
        else:
            logging.error("❌ Models failed to load completely. Starting in degraded mode.")

    def _load_ultravox_with_retries(self, cache_dir, retries=3, delay=5):
        for i in range(retries):
            try:
                logging.info("Loading Ultravox model: %s (attempt %d/%d)", ULTRAVOX_MODEL, i + 1, retries)
                start = time.time()
                self.ultravox = pipeline(
                    model=ULTRAVOX_MODEL,
                    trust_remote_code=True,
                    device_map="cpu",            # set to "auto"/"cuda" if you have GPU
                    dtype="auto",                # fix deprecation (was torch_dtype)
                    cache_dir=cache_dir
                )
                logging.info("✅ Ultravox loaded in %.2fs", time.time() - start)
                return True
            except Exception:
                logging.exception("Ultravox load failed")
                time.sleep(delay * (2 ** i))
        return False

    def _load_tts_simple(self):
        """
        Load a straightforward, single-speaker Coqui TTS model that doesn't need
        any PyTorch 2.6 safe-unpickling allowlists.
        """
        try:
            logging.info("Loading Coqui TTS (%s)", TTS_MODEL_NAME)
            start = time.time()
            # CPU by default; set gpu=True if you have CUDA and want it
            self.tts = TTS(TTS_MODEL_NAME, gpu=False)
            logging.info("✅ TTS ready in %.2fs (voice: %s)", time.time() - start, self.speaker_id)
            return True
        except Exception as e:
            logging.error("❌ Failed to load TTS: %s", e)
            return False

    def _warmup_models(self):
        logging.info("Warming up models with tiny requests...")
        try:
            # Warmup STT with 100ms of silence
            dummy = (b"\x00\x00") * int(self.sample_rate * 0.1)
            _ = self._ultravox_process_audio_internal(dummy)
        except Exception:
            pass
        try:
            # Warmup TTS without playing (generate & discard)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                path = f.name
            # This model doesn't use speaker_wav; just synth minimal audio
            self.tts.tts_to_file(text=" ", file_path=path)
            try:
                os.remove(path)
            except Exception:
                pass
        except Exception:
            pass

    # ---------- Audio I/O ----------
    def audio_callback(self, indata, frames, time_info, status):
        if status:
            logging.debug(f"[Mic Status] {status}")
        # Drop-old strategy for backpressure
        b = indata.tobytes()
        try:
            self.q.put_nowait(b)
        except queue.Full:
            try:
                _ = self.q.get_nowait()
                self.q.put_nowait(b)
            except queue.Empty:
                pass

    # ---------- STT ----------
    def _ultravox_process_audio_internal(self, pcm_bytes: bytes) -> str:
        if self.ultravox is None:
            return ""

        # Convert 16-bit PCM mono 16k -> float32 [-1, 1]
        audio = np.frombuffer(pcm_bytes, dtype="<i2").astype("float32") / 32768.0

        resp = self.ultravox(
            {
                "audio": audio,
                "turns": [{"role": "system", "content": "You are a helpful assistant."}],
            },
            max_new_tokens=128,
        )

        if isinstance(resp, str):
            text = resp
        elif isinstance(resp, list) and len(resp) > 0:
            item = resp[0]
            if isinstance(item, dict) and "generated_text" in item:
                text = item["generated_text"]
            else:
                text = str(item)
        else:
            text = ""

        return text.strip()

    def ultrabox_process_audio(self, pcm_bytes: bytes) -> str:
        try:
            return self._ultravox_process_audio_internal(pcm_bytes)
        except Exception:
            logging.exception("Ultravox processing failed")
            return ""

    # ---------- TTS ----------
    def xtts_tts_play(self, text: str):
        """
        Kept function name for minimal diffs; now uses the simple TTS model.
        """
        if self.tts is None:
            logging.warning("[TTS] Model not ready yet")
            return
        text = text.strip() or " "
        logging.info("[TTS] Synthesizing reply: %s", text[:120] + ("..." if len(text) > 120 else ""))

        self.isSpeaking = True
        wav_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name

            # Simple single-speaker synth (no speaker_wav parameter for this model)
            self.tts.tts_to_file(text=text, file_path=wav_path)

            wave_obj = sa.WaveObject.from_wave_file(wav_path)
            play = wave_obj.play()
            self.current_playback = play
            play.wait_done()
            logging.info("[TTS] Playback finished.")
        finally:
            self.current_playback = None
            self.isSpeaking = False
            if wav_path:
                try:
                    os.remove(wav_path)
                except Exception:
                    pass
            time.sleep(self.tts_post_cooldown_s)

    # ---------- Main loop ----------
    def run(self):
        # Wait for models (with timeout)
        logging.info("Waiting for models to be ready...")
        if not self.models_ready.wait(timeout=120):
            logging.error("Models not fully ready after 120s; continuing (STT/TTS may be unavailable).")

        # Show devices for debugging
        try:
            logging.info("Available audio devices:")
            for idx, dev in enumerate(sd.query_devices()):
                logging.info(f"  [{idx}] {dev['name']} ({dev['max_input_channels']} in / {dev['max_output_channels']} out)")
        except Exception:
            pass

        # Deterministic audio frames
        blocksize = self.frame_samples
        logging.info("Opening microphone stream (rate=%d, frame_ms=%d, blocksize=%d)...",
                     self.sample_rate, self.frame_ms, blocksize)

        with sd.InputStream(
            samplerate=self.sample_rate,
            dtype="int16",
            channels=1,
            blocksize=blocksize,
            callback=self.audio_callback
        ):
            logging.info("🎤 Microphone active! Voice detection started — speak now...")
            frame_buffer = bytearray()
            speech_buffer = bytearray()
            silence_count = 0
            in_speech = False

            while True:
                # If we are speaking and barge-in is disabled, just idle a bit
                if self.isSpeaking and not self.barge_in:
                    time.sleep(0.02)
                    continue

                # If barge-in enabled and we detect user speech later, we'll stop playback below

                try:
                    data = self.q.get(timeout=1.0)
                except queue.Empty:
                    continue

                frame_buffer.extend(data)
                while len(frame_buffer) >= self.frame_bytes:
                    frame = bytes(frame_buffer[:self.frame_bytes])
                    del frame_buffer[:self.frame_bytes]

                    # If barge-in: if playback ongoing and we see speech, stop it
                    if self.barge_in and self.current_playback is not None:
                        # check speech quickly to decide barge-in
                        try:
                            if self.vad.is_speech(frame, self.sample_rate):
                                logging.info("[BARGE-IN] User started speaking — stopping TTS playback")
                                try:
                                    self.current_playback.stop()
                                except Exception:
                                    pass
                                self.current_playback = None
                                self.isSpeaking = False
                                # continue VAD as normal after stopping playback
                        except Exception:
                            pass

                    # Normal VAD logic (skip VAD if still speaking and barge-in disabled)
                    if self.isSpeaking and not self.barge_in:
                        continue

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
                            # End of utterance
                            speech_frames = max(0, len(speech_buffer) // self.frame_bytes)
                            dur_sec = speech_frames * (self.frame_ms / 1000.0)
                            logging.info(f"[VAD] Utterance captured ({dur_sec:.2f} s, {speech_frames} frames)")

                            transcript = ""
                            if speech_frames >= self.min_speech_frames:
                                future = self.stt_pool.submit(self.ultrabox_process_audio, bytes(speech_buffer))
                                try:
                                    transcript = future.result(timeout=STT_TIMEOUT_SEC)
                                except TimeoutError:
                                    logging.warning("[STT] Timeout after %.1fs", STT_TIMEOUT_SEC)
                                except Exception:
                                    logging.exception("STT failed")

                            reply = transcript if transcript else "Sorry, I didn't catch that."
                            logging.info(f"[Assistant Reply] {reply}")

                            # TTS in its own thread
                            tts_thread = threading.Thread(target=self.xtts_tts_play, args=(reply,), daemon=True)
                            tts_thread.start()

                            # Reset for next utterance
                            speech_buffer.clear()
                            silence_count = 0
                            in_speech = False


def parse_args():
    p = argparse.ArgumentParser(description="Low-latency Voice Assistant with VAD + Ultravox STT + Simple TTS")
    p.add_argument("--barge-in", action="store_true", help="Enable barge-in (stop TTS when user starts speaking)")
    p.add_argument("--vad-mode", type=int, default=1, choices=[0, 1, 2, 3], help="WebRTC VAD aggressiveness")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    assistant = VoiceAssistant(vad_mode=args.vad_mode, barge_in=args.barge_in)
    assistant.run()
