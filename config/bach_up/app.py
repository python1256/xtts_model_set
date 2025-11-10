import os
import queue
import sounddevice as sd
import webrtcvad
import subprocess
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

# Load .env if present
load_dotenv()

# ---------------- CONFIG ----------------
CACHE_DIR = os.getenv("CACHE_DIR", "agent_cache/cache/")
KOKORO_CLI = os.getenv("KOKORO_CLI", "kokoro-tts")
ULTRAVOX_MODEL = os.getenv("ULTRAVOX_MODEL", "fixie-ai/ultravox-v0_4")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
FRAME_MS = int(os.getenv("FRAME_MS", "30"))
SILENCE_MS = int(os.getenv("SILENCE_MS", "1000"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "350"))
TTS_POST_COOLDOWN_MS = int(os.getenv("TTS_POST_COOLDOWN_MS", "250"))
KOKORO_MAX_CHARS = int(os.getenv("KOKORO_MAX_CHARS", "1500"))

logging.basicConfig(
    level=logging.DEBUG,  # 👈 DEBUG to capture all details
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
                 kokoro_cli=KOKORO_CLI,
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

        self.kokoro_cli = kokoro_cli
        self.kokoro_path = which_cmd(kokoro_cli)
        if not self.kokoro_path:
            logging.warning("kokoro-tts CLI not found in PATH.")

        self.q = queue.Queue()
        self.vad = webrtcvad.Vad(vad_mode)
        self.isSpeaking = False

        logging.info("Loading Ultravox model %s...", ultravox_model)
        self.ultravox = pipeline(
            model=ultravox_model,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype="auto",
            cache_dir=cache_dir
        )
        logging.info("Ultravox model ready.")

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


    def _kokoro_generate_and_play(self, text_chunk: str) -> bool:
        voice = os.getenv("KOKORO_VOICE", "af_sarah")
        logging.debug(f"[TTS] Generating audio with Kokoro (voice={voice}): {text_chunk}")
        if not self.kokoro_path:
            return False
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(text_chunk)
            tf_path = tf.name
        _, wav_path = tempfile.mkstemp(suffix=".wav")
        try:
            cmd = [
                self.kokoro_path,
                tf_path,
                wav_path,
                "--voice", voice,
                "--format", "wav",
                "--model", "kokoro-v1.0.onnx",
                "--voices", "voices-v1.0.bin",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if proc.returncode != 0 or not os.path.exists(wav_path):
                logging.error("kokoro-tts failed: %s", proc.stderr)
                return False
            wave_obj = sa.WaveObject.from_wave_file(wav_path)
            play = wave_obj.play()
            play.wait_done()
            return True
        finally:
            try:
                os.remove(tf_path)
                if os.path.exists(wav_path):
                    os.remove(wav_path)
            except Exception:
                pass

    def kokoro_tts_play(self, text: str):
        logging.info(f"[TTS] Starting synthesis/playback for reply: {text}")
        self.isSpeaking = True
        chunks = chunk_text_by_sentences(text, max_chars=KOKORO_MAX_CHARS)
        if not chunks:
            self.isSpeaking = False
            return
        for i, ch in enumerate(chunks):
            logging.info("[TTS] Chunk %d/%d", i+1, len(chunks))
            ok = self._kokoro_generate_and_play(ch)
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
                                tts_thread = threading.Thread(target=self.kokoro_tts_play, args=(reply,), daemon=True)
                                tts_thread.start()
                            else:
                                logging.info("[VAD] Ignored short utterance")

                            speech_buffer.clear()
                            silence_count = 0
                            in_speech = False


if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run()
