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
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
import torch
from config.config import Config
from call import initiate_call_with_payload, end_twilio_call
from twilio.twiml.voice_response import VoiceResponse, Connect
import audioop
import base64
from datetime import datetime, timedelta
import asyncio
torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    XttsArgs,
    BaseDatasetConfig
])
from TTS.api import TTS
# Fast Api Inialization
app = FastAPI(title="AI Voice Agent")

if not os.path.exists("audio"):
    os.makedirs("audio")

# Audio Mount
app.mount("/audio", StaticFiles(directory="audio"), name="audio")
emit_task_complete_flag = {"should_emit": False, "status": "inprogress"}

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
config = Config()

# ---------------- CONFIG ----------------
load_dotenv()
CACHE_DIR = os.getenv("CACHE_DIR", "agent_cache/cache/")
ULTRAVOX_MODEL = os.getenv("ULTRAVOX_MODEL", "fixie-ai/ultravox-v0_4")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
FRAME_MS = int(os.getenv("FRAME_MS", "30"))
SILENCE_MS = int(os.getenv("SILENCE_MS", "1000"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "350"))
TTS_POST_COOLDOWN_MS = int(os.getenv("TTS_POST_COOLDOWN_MS", "250"))

# TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")
TTS_GENDER = os.getenv("TTS_GENDER", "female")
# SPEAKER_WAV = os.getenv("SPEAKER_WAV", "")

# ---------------- CONFIG ----------------
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")
SPEAKER_WAV = os.getenv("SPEAKER_WAV", "")

# Pick a safe default from your XTTS v2 list
DEFAULT_XTTS_SPEAKER = os.getenv("DEFAULT_XTTS_SPEAKER", "Claribel Dervla")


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
    # Twilio streaming pacing (μ-law) — match Twilio example (320 bytes ≈ 40 ms @ 8 kHz)
    STREAM_CHUNK_SIZE = 320
    STREAM_SLEEP = 0.025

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

        # Outbound cooldown (prevents instant re-trigger after TTS)
        self.last_tts_time = datetime.min
        self.COOLDOWN_SECONDS = float(os.getenv("COOLDOWN_SECONDS", "0.6"))

        # Use configured or default speaker
        self.speaker_id = DEFAULT_XTTS_SPEAKER

        self.q = queue.Queue()
        self.vad = webrtcvad.Vad(vad_mode)
        self.isSpeaking = False
        self.ultravox = None
        self.tts = None

        # Preferred synthetic speaker id: "<gender>-<language>-1"
        self.speaker_id = f"{TTS_GENDER.lower()}-{TTS_LANGUAGE.lower()}-1"

        # ---- Background load for Ultravox ----
        threading.Thread(target=self._load_ultravox, args=(cache_dir,), daemon=True).start()

        # ---- Load XTTS immediately ----
        self._load_xtts()

    # =========================
    # Model loading
    # =========================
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
        except Exception:
            logging.exception("❌ Failed to load Ultravox")

    def _load_xtts(self):
        logging.info("Loading Coqui XTTS model (tts_models/multilingual/multi-dataset/xtts_v2)")
        try:
            self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
            if SPEAKER_WAV:
                logging.info("✅ XTTS ready (voice cloning from %s)", SPEAKER_WAV)
            else:
                # log available speakers for debugging
                try:
                    sm = self.tts.synthesizer.speaker_manager
                    logging.info("Available XTTS speakers: %s", list(sm.speakers.keys()))
                except Exception:
                    logging.warning("Could not inspect available XTTS speakers.")
                logging.info("✅ XTTS ready (synthetic voice: %s)", self.speaker_id)
        except Exception:
            logging.exception("❌ Failed to load XTTS")

    # =========================
    # Mic path (unchanged)
    # =========================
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
        if SPEAKER_WAV:
            return True, SPEAKER_WAV

        try:
            sm = self.tts.synthesizer.speaker_manager
            available = sm.speakers if sm else {}

            if self.speaker_id in available:
                return False, self.speaker_id

            if DEFAULT_XTTS_SPEAKER in available:
                logging.warning("[XTTS] Preferred speaker not found. Falling back to %s", DEFAULT_XTTS_SPEAKER)
                return False, DEFAULT_XTTS_SPEAKER

            if available:
                fallback = next(iter(available.keys()))
                logging.warning("[XTTS] No configured speaker found. Using first available: %s", fallback)
                return False, fallback

        except Exception:
            logging.exception("[XTTS] Error resolving speaker, using hardcoded fallback")

        # Final hardcoded fallback
        return False, DEFAULT_XTTS_SPEAKER

    def xtts_tts_play(self, text: str):
        """Local playback path (kept for mic testing)."""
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
                elif speaker_arg:
                    self.tts.tts_to_file(text=text, file_path=wav_path,
                                         speaker=speaker_arg, language=TTS_LANGUAGE)
                else:
                    self.tts.tts_to_file(text=text, file_path=wav_path,
                                         language=TTS_LANGUAGE)
            except KeyError as e:
                logging.warning("[XTTS] Speaker key error (%s). Retrying with default speaker.", e)
                self.tts.tts_to_file(text=text, file_path=wav_path, language=TTS_LANGUAGE)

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

    # ---------------- Main mic loop ----------------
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

    # =========================================================
    # Twilio WebSocket helpers (decode/encode/resample/stream)
    # =========================================================
    def _decode_twilio_media(self, msg) -> bytes:
        """
        Decode Twilio 'media' payload (μ-law 8k mono) -> PCM16 (LE) bytes at self.sample_rate.
        """
        payload_b64 = msg.get("media", {}).get("payload")
        if not payload_b64:
            return b""
        ulaw = base64.b64decode(payload_b64)
        pcm16_8k = audioop.ulaw2lin(ulaw, 2)  # μ-law -> 16-bit PCM mono

        # resample to your working rate if needed
        if self.sample_rate != 8000:
            return self._resample_pcm16(pcm16_8k, 8000, self.sample_rate)
        return pcm16_8k

    def _resample_pcm16(self, pcm16_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
        """Fast mono PCM16 resampler using audioop."""
        if src_rate == dst_rate:
            return pcm16_bytes
        converted, _ = audioop.ratecv(pcm16_bytes, 2, 1, src_rate, dst_rate, None)
        return converted

    async def _send_audio(self, audio_data: bytes, websocket: WebSocket, stream_sid: str) -> bool:
        """
        Send PCM16 (LE, mono) to Twilio as μ-law@8k in paced chunks.
        If self.sample_rate != 8000, resample to 8k for Twilio.
        """
        try:
            if self.sample_rate != 8000:
                audio_data = self._resample_pcm16(audio_data, self.sample_rate, 8000)
            ulaw = audioop.lin2ulaw(audio_data, 2)

            for i in range(0, len(ulaw), self.STREAM_CHUNK_SIZE):
                chunk = ulaw[i: i + self.STREAM_CHUNK_SIZE]
                if websocket.client_state.name != "CONNECTED":
                    return False
                await websocket.send_json({
                    "streamSid": stream_sid,
                    "event": "media",
                    "media": {"payload": base64.b64encode(chunk).decode()},
                })
                await asyncio.sleep(self.STREAM_SLEEP)
            return True
        except Exception:
            logging.exception("[Twilio] _send_audio failed")
            return False

    # async def _tts_and_stream(self, text: str, websocket: WebSocket, stream_sid: str):
    #     """Generate TTS with your XTTS and stream it back to Twilio."""
    #     if self.tts is None:
    #         logging.warning("[XTTS] Model not ready yet")
    #         return
    #     logging.info("[TTS] Synthesizing reply: %s", text)
    #     self.isSpeaking = True
    #     wav_path = None
    #     try:
    #         with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    #             wav_path = f.name

    #         use_wav, speaker_arg = self._resolve_xtts_speaker()
    #         try:
    #             if use_wav:
    #                 self.tts.tts_to_file(text=text, file_path=wav_path,
    #                                      speaker_wav=speaker_arg, language=TTS_LANGUAGE)
    #             elif speaker_arg:
    #                 self.tts.tts_to_file(text=text, file_path=wav_path,
    #                                      speaker=speaker_arg, language=TTS_LANGUAGE)
    #             else:
    #                 self.tts.tts_to_file(text=text, file_path=wav_path,
    #                                      language=TTS_LANGUAGE)
    #         except KeyError as e:
    #             logging.warning("[XTTS] Speaker key error (%s). Retrying with default speaker.", e)
    #             self.tts.tts_to_file(text=text, file_path=wav_path, language=TTS_LANGUAGE)

    #         # Read mono 16-bit PCM
    #         with wave.open(wav_path, "rb") as wf:
    #             ch, sw, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
    #             assert ch == 1 and sw == 2, "XTTS must output mono 16-bit PCM"
    #             pcm = wf.readframes(wf.getnframes())

    #         # Align to pipeline rate first (then _send_audio will take it to 8k if needed)
    #         if rate != self.sample_rate:
    #             pcm = self._resample_pcm16(pcm, rate, self.sample_rate)

    #         ok = await self._send_audio(pcm, websocket, stream_sid)
    #         if ok:
    #             logging.info("[TTS] Streamed %d bytes to Twilio", len(pcm))
    #         else:
    #             logging.warning("[TTS] Streaming to Twilio failed or disconnected")

    #         # Small cooldown to reduce barge-in glitches
    #         await asyncio.sleep(self.tts_post_cooldown_s)

    #     finally:
    #         self.isSpeaking = False
    #         # mark last TTS time for cooldown gating
    #         self.last_tts_time = datetime.utcnow()
    #         if wav_path:
    #             try:
    #                 os.remove(wav_path)
    #             except Exception:
    #                 pass
    
    
    def _is_bye(self,text: str) -> bool:
        t = (text or "").strip().lower()
        # be forgiving about punctuation/emoji/elongations
        return t.startswith("bye") or t in {"bye", "byee", "byeee", "goodbye", "good bye"}

    async def _tts_and_stream(self, text: str, websocket: WebSocket, stream_sid: str):
        """Generate TTS with your XTTS and stream it back to Twilio."""
        if self.tts is None:
            logging.warning("[XTTS] Model not ready yet")
            return

        say_goodbye = self._is_bye(text)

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
                elif speaker_arg:
                    self.tts.tts_to_file(text=text, file_path=wav_path,
                                        speaker=speaker_arg, language=TTS_LANGUAGE)
                else:
                    self.tts.tts_to_file(text=text, file_path=wav_path,
                                        language=TTS_LANGUAGE)
            except KeyError as e:
                logging.warning("[XTTS] Speaker key error (%s). Retrying with default speaker.", e)
                self.tts.tts_to_file(text=text, file_path=wav_path, language=TTS_LANGUAGE)

            # Read mono 16-bit PCM
            with wave.open(wav_path, "rb") as wf:
                ch, sw, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
                assert ch == 1 and sw == 2, "XTTS must output mono 16-bit PCM"
                pcm = wf.readframes(wf.getnframes())

            if rate != self.sample_rate:
                pcm = self._resample_pcm16(pcm, rate, self.sample_rate)

            ok = await self._send_audio(pcm, websocket, stream_sid)
            if ok:
                logging.info("[TTS] Streamed %d bytes to Twilio", len(pcm))
            else:
                logging.warning("[TTS] Streaming to Twilio failed or disconnected")

            # Small cooldown to reduce barge-in glitches
            await asyncio.sleep(self.tts_post_cooldown_s)

            # --- If we said bye, end the call and close the WS ---
            if say_goodbye:
                try:
                    end_twilio_call()  # your function; uses CURRENT_CALL_SID + creds
                except Exception as e:
                    logging.warning(f"end_twilio_call() failed: {e}")
                try:
                    await websocket.close()
                except Exception:
                    pass
                return

        finally:
            self.isSpeaking = False
            self.last_tts_time = datetime.utcnow()
            if wav_path:
                try:
                    os.remove(wav_path)
                except Exception:
                    pass

    # =========================================================
    # Twilio WebSocket entrypoint
    # =========================================================
    async def handle_websocket(self, websocket: WebSocket):
        try:
            await websocket.accept()
            logging.info("[Twilio] WebSocket accepted.")
        except Exception as e:
            logging.error(f"[Twilio] accept failed: {e}")
            return

        # Keep IDs local to this connection
        call_sid = None
        stream_sid = None

        frame_buffer = bytearray()
        speech_buffer = bytearray()
        silence_count = 0
        reply_count = 0
        in_speech = False

        try:
            while True:
                msg = await websocket.receive_json()
                event = msg.get("event")

                if event == "start":
                    start = msg.get("start", {}) or {}
                    stream_sid = start.get("streamSid")
                    call_sid = start.get("callSid")  # <-- here
                    os.environ["CURRENT_CALL_SID"] = call_sid  # store for status callback use
                    account_sid = start.get("accountSid")  # optional but handy

                    logging.info(
                        "[Twilio] Stream started  streamSid=%s  callSid=%s  accountSid=%s",
                        stream_sid, call_sid, account_sid
                    )
                    continue

                if event == "stop":
                    os.environ["CURRENT_CALL_SID"] = ""
                    logging.info("[Twilio] Stop received  streamSid=%s  callSid=%s", stream_sid, call_sid)
                    break

                if event != "media":
                    # handle 'mark' or other events if you use them
                    continue

                # --- existing media handling unchanged ---
                pcm16 = self._decode_twilio_media(msg)
                if not pcm16:
                    continue

                if self.isSpeaking or (datetime.utcnow() - self.last_tts_time).total_seconds() < self.COOLDOWN_SECONDS:
                    continue

                frame_buffer.extend(pcm16)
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
                            logging.info("[VAD] Voice detected — recording...  callSid=%s", call_sid)
                    else:
                        if is_speech:
                            speech_buffer.extend(frame)
                            silence_count = 0
                        else:
                            silence_count += 1

                        if silence_count >= self.silence_frames:
                            speech_frames = max(0, len(speech_buffer) // self.frame_bytes)
                            dur_sec = speech_frames * (self.frame_ms / 1000.0)
                            logging.info(
                                "[VAD] Utterance captured (%0.2f s, %d frames)  streamSid=%s  callSid=%s",
                                dur_sec, speech_frames, stream_sid, call_sid
                            )

                            if speech_frames >= self.min_speech_frames:
                                try:
                                    transcript = self.ultrabox_process_audio(bytes(speech_buffer))
                                except Exception:
                                    logging.exception("Ultravox processing failed")
                                    transcript = ""
                                if reply_count < 5:
                                    reply = transcript if transcript else "Sorry, I didn't catch that."
                                    reply_count += 1
                                else:
                                    reply = "bye"
                                    logging.info("[Assistant Reply] %s (max replies reached)", reply)
                                    asyncio.create_task(self._tts_and_stream(reply, websocket, stream_sid))
                                    return  # end the loop/connection

                                # reply = transcript if transcript else "Sorry, I didn't catch that."
                                # logging.info("[Assistant Reply] %s  callSid=%s", reply, call_sid)

                                asyncio.create_task(self._tts_and_stream(reply, websocket, stream_sid))
                            else:
                                logging.info("[VAD] Ignored short utterance  callSid=%s", call_sid)

                            speech_buffer.clear()
                            silence_count = 0
                            in_speech = False

        except WebSocketDisconnect:
            logging.info("[Twilio] WebSocket disconnected  streamSid=%s  callSid=%s", stream_sid, call_sid)
        except Exception as e:
            logging.error(f"[Twilio] WebSocket error: {e}", exc_info=True)
        finally:
            logging.info("[Twilio] WebSocket closed  streamSid=%s  callSid=%s", stream_sid, call_sid)


@app.post("/twilio/call-status")
async def call_status(request: Request):
    try:
        # Extract Call SID and Call Status from Twilio callback (form data)
        form_data = await request.form()  # Parse form-encoded data

        # Log the full form data for debugging
        logger.info(f"Full incoming form data: {form_data}")

        # Extract the Call SID and Call Status from the form data
        call_sid = form_data.get("CallSid")
        status = form_data.get("CallStatus")
        duration = form_data.get("CallDuration")
        timestamp = form_data.get("Timestamp")
        Direction = form_data.get("Direction")

        logger.info(
            f"Call Status Callback Received. Call SID: {call_sid}, Status: {status}"
        )

        # Handle different call statuses from Twilio
        if status == "completed":
            logger.info(f"Call SID {call_sid} completed successfully.")
            
            # emit_task_complete_flag["should_emit"] = True
            # emit_task_complete_flag["status"] = "completed"

        elif status == "busy":
            logger.warning(f"Call SID {call_sid} was busy.")
            # kafka_producer.send(
            #     config.TOPIC_FAILED,
            #     {
            #         "task_id": os.getenv("CURRENT_TASK_ID"),
            #         "status": "call_failed",
            #         "reason": "busy",
            #         "duration": duration,
            #         "timestamp": timestamp,
            #         "Direction": Direction,
            #     },
            # )
            # emit_task_complete_flag["should_emit"] = True
            # emit_task_complete_flag["status"] = "failed"
        elif status == "failed":
            logger.error(f"Call SID {call_sid} failed.")
            # kafka_producer.send(
            #     config.TOPIC_FAILED,
            #     {
            #         "task_id": os.getenv("CURRENT_TASK_ID"),
            #         "status": "call_failed",
            #         "reason": "Call failed",
            #         "duration": duration,
            #         "timestamp": timestamp,
            #         "Direction": Direction,
            #     },
            # )
            # emit_task_complete_flag["should_emit"] = True
            # emit_task_complete_flag["status"] = "failed"
        elif status == "no-answer":
            logger.warning(f"Call SID {call_sid} was not answered.")
            # kafka_producer.send(
            #     config.TOPIC_FAILED,
            #     {
            #         "task_id": os.getenv("CURRENT_TASK_ID"),
            #         "status": "call_failed",
            #         "reason": "No answer",
            #         "duration": duration,
            #         "timestamp": timestamp,
            #         "Direction": Direction,
            #     },
            # )
            # emit_task_complete_flag["should_emit"] = True
            # emit_task_complete_flag["status"] = "failed"
        elif status == "in-progress":
            logger.info(f"Call SID {call_sid} is in progress.")
            # emit_task_complete_flag["should_emit"] = False
            # emit_task_complete_flag["status"] = "inprogress"
        else:
            logger.info(f"Unknown status for Call SID {call_sid}: {status}")

        # Return a successful response to Twilio
        return {"status": "OK"}

    except Exception as e:
        logger.error(f"Error handling call status: {str(e)}")
        # kafka_producer.send(
        #     config.TOPIC_FAILED,
        #     {
        #         "task_id": os.getenv("CURRENT_TASK_ID"),
        #         "status": "call_failed",
        #         "reason": f"Error handling call status: {str(e)}",
        #     },
        # )
        # raise HTTPException(status_code=500, detail="Error processing call status")


@app.post("/twilio/inbound-call")
async def inbound_call(request: Request):
    try:
        # kafka_producer.send(
        #     config.TOPIC_PENDING, {"task_id": os.getenv("CURRENT_TASK_ID")}
        # )
        response = VoiceResponse()
        connect = Connect()
        connect.stream(url=f"wss://{config.PUBLIC_DOMAIN}/Custom-Voice-Agent-websocket")
        response.append(connect)
        response.say("Goodbye.")
        return Response(content=str(response), media_type="application/xml")
    except Exception as e:
        logger.error(f"[INBOUND ERROR] {e}")
        # kafka_producer.send(config.TOPIC_FAILED, f"inbound_call_failed|{e}")
        raise HTTPException(status_code=500, detail="Failed to create Twilio stream")

# ---------------- Run ----------------
# if __name__ == "__main__":
#     assistant = VoiceAssistant()
#     assistant.run()
assistant = VoiceAssistant()
@app.websocket("/Custom-Voice-Agent-websocket")
async def agent_websocket(websocket: WebSocket):
    try:
        await assistant.handle_websocket(websocket)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected cleanly.")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)


def main():
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()