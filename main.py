import os
import queue
import sounddevice as sd
import webrtcvad
import simpleaudio as sa
import logging
import ssl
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
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Query
from fastapi.middleware.cors import CORSMiddleware
import aiohttp
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
import torch
from config.config import Config
from call import initiate_call_with_payload
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream, Parameter
import audioop
import base64
from datetime import datetime, timedelta
import asyncio
from pydantic import BaseModel
import numpy as np
import subprocess
import glob
from twilio.rest import Client
from dataclasses import dataclass, field
from pymongo import MongoClient
from bson import ObjectId

MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb+srv://provaantechnew:prodbuser123april@pro-cluster.b88by.mongodb.net/?retryWrites=true&w=majority&appName=pro-cluster"
)
MONGO_DB = os.getenv("MONGO_DB", "test")
MONGO_AGENT_COLLECTION = os.getenv("MONGO_AGENT_COLLECTION", "agentcreations")
MONGO_CALLLOG_COLLECTION = os.getenv("MONGO_CALLLOG_COLLECTION", "callsTestlogs")

_mongo = MongoClient(MONGO_URI)
_db = _mongo[MONGO_DB]
_agents = _db[MONGO_AGENT_COLLECTION]
_calls = _db[MONGO_CALLLOG_COLLECTION]

# Allowlist Coqui classes for torch.load(weights_only=False path used by TTS today)
torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    XttsArgs,
    BaseDatasetConfig
])


# --- Config ---
SOUND_DIR = Path(os.getenv("SOUND_DIR", "/home/ubuntu/voice-clonning-node/cloner/sounds")).resolve()
API_KEY = os.getenv("API_KEY", "change-me")  # set a real secret in the environment
ALLOWED_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
MAX_BYTES = 50 * 1024 * 1024  # 50MB
# ---------------- FastAPI ----------------
app = FastAPI(title="AI Voice Agent")
os.makedirs("audio", exist_ok=True)
app.mount("/audio", StaticFiles(directory="audio"), name="audio")
emit_task_complete_flag = {"should_emit": False, "status": "inprogress"}

# ---------------- Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
    force=True
)
logger = logging.getLogger(__name__)
config = Config()

# ---------------- CONFIG ----------------
load_dotenv()
CACHE_DIR = os.getenv("CACHE_DIR", "agent_cache/cache/")
ULTRAVOX_MODEL = os.getenv("ULTRAVOX_MODEL", "fixie-ai/ultravox-v0_4")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "8000"))  # Set to 8000 for Twilio
FRAME_MS = int(os.getenv("FRAME_MS", "30"))
SILENCE_MS = int(os.getenv("SILENCE_MS", "1000"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "350"))
TTS_POST_COOLDOWN_MS = int(os.getenv("TTS_POST_COOLDOWN_MS", "250"))

TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en")
TTS_GENDER = os.getenv("TTS_GENDER", "female")
SPEAKER_WAV = os.getenv("SPEAKER_WAV", "")



import time
from contextlib import asynccontextmanager
# --- Mongo bootstrapping (replace your current block) ---
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError

def mongo_ping() -> dict:
    """Return {'ok': bool, 'latency_ms': float | None, 'error': str | None}."""
    try:
        start = time.monotonic()
        # Atlas & MongoD: 'ping' is the canonical health command
        _mongo.admin.command("ping")
        latency = (time.monotonic() - start) * 1000.0
        return {"ok": True, "latency_ms": round(latency, 1), "error": None}
    except ServerSelectionTimeoutError as e:
        return {"ok": False, "latency_ms": None, "error": f"server selection timeout: {e}"}
    except PyMongoError as e:
        return {"ok": False, "latency_ms": None, "error": f"pymongo: {e}"}
    except Exception as e:
        return {"ok": False, "latency_ms": None, "error": f"unknown: {e}"}

async def try_ws_connect(url: str, timeout: float = 3.0) -> dict:
    """Quickly test reachability of a WS endpoint (like your TTS WS)."""
    try:
        start = time.monotonic()
        async with aiohttp.ClientSession() as sess:
            async with sess.ws_connect(url, timeout=timeout) as ws:
                # optional: send a lightweight ping frame
                await ws.ping()
                await asyncio.sleep(0)  # yield once
        latency = (time.monotonic() - start) * 1000.0
        return {"ok": True, "latency_ms": round(latency, 1), "error": None}
    except Exception as e:
        return {"ok": False, "latency_ms": None, "error": str(e)}

# @dataclass
# class CallSession:
#     call_sid: str
#     stream_sid: str | None = None
#     takker: str = "general"         # "questioner" | "general"
#     is_speaking: bool = False
#     last_tts_done_mono: float = 0.0
#     hr_q_index: int = 0
#     hr_answers: list = field(default_factory=list)
#     hr_active: bool = False
#     voice_id : str = "default"
#     is_predefined_speaker: bool = True


@dataclass
class CallSession:
    call_sid: str
    stream_sid: str | None = None
    takker: str = "general"
    is_speaking: bool = False
    last_tts_done_mono: float = 0.0
    hr_q_index: int = 0
    hr_answers: list = field(default_factory=list)
    hr_active: bool = False
    voice_id : str = "default"
    is_predefined_speaker: bool = True
    tts_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    stt_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    system_prompt_id: str | None = None
    system_prompt_text: str | None = None
    transcript_enabled: bool = False
    transcript_log: list = field(default_factory=list)   # [{"who":"user|agent","text":"...","ts":iso}]
    recording_enabled: bool = False
    recording_sid: str | None = None
    recording_url: str | None = None
    max_duration_s: int = 0
    time_exceed_message: str | None = None
    call_started_mono: float = 0.0
    conversation: list = field(default_factory=list)

AUDIO_PLACEHOLDER = "<audio>"

_AUDIO_PH_RE = re.compile(r"<\s*audio\s*>", re.I)

def _strip_audio_placeholders(text: str) -> str:
    return _AUDIO_PH_RE.sub("", text or "")


# def _strip_audio_placeholders(text: str) -> str:
#     """Remove ANY audio placeholder-ish tokens from arbitrary text."""
#     if not text:
#         return ""
#     return _AUDIO_PH_RE.sub("[audio]", text)

def _sanitize_turn(turn: dict) -> dict:
    return {
        "role": turn.get("role", "user"),
        "content": _strip_audio_placeholders(turn.get("content", "")),
    }
    
    

def _safe_object_id(s: str) -> ObjectId | None:
    try:
        return ObjectId(s)
    except Exception:
        return None

def fetch_agent_by_systemprompt_id(sp_id: str) -> dict | None:
    oid = _safe_object_id(sp_id)
    if not oid:
        return None
    # body you showed lives in MONGO_AGENT_COLLECTION
    return _agents.find_one({"systemPrompt": sp_id}) or _agents.find_one({"_id": oid})

def fetch_system_prompt_text(sp_id: str) -> str | None:
    # Some setups store the prompt right in the same doc (your screenshot’s systemPrompt looks like an embedded object).
    # Try both patterns: embedded or separate “prompts” collection.
    doc = fetch_agent_by_systemprompt_id(sp_id)
    if doc and isinstance(doc.get("systemPrompt"), dict):
        # screenshot-like: {"promptName":"...", "promptDescription":"..."}
        return doc["systemPrompt"].get("promptDescription") or doc["systemPrompt"].get("promptName")
    # If it's just an ID string to another collection:
    prompts = _db.get_collection("prompts")
    if prompts:
        p = prompts.find_one({"_id": _safe_object_id(sp_id)}) or prompts.find_one({"id": sp_id})
        if p:
            return p.get("promptDescription") or p.get("text") or p.get("content")
    return None

 
def load_agent_config(agent_id: str):
    try:
        # agentId is a UUID-like string in your doc, not the Mongo _id
        agent = _agents.find_one({"agentId": agent_id})
        if not agent:
            logger.warning(f"No agent found for agentId={agent_id}")
            return None

        # parse "298s" → 298
        def _secs(v):
            if not v:
                return 0
            s = str(v).strip().lower()
            return int(s[:-1]) if s.endswith("s") and s[:-1].isdigit() else (int(s) if s.isdigit() else 0)

        return {
            "system_prompt_text": (agent.get("systemPrompt") or {}).get("promptDescription", ""),
            "voice_id": (agent.get("voice") or {}).get("voiceId"),
            "first_speaking": bool(agent.get("firstSpeaking", False)),
            "first_text": ((agent.get("firstSpeakerSettings") or {}).get("agent") or {}).get("text", ""),
            "transcript": bool(agent.get("transcript", False)),
            "call_recording": bool(agent.get("callRecording", False)),
            "max_duration_sec": _secs(agent.get("maxDuration")),
            "time_exceed_message": agent.get("timeExceedMessage") or "",
        }
    except Exception as e:
        logger.error(f"Error loading agent config: {e}")
        return None
        
# ---------------- VoiceAssistant ----------------
class VoiceAssistant:
    STREAM_CHUNK_SIZE = 320   # ~40ms @ 8k mu-law
    STREAM_SLEEP = 0.045
    TTS_WS_URL="ws://localhost:8080/ws/tts_8khz"
    DEFAULT_XTTS_SPEAKER = os.getenv("DEFAULT_XTTS_SPEAKER", "Claribel Dervla")
    
    MAX_TTS_CHARS = 300
    HR_QUESTIONS = [
        "What is your full name?",
        "What is your email address?",
        "What is your phone number?",
        "What position are you applying for?",
        "What is your total years of experience?",
        "What is your current company or most recent employer?",
        "What is your current location and preferred work location?",
        "What is your notice period or earliest start date?",
        "What are your salary expectations?",
        "Do you have any constraints or accommodations we should be aware of?"
    ]

    FINAL_MESSAGE = (
            "Thank you for your time. We have collected all the required information. "
            "Our HR team will review and reach out to you shortly. Goodbye."
    )
        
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

        self.last_tts_time = datetime.min
        # self.COOLDOWN_SECONDS = float(os.getenv("COOLDOWN_SECONDS", "0.6"))

        self.q = queue.Queue()
        self.vad = webrtcvad.Vad(vad_mode)
        self.isSpeaking = False

        # Preferred synthetic speaker id: "<gender>-<language>-1"
        # self.speaker_id = f"{TTS_GENDER.lower()}-{TTS_LANGUAGE.lower()}-1"
        self.call_id=None
        self.hr_sessions = {}
        self.call_modes = {}
        self.sessions_lock = asyncio.Lock() 

        self.ultravox = None
        self.sessions: dict[str, CallSession] = {}   # call_sid -> session
        self.by_stream: dict[str, str] = {}          # stream_sid -> call_sid
        # self.sessions_lock = threading.Lock()
        # in __init__
        self.PRE_TTS_DELAY_S = float(os.getenv("PRE_TTS_DELAY_S", "1.5"))      # gap after ASR, before TTS starts
        self.FIRST_CHUNK_PREROLL_S = float(os.getenv("FIRST_CHUNK_PREROLL_S", "0.25"))  # helps avoid clipped first words
        self.POST_TTS_GRACE_S = float(os.getenv("POST_TTS_GRACE_S", "1.0"))    # gap after TTS ends to let user start
        self.takker = None
        # use monotonic clock for cooldowns
        self.last_tts_done_mono = time.monotonic() - 9999

        # OPTIONAL: keep your existing env var but wire it to the grace you want
        self.COOLDOWN_SECONDS = self.POST_TTS_GRACE_S
        # self.stt_global = asyncio.Semaphore(int(os.getenv("STT_CONCURRENCY", "2")))
        # self.tts_global = asyncio.Semaphore(int(os.getenv("TTS_CONCURRENCY", "4")))

        threading.Thread(target=self._load_ultravox, args=(cache_dir,), daemon=True).start()
        
    def _bind_stream_locked(self, sess: "CallSession", new_stream_sid: str | None):
    # must be called while holding sessions_lock
        old = sess.stream_sid
        if old and old != new_stream_sid:
            self.by_stream.pop(old, None)   # remove stale mapping
        sess.stream_sid = new_stream_sid
        if new_stream_sid:
            self.by_stream[new_stream_sid] = sess.call_sid

    # def _get_or_create_session(self, call_sid: str, stream_sid: str | None = None) -> "CallSession":
    #     with self.sessions_lock:
    #         sess = self.sessions.get(call_sid)
    #         if not sess:
    #             sess = CallSession(call_sid=call_sid, stream_sid=stream_sid)
    #             self.sessions[call_sid] = sess
    #         if stream_sid:
    #             sess.stream_sid = stream_sid
    #             self.by_stream[stream_sid] = call_sid
    #         return sess

    # def _get_session_by_call(self, call_sid: str) -> "CallSession | None":
    #     with self.sessions_lock:
    #         return self.sessions.get(call_sid)

    # def _get_session_by_stream(self, stream_sid: str) -> "CallSession | None":
    #     with self.sessions_lock:
    #         call_sid = self.by_stream.get(stream_sid)
    #         return self.sessions.get(call_sid) if call_sid else None

    # def _end_session(self, call_sid: str):
    #     with self.sessions_lock:
    #         sess = self.sessions.pop(call_sid, None)
    #         if sess and sess.stream_sid:
    #             self.by_stream.pop(sess.stream_sid, None)
    
    
    async def _get_or_create_session(self, call_sid: str, stream_sid: str | None = None) -> "CallSession":
        async with self.sessions_lock:
            sess = self.sessions.get(call_sid)
            if not sess:
                sess = CallSession(call_sid=call_sid, stream_sid=None)
                self.sessions[call_sid] = sess
            if stream_sid:
                self._bind_stream_locked(sess, stream_sid)
            return sess

    async def _get_session_by_call(self, call_sid: str) -> "CallSession | None":
        async with self.sessions_lock:
            return self.sessions.get(call_sid)

    async def _get_session_by_stream(self, stream_sid: str) -> "CallSession | None":
        async with self.sessions_lock:
            call_sid = self.by_stream.get(stream_sid)
            return self.sessions.get(call_sid) if call_sid else None

    async def _end_session(self, call_sid: str):
        async with self.sessions_lock:
            sess = self.sessions.pop(call_sid, None)
            if sess and sess.stream_sid:
                self.by_stream.pop(sess.stream_sid, None)            
                
    async def _hr_start_session(self, call_sid: str):
        sess = await self._get_or_create_session(call_sid)
        sess.hr_q_index = 0
        sess.hr_answers = []
        sess.hr_active = True


    async def _hr_next_prompt(self, call_sid: str) -> str:
        sess = await self._get_session_by_call(call_sid)
        if not sess or not sess.hr_active:
            return ""
        idx = sess.hr_q_index
        if idx < len(self.HR_QUESTIONS):
            return f"Question {idx + 1} of {len(self.HR_QUESTIONS)}. {self.HR_QUESTIONS[idx]}"
        sess.hr_active = False
        return self.FINAL_MESSAGE


    # async def _build_ultravox_system_prompt(self, call_sid: str) -> str:
    #     """
    #     Returns a single system prompt string (no placeholders, no angle brackets).
    #     """
    #     sess = await self._get_session_by_call(call_sid)
    #     takker = (sess.takker if sess else "general")

    #     if takker == "questioner" and sess and sess.hr_active and sess.hr_q_index < len(self.HR_QUESTIONS):
    #         current_q = self.HR_QUESTIONS[sess.hr_q_index]
    #         # STT/translate into a short answer for the HR question
    #         return (
    #             "You are a speech transcriber. "
    #             "Listen to the caller and produce ONLY a concise English answer. "
    #             "If the speech is not English, translate to natural English. "
    #             f"Current question: {current_q}. "
    #             "No prefaces, no bullets, no extra sentences—just the short answer."
    #         )
    #     else:
    #         # GENERAL mode: understand and ANSWER succinctly
    #         return (
    #             "You are a helpful call assistant. "
    #             "Listen to the caller and reply with a short, direct answer in natural English "
    #             "(1 short sentences). Avoid fillers. "
    #             "Do not include a transcript or explanations—OUTPUT ONLY your answer."
    #         )
    # # ---------- Model loading ----------
    def _load_ultravox(self, cache_dir):
        logging.info("Loading Ultravox model: %s", ULTRAVOX_MODEL)
        try:
            # Clear GPU memory before loading
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Try loading with FP16 to reduce memory usage
            try:
                self.ultravox = pipeline(
                    model=ULTRAVOX_MODEL,
                    trust_remote_code=True,
                    device_map="auto",
                    dtype=torch.float16,
                    cache_dir=cache_dir
                )
                logging.info("✅ Ultravox model loaded!")
            except TypeError:
                self.ultravox = pipeline(
                    model=ULTRAVOX_MODEL,
                    trust_remote_code=True,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    cache_dir=cache_dir
                )
                logging.info("✅ Ultravox model loaded!")
        except Exception:
            logging.exception("❌ Failed to load Ultravox")
    
    def _resample_pcm16(self, pcm16_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
        if src_rate == dst_rate:
            return pcm16_bytes
        converted, _ = audioop.ratecv(pcm16_bytes, 2, 1, src_rate, dst_rate, None)
        return converted

    def _decode_twilio_media(self, msg) -> bytes:
        payload_b64 = msg.get("media", {}).get("payload")
        if not payload_b64:
            return b""
        ulaw = base64.b64decode(payload_b64)
        pcm16_8k = audioop.ulaw2lin(ulaw, 2)
        if self.sample_rate != 8000:
            return self._resample_pcm16(pcm16_8k, 8000, self.sample_rate)
        return pcm16_8k       
    # ---------- STT ----------
    # def ultrabox_process_audio(self, pcm_bytes: bytes, call_sid: str) -> str:
    #     if self.ultravox is None:
    #         logging.warning("[Ultravox] Model not ready yet")
    #         return ""
    #     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    #         tmp_path = tmp.name
    #     try:
    #         with wave.open(tmp_path, "wb") as wf:
    #             wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sample_rate)
    #             wf.writeframes(pcm_bytes)

    #         import librosa, re
    #         audio, _ = librosa.load(tmp_path, sr=self.sample_rate)

    #         turns = self._build_ultravox_turns(call_sid)
    #         resp = self.ultravox({"audio": audio, "turns": turns, "sampling_rate": self.sample_rate},
    #                             max_new_tokens=128, do_sample=False, temperature=0.1, top_p=0.9)

    #         if isinstance(resp, str):
    #             text = resp
    #         elif isinstance(resp, list) and resp and isinstance(resp[0], dict) and "generated_text" in resp[0]:
    #             text = resp[0]["generated_text"]
    #         else:
    #             text = ""
    #         text = re.sub(r"^(assistant|bot)\s*[:\-]\s*", "", text, flags=re.I).strip()
    #         return text.splitlines()[0].strip()
    #     finally:
    #         try: os.remove(tmp_path)
    #         except Exception: pass
    
    # def ultrabox_process_audio(self, pcm_bytes: bytes, call_sid: str) -> str:
    #     """
    #     Legacy-compatible Ultravox call:
    #     - pass `audio` (singular), NOT `audios`
    #     - send a single system turn (no placeholders)
    #     - force concise English output
    #     - if takker == "questioner", include the current HR question as context
    #     """
    #     if self.ultravox is None:
    #         logging.warning("[Ultravox] Model not ready yet")
    #         return ""

    #     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    #         tmp_path = tmp.name
    #     try:
    #         # write 16-bit mono wav
    #         with wave.open(tmp_path, "wb") as wf:
    #             wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sample_rate)
    #             wf.writeframes(pcm_bytes)

    #         import librosa, re, numpy as np
    #         audio, _ = librosa.load(tmp_path, sr=self.sample_rate)
    #         audio = audio.astype(np.float32)  # some builds are strict on dtype

    #         # Build a single system prompt, tailored per call
    #         sess = self._get_session_by_call(call_sid)
    #         takker = (sess.takker if sess else "general")

    #         system_prompt = (
    #             "You are a speech transcriber. "
    #             "Transcribe the caller's speech into English only. "
    #             "If it is not English, translate to natural English. "
    #             "Return ONLY the caller's concise answer text—no explanations, no bullets, no extra sentences."
    #         )

    #         if takker == "questioner" and sess and sess.hr_active and sess.hr_q_index < len(self.HR_QUESTIONS):
    #             current_q = self.HR_QUESTIONS[sess.hr_q_index]
    #             # Add light context to help the model stay on-point
    #             system_prompt += f" Current question is: {current_q}. Keep the answer short."

    #         # === legacy, working shape ===
    #         payload = {
    #             "audio": audio,                 # <-- singular 'audio' (legacy path)
    #             "turns": [{"role": "system", "content": system_prompt}],
    #             "sampling_rate": self.sample_rate,
    #         }

    #         resp = self.ultravox(
    #             payload,
    #             max_new_tokens=96,
    #             do_sample=False,
    #             temperature=0.0,
    #         )

    #         # robust extraction
    #         if isinstance(resp, str):
    #             text = resp
    #         elif isinstance(resp, list) and resp and isinstance(resp[0], dict) and "generated_text" in resp[0]:
    #             text = resp[0]["generated_text"]
    #         else:
    #             text = ""

    #         # Clean labels / extra lines
    #         text = re.sub(r"^(assistant|bot)\s*[:\-]\s*", "", text, flags=re.I).strip()
    #         return text.splitlines()[0].strip()

    #     finally:
    #         try:
    #             os.remove(tmp_path)
    #         except Exception:
    #             pass
    
    #falback code
    # async def ultrabox_process_audio(self, pcm_bytes: bytes, call_sid: str) -> str:
    #     """
    #     Memory-aware single-pass:
    #     - Uses system prompt + rolling text history in `sess.conversation`
    #     - Sends the current user audio and asks Ultravox to produce the *next assistant reply*
    #     - Appends the assistant reply to memory
    #     """
    #     if self.ultravox is None:
    #         logging.warning("[Ultravox] Model not ready yet")
    #         return ""

    #     sess = await self._get_session_by_call(call_sid)
    #     if not sess:
    #         return ""

    #     # 1) write wav temp
    #     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    #         tmp_path = tmp.name
    #     try:
    #         with wave.open(tmp_path, "wb") as wf:
    #             wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sample_rate)
    #             wf.writeframes(pcm_bytes)

    #         import librosa, re, numpy as np
    #         loop = asyncio.get_running_loop()
    #         audio, _ = await loop.run_in_executor(None, lambda: librosa.load(tmp_path, sr=self.sample_rate))
    #         audio = audio.astype(np.float32)

    #         # 2) build conversational context
    #         system_prompt = await self._build_ultravox_system_prompt(call_sid)
    #         turns = self._build_ultravox_turns(sess, system_prompt)

    #         # 3) call Ultravox with history + current user audio
    #         payload = {
    #             "audio": audio,               # current user audio
    #             "turns": turns,               # system + prior text turns
    #             "sampling_rate": self.sample_rate,
    #         }
    #         resp = self.ultravox(payload, max_new_tokens=128, do_sample=False, temperature=0.0)

    #         # 4) robust extraction
    #         if isinstance(resp, str):
    #             reply = resp
    #         elif isinstance(resp, list) and resp and isinstance(resp[0], dict) and "generated_text" in resp[0]:
    #             reply = resp[0]["generated_text"]
    #         else:
    #             reply = ""

    #         # 5) cleanup & trim
    #         reply = re.sub(r"^(assistant|bot)\s*[:\-]\s*", "", reply, flags=re.I).strip()
    #         if "\n" in reply:
    #             reply = reply.splitlines()[0].strip()

    #         # 6) push the assistant reply into rolling memory
    #         self._mem_add(sess, "assistant", reply)

    #         # 7) optional: also log transcript trail if enabled
    #         if sess.transcript_enabled and reply:
    #             sess.transcript_log.append({
    #                 "who": "agent",
    #                 "text": reply,
    #                 "ts": datetime.utcnow().isoformat()
    #             })

    #         return reply

    #     finally:
    #         try:
    #             os.remove(tmp_path)
    #         except Exception:
    #             pass
    async def reply_from_user_text(self, user_text: str, call_sid: str) -> str:
        if self.ultravox is None:
            return ""
        sess = await self._get_session_by_call(call_sid)
        if not sess:
            return ""

        user_text = (user_text or "").strip()
        if not user_text:
            return ""

        # If questioner mode, just return the text (handle next HR question upstream)
        if sess.takker == "questioner":
            return user_text

        # Build sanitized context (no <audio> anywhere)
        system_prompt = await self._build_ultravox_system_prompt(call_sid)
        turns = [{"role":"system", "content": _strip_audio_placeholders(system_prompt)}]

        for t in (sess.conversation or []):
            role = t.get("role", "user")
            content = _strip_audio_placeholders(t.get("content", ""))
            if content:
                turns.append({"role": role, "content": content})

        # Append THIS user turn exactly once
        turns.append({"role": "user", "content": user_text})

        # IMPORTANT: text-only reply → do NOT include "audio" in payload
        payload = {"turns": turns}

        resp = self.ultravox(payload, max_new_tokens=128, do_sample=False, temperature=0.0)

        # Robust extract
        if isinstance(resp, str):
            reply = resp
        elif isinstance(resp, list) and resp and isinstance(resp[0], dict):
            reply = resp[0].get("generated_text", "")
        else:
            reply = ""

        # Tidy
        import re
        reply = re.sub(r"^(assistant|bot)\s*[:\-]\s*", "", reply, flags=re.I).strip()
        if "\n" in reply:
            reply = reply.splitlines()[0].strip()

        # Memory + transcript
        self._mem_add(sess, "user", user_text)
        if reply:
            self._mem_add(sess, "assistant", reply)
        if sess.transcript_enabled:
            sess.transcript_log.append({"who":"user","text":user_text,"ts":datetime.utcnow().isoformat()})
            if reply:
                sess.transcript_log.append({"who":"agent","text":reply,"ts":datetime.utcnow().isoformat()})

        return reply

    
    async def transcribe_audio_turn(self, pcm_bytes: bytes , cid) -> str:
        if self.ultravox is None:
            return ""

        # write wav temp
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sample_rate)
                wf.writeframes(pcm_bytes)

            import librosa, numpy as np
            loop = asyncio.get_running_loop()
            audio, _ = await loop.run_in_executor(None, lambda: librosa.load(tmp_path, sr=self.sample_rate))
            audio = audio.astype(np.float32)

            stt_prompt = (
                """You are a careful ASR post-processor.
            Input is the caller’s raw transcript between <raw> tags.
            Output ONLY the corrected caller text, nothing else.

            Rules (very important):

            1. Make the FEWEST possible edits—fix only obvious mishears or missing first letters (e.g., “hat all about” → “what all about”, “teh” → “the”).
            2. Do NOT add or remove words. Do NOT paraphrase, reorder, or summarize.
            3. Preserve the original meaning and style.
            4. If any word is unclear, write [inaudible] in its place.
            5. Keep punctuation minimal and natural; don’t invent new sentences.
            6. Do not change names, numbers, or entities unless the error is obvious.
            7. Do NOT assume missing words or complete fragments by guessing the speaker's intent.
            8. Do NOT drop short utterances or fillers (e.g., "uh", "mm", "yeah") — preserve them exactly unless they are clearly unintelligible; if you cannot hear them, use [inaudible].
            9. If the transcript appears to be truncated or incomplete, do NOT invent the remainder—mark missing / unclear parts with [inaudible].

            Return plain text only (no quotes, no labels).

            <raw>{RAW_TRANSCRIPT_HERE}</raw>"""
            )
            payload = {"audio": audio, "turns": [{"role":"system","content": stt_prompt}],
                    "sampling_rate": self.sample_rate}
            resp = self.ultravox(payload, max_new_tokens=96, do_sample=True,
                             temperature=0.25,   # was 0.0
                             top_p=0.9)
            if isinstance(resp, str): txt = resp
            elif isinstance(resp, list) and resp and isinstance(resp[0], dict): txt = resp[0].get("generated_text","")
            else: txt = ""
            return (txt or "").strip()
        finally:
            try: os.remove(tmp_path)
            except Exception: pass



        
    
    # async def ultrabox_process_audio(self, pcm_bytes: bytes, call_sid: str) -> str:
    #     if self.ultravox is None:
    #         logging.warning("[Ultravox] Model not ready yet")
    #         return ""

    #     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    #         tmp_path = tmp.name
    #     try:
    #         with wave.open(tmp_path, "wb") as wf:
    #             wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sample_rate)
    #             wf.writeframes(pcm_bytes)

    #         import librosa, re, numpy as np
    #         # audio, _ = librosa.load(tmp_path, sr=self.sample_rate)
    #         loop = asyncio.get_running_loop()
    #         # audio, _ = librosa.load(tmp_path, sr=self.sample_rate)
    #         audio, _ = await loop.run_in_executor(None, lambda: librosa.load(tmp_path, sr=self.sample_rate))
    #         audio = audio.astype(np.float32)  # legacy path can be picky

    #         system_prompt = await self._build_ultravox_system_prompt(call_sid)

    #         # EXACT working shape from your earlier code:
    #         payload = {
    #             "audio": audio,  # singular field
    #             "turns": [{"role": "system", "content": system_prompt}],
    #             "sampling_rate": self.sample_rate,
    #         }

    #         resp = self.ultravox(payload, max_new_tokens=96, do_sample=False, temperature=0.0)

    #         if isinstance(resp, str):
    #             text = resp
    #         elif isinstance(resp, list) and resp and isinstance(resp[0], dict) and "generated_text" in resp[0]:
    #             text = resp[0]["generated_text"]
    #         else:
    #             text = ""

    #         # strip any labels / keep first line
    #         text = re.sub(r"^(assistant|bot)\s*[:\-]\s*", "", text, flags=re.I).strip()
    #         return text.splitlines()[0].strip()

    #     finally:
    #         try: os.remove(tmp_path)
    #         except Exception: pass
    # put this near your other constants

    
    def _mem_add(self, sess: CallSession, role: str, content: str):
        if not content:
            return
        sess.conversation.append({"role": role, "content": _strip_audio_placeholders(content)})
        max_turns = int(os.getenv("ULTRA_MAX_TURNS", "8"))
        if len(sess.conversation) > max_turns:
            sess.conversation = sess.conversation[-max_turns:]

    
    def _build_ultravox_turns(self, sess: CallSession, system_prompt: str) -> list[dict]:
        turns = [{"role": "system", "content": _strip_audio_placeholders(system_prompt)}]
        for t in (sess.conversation or []):
            turns.append(_sanitize_turn(t))
        return turns

    
    def _normalize_custom_params(self, raw):
        """Return a clean dict {name: value} from Twilio's start.customParameters in all shapes."""
        out = {}
        if not raw:
            return out

        # Case A: already a plain dict {name: value}
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(k, str) and ("<Parameter" in k or k.strip().startswith("<?xml")):
                    # Extract name="..." and value="..." from the XML-ish key
                    import re
                    name = None
                    value = ""
                    m_name = re.search(r'name="([^"]+)"', k)
                    m_val  = re.search(r'value="([^"]*)"', k)
                    if m_name:
                        name = m_name.group(1)
                    if m_val:
                        value = m_val.group(1)
                    if name:
                        out[name] = value
                else:
                    out[str(k)] = v if v is not None else ""
            return out

        # Case B: list of {"name": "...", "value": "..."} or list of strings
        if isinstance(raw, list):
            import re
            for item in raw:
                if isinstance(item, dict) and "name" in item and "value" in item:
                    out[str(item["name"])] = "" if item["value"] is None else str(item["value"])
                elif isinstance(item, str) and ("<Parameter" in item or item.strip().startswith("<?xml")):
                    m_name = re.search(r'name="([^"]+)"', item)
                    m_val  = re.search(r'value="([^"]*)"', item)
                    if m_name:
                        out[m_name.group(1)] = m_val.group(1) if m_val else ""
            return out

        # Fallback: stringify
        out["raw"] = str(raw)
        return out
    async def _stream_tts(
        self, text: str, websocket: WebSocket, stream_sid: str, voice_id: str, sess: CallSession
    ):
        try:
            # ssl_context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
            # ssl_context.load_cert_chain(
            #     certfile="/certs/tls.crt", keyfile="/certs/tls.key"
            # )

            # ssl_context = ssl._create_unverified_context()
            # , ssl_context=ssl_context
            predictore = bool(sess.is_predefined_speaker)
            
            logger.info(f"Streaming TTS with voice_id={voice_id}, is_predefined_speaker={predictore}")
                
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    self.TTS_WS_URL
                ) as tts_ws:
                    await tts_ws.send_json(
                        {
                            "text": text,
                            "voiceId": voice_id,
                            "language": TTS_LANGUAGE,
                            "isPredefinedSpeaker": predictore,    
                        }
                    )

                    async for msg in tts_ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = msg.json()

                            if data.get("event") == "media":
                                payload = data["media"]["payload"]
                                await websocket.send_json(
                                    {
                                        "event": "media",
                                        "streamSid": stream_sid,
                                        "media": {"payload": payload},
                                    }
                                )

                            elif data.get("event") == "done":
                                # ✅ Server indicated streaming is complete
                                logger.info("TTS stream complete.")
                                break

                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            logger.error(f"TTS WS error: {msg}")
                            break
        except Exception as e:
            logger.error(f"Failed to stream TTS: {e}", exc_info=True)
    
    def _safe_object_id(self,s: str) -> ObjectId | None:
        try:
            return ObjectId(s)
        except Exception:
            return None

    def fetch_agent_by_systemprompt_id(self,sp_id: str) -> dict | None:
        oid = self._safe_object_id(sp_id)
        if not oid:
            return None
        # body you showed lives in MONGO_AGENT_COLLECTION
        return _agents.find_one({"systemPrompt": sp_id}) or _agents.find_one({"_id": oid})

    def fetch_system_prompt_text(self,sp_id: str) -> str | None:
        # Some setups store the prompt right in the same doc (your screenshot’s systemPrompt looks like an embedded object).
        # Try both patterns: embedded or separate “prompts” collection.
        doc = self.fetch_agent_by_systemprompt_id(sp_id)
        if doc and isinstance(doc.get("systemPrompt"), dict):
            # screenshot-like: {"promptName":"...", "promptDescription":"..."}
            return doc["systemPrompt"].get("promptDescription") or doc["systemPrompt"].get("promptName")
        # If it's just an ID string to another collection:
        prompts = _db.get_collection("prompts")
        if prompts:
            p = prompts.find_one({"_id": self._safe_object_id(sp_id)}) or prompts.find_one({"id": sp_id})
            if p:
                return p.get("promptDescription") or p.get("text") or p.get("content")
        return None
    def end_twilio_call(self, call_sid: str):
        account_sid = os.environ.get("TWILIO_ACCOUNT_SID")
        auth_token = os.environ.get("TWILIO_AUTH_TOKEN")
        if call_sid and account_sid and auth_token:
            try:
                client = Client(account_sid, auth_token)
                client.calls(call_sid).update(status="completed")
                logger.info(f"Twilio call {call_sid} marked as completed.")
            except Exception as e:
                logger.error(f"Failed to end Twilio call {call_sid}: {e}")
        else:
            logger.warning("Missing Twilio credentials or call SID.")
    
    
    async def speak(self, call_sid: str, text: str, websocket: WebSocket, stream_sid: str):
        if not text:
            return

        sess = await self._get_or_create_session(call_sid, stream_sid)
        async with sess.tts_lock:  

            if self.PRE_TTS_DELAY_S > 0:
                await asyncio.sleep(self.PRE_TTS_DELAY_S)

            if sess.is_speaking:
                return
            sess.is_speaking = True
            try:
                voice_id = sess.voice_id 
                chunks = self._chunk_text(text)
                for i, chunk in enumerate(chunks):
                    if i == 0 and self.FIRST_CHUNK_PREROLL_S > 0:
                        await asyncio.sleep(self.FIRST_CHUNK_PREROLL_S)

                    await self._stream_tts(chunk, websocket, stream_sid, voice_id,sess)

                    if "goodbye" in chunk.lower():
                        await asyncio.sleep(0.3)
                        self.end_twilio_call(call_sid)  # pass call_sid
                        return
            except Exception:
                logger.error("TTS Error", exc_info=True)
            finally:
                sess.is_speaking = False
                sess.last_tts_done_mono = time.monotonic()
        
    # def _chunk_text(self, text: str):
    #     if len(text) > self.MAX_TTS_CHARS:
    #         text = text[: self.MAX_TTS_CHARS].rsplit(".", 1)[0] + "..."
    #     logger.info(f"TTS Speak: {text}")
    #     # self.save_transcript("Agent", text)

    #     sentences = [
    #         s.strip()
    #         for s in text.replace("!", ".").replace("?", ".").split(".")
    #         if s.strip()
    #     ]
    #     chunks, current = [], ""
    #     for s in sentences:
    #         if len(current + s) < 130:
    #             current += (". " + s) if current else s
    #         else:
    #             if current:
    #                 chunks.append(current.strip())
    #             current = s
    #     if current:
    #         chunks.append(current.strip())
    #     return chunks
    
    def _chunk_text(self, text: str) -> list[str]:
        """
        Split text into TTS-friendly chunks.
        - Prefers sentence boundaries.
        - Falls back to word splits when a sentence is too long.
        - Limits overall text length and per-chunk length via env or defaults.
        """
        import os
        import re
        logger = logging.getLogger(__name__)

        # Tunables (raise these as your XTTS can handle it)
        max_total = int(os.getenv("TTS_MAX_CHARS", "2000"))      # overall cap for one speak() call
        chunk_max = int(os.getenv("TTS_CHUNK_CHARS", "480"))     # target per chunk (~2–4s at normal rate)

        text = (text or "").strip()
        if not text:
            return []

        # 1) Hard overall cap to protect latency/memory
        if len(text) > max_total:
            # Try to cut at a sentence boundary before max_total
            cut = text.rfind(".", 0, max_total)
            if cut < 0:
                cut = text.rfind(" ", 0, max_total)  # fall back to last space
            if cut < 0:
                cut = max_total
            text = text[:cut].rstrip() + "..."

        logger.info(f"TTS Speak (len={len(text)}): {text}")

        # 2) Split by sentence boundaries (., !, ?), preserving punctuation
        #    This split yields a list like ["Sentence one.", "Sentence two!", ...]
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s and s.strip()]

        chunks = []
        current = ""

        def _flush():
            nonlocal current
            if current.strip():
                chunks.append(current.strip())
            current = ""

        for s in sentences:
            # If adding this sentence keeps us under chunk_max, append
            if not current:
                if len(s) <= chunk_max:
                    current = s
                else:
                    # Sentence itself is larger than chunk_max → split by words
                    words = s.split()
                    line = ""
                    for w in words:
                        candidate = f"{line} {w}".strip()
                        if len(candidate) <= chunk_max:
                            line = candidate
                        else:
                            if line:
                                chunks.append(line)
                            line = w
                    if line:
                        chunks.append(line)
            else:
                candidate = f"{current} {s}".strip()
                if len(candidate) <= chunk_max:
                    current = candidate
                else:
                    _flush()
                    # start new chunk with this sentence
                    if len(s) <= chunk_max:
                        current = s
                    else:
                        # Again split oversized sentence by words
                        words = s.split()
                        line = ""
                        for w in words:
                            cand = f"{line} {w}".strip()
                            if len(cand) <= chunk_max:
                                line = cand
                            else:
                                if line:
                                    chunks.append(line)
                                line = w
                        if line:
                            current = line

        _flush()

        # 3) Merge tiny trailing chunks if possible (reduce choppy playback)
        merged = []
        for c in chunks:
            if merged and len(merged[-1]) + 1 + len(c) <= chunk_max:
                merged[-1] = f"{merged[-1]} {c}"
            else:
                merged.append(c)

        return merged
    
    # async def _build_ultravox_system_prompt(self, call_sid: str) -> str:
    #     sess = await self._get_session_by_call(call_sid)
    #     if not sess:
    #         return ("You are a helpful call assistant. Listen and reply with a short, direct answer in natural English "
    #                 "(1 short sentence). Avoid fillers. OUTPUT ONLY your answer.")

    #     # If a custom system prompt text exists, use it verbatim
    #     if sess.system_prompt_text:
    #         return sess.system_prompt_text

    #     # Fallbacks (keeps your legacy modes intact)
    #     if sess.takker == "questioner" and sess.hr_active and sess.hr_q_index < len(self.HR_QUESTIONS):
    #         current_q = self.HR_QUESTIONS[sess.hr_q_index]
    #         return (
    #             "You are a speech transcriber. "
    #             "Listen to the caller and produce ONLY a concise English answer. "
    #             f"Current question: {current_q}. No prefaces or extra sentences."
    #         )

    #     return ("You are a helpful call assistant. Listen and reply with a short, direct answer in natural English "
    #             "(1 short sentence). Avoid fillers. OUTPUT ONLY your answer.")
    
    async def _build_ultravox_system_prompt(self, call_sid: str) -> str:
        sess = await self._get_session_by_call(call_sid)
        if not sess:
            return _strip_audio_placeholders(
                "You are a helpful call assistant. Listen and reply with a short, direct answer in natural English (1 short sentence). Avoid fillers. OUTPUT ONLY your answer."
            )

        if sess.system_prompt_text:
            return _strip_audio_placeholders(sess.system_prompt_text)

        if sess.takker == "questioner" and sess.hr_active and sess.hr_q_index < len(self.HR_QUESTIONS):
            current_q = self.HR_QUESTIONS[sess.hr_q_index]
            return _strip_audio_placeholders(
                f"You are a speech transcriber. Listen to the caller and produce ONLY a concise English answer. Current question: {current_q}. No prefaces or extra sentences."
            )

        return _strip_audio_placeholders(
            "You are a helpful call assistant. Listen and reply with a short, direct answer in natural English (1 short sentence). Avoid fillers. OUTPUT ONLY your answer."
        )
        
    async def handle_websocket(self, websocket: WebSocket):
        try:
            await websocket.accept()
            logging.info("[Twilio] WebSocket accepted.")
        except Exception as e:
            logging.error(f"[Twilio] accept failed: {e}")
            return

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
                    stream_sid = start.get("streamSid"); call_sid = start.get("callSid")

                    custom_params = self._normalize_custom_params(start.get("customParameters") or {})
                    takker = (custom_params.get("takker") or "general").lower()
                    voice_id = custom_params.get("voice_id", "default")
                    is_predefined = custom_params.get("is_predefined_speaker", "true").lower() in ("1","true","yes","y")

                    # NEW: agent + duration fields coming from inbound-call stream parameters
                    agent_id = custom_params.get("agent_id") or custom_params.get("agentId")
                    max_duration_param = int(custom_params.get("max_duration", "0") or "0")
                    time_exceed_msg = custom_params.get("time_exceed_message") or ""

                    # existing
                    system_prompt_id = custom_params.get("system_prompt_id")
                    first_speaking = custom_params.get("first_speaking", "false").lower() in ("1","true","yes","y")
                    first_text = custom_params.get("first_text") or "Hello. How can I help you?"
                    transcript_enabled = custom_params.get("transcript", "false").lower() in ("1","true","yes","y")
                    recording_enabled = custom_params.get("call_recording", "false").lower() in ("1","true","yes","y")

                    logger.debug(
                        f"[{call_sid}] start params: takker={takker}, voice_id={voice_id}, is_predefined={is_predefined}, "
                        f"system_prompt_id={system_prompt_id}, first_speaking={first_speaking}, transcript_enabled={transcript_enabled}, "
                        f"recording_enabled={recording_enabled}, agent_id={agent_id}, max_duration={max_duration_param}"
                    )

                    sess = await self._get_or_create_session(call_sid, stream_sid)
                    sess.conversation.clear()
                    sess.takker = takker
                    sess.voice_id = voice_id
                    sess.is_predefined_speaker = is_predefined
                    sess.system_prompt_id = system_prompt_id
                    sess.transcript_enabled = transcript_enabled
                    sess.recording_enabled = recording_enabled

                    # NEW: load & apply DB config if agent_id is present
                    try:
                        cfg = load_agent_config(agent_id) if agent_id else None
                    except Exception:
                        cfg = None
                        logger.exception(f"[{call_sid}] load_agent_config failed")

                    if cfg:
                        if cfg.get("system_prompt_text"):
                            sess.system_prompt_text = cfg["system_prompt_text"]
                        # if cfg.get("voice_id"):
                            # sess.voice_id = cfg["voice_id"]
                        sess.transcript_enabled = bool(cfg.get("transcript", sess.transcript_enabled))
                        sess.recording_enabled = bool(cfg.get("call_recording", sess.recording_enabled))
                        # store max duration & message
                        setattr(sess, "max_duration_s", int(cfg.get("max_duration_sec") or 0))
                        setattr(sess, "time_exceed_message", cfg.get("time_exceed_message") or None)
                    else:
                        # fallback to values delivered via stream params
                        setattr(sess, "max_duration_s", int(max_duration_param or 0))
                        setattr(sess, "time_exceed_message", time_exceed_msg or None)

                    # Pull the actual system prompt text (only once) if not set by cfg
                    if system_prompt_id and not getattr(sess, "system_prompt_text", None):
                        try:
                            sess.system_prompt_text = self.fetch_system_prompt_text(system_prompt_id)
                            logger.info(f"[{call_sid}] Loaded system prompt ({len(sess.system_prompt_text or '')} chars)")
                        except Exception:
                            logger.exception(f"[{call_sid}] Failed loading system prompt")

                    # mark call start for duration cutoff
                    setattr(sess, "call_started_mono", time.monotonic())

                    logging.info("[Twilio] Stream started  streamSid=%s  callSid=%s  takker=%s", stream_sid, call_sid, takker)

                    # First-speaker behavior (unchanged)
                    if first_speaking:
                        asyncio.create_task(self.speak(call_sid, first_text, websocket, stream_sid))
                        self._mem_add(sess, "assistant", first_text)
                    else:
                        asyncio.create_task(self.speak(call_sid, "Hello. How can I help you?", websocket, stream_sid))
                        self._mem_add(sess, "assistant", "Hello. How can I help you?")
                    continue

                if event == "stop":
                    logging.info("[Twilio] Stop received  streamSid=%s  callSid=%s", stream_sid, call_sid)
                    # --- persist transcript (unchanged) ---
                    try:
                        sess = await self._get_session_by_call(call_sid)
                        if sess and sess.transcript_enabled:
                            _calls.update_one(
                                {"callSid": call_sid},
                                {"$set": {
                                    "callSid": call_sid,
                                    "createdAt": datetime.utcnow(),
                                    "transcript": sess.transcript_log,
                                    "systemPromptId": sess.system_prompt_id,
                                    "recordingSid": sess.recording_sid,
                                    "recordingUrl": sess.recording_url,
                                }},
                                upsert=True,
                            )
                    except Exception:
                        logger.exception(f"[{call_sid}] failed saving transcript")
                    await self._end_session(call_sid)
                    break

                if event != "media":
                    continue

                pcm16 = self._decode_twilio_media(msg)
                if not pcm16:
                    continue

                sess = await self._get_session_by_call(call_sid)
                if not sess:
                    continue

                # NEW: hard cutoff by wall-clock duration
                try:
                    max_dur = int(getattr(sess, "max_duration_s", 0) or 0)
                except Exception:
                    max_dur = 0

                if max_dur > 0:
                    start_mono = float(getattr(sess, "call_started_mono", time.monotonic()))
                    elapsed = time.monotonic() - start_mono
                    if elapsed >= max_dur:
                        msg_text = (getattr(sess, "time_exceed_message", None) or "Thanks for your time. Ending the call now.").strip()
                        try:
                            asyncio.create_task(self.speak(call_sid, msg_text, websocket, stream_sid))
                            await asyncio.sleep(0.3)
                        finally:
                            self.end_twilio_call(call_sid)
                        break

                # existing grace check
                if sess.is_speaking or (time.monotonic() - sess.last_tts_done_mono) < self.POST_TTS_GRACE_S:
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
                            logging.info("[VAD] Utterance captured (%0.2f s, %d frames)  streamSid=%s  callSid=%s",
                                        dur_sec, speech_frames, stream_sid, call_sid)

                            if speech_frames >= self.min_speech_frames:
                                try:
                                    async with sess.stt_lock:
                                        # transcript = await self.ultrabox_process_audio(bytes(speech_buffer), call_sid)
                                        text_only = await self.transcribe_audio_turn(bytes(speech_buffer), call_sid)
                                except Exception:
                                    logging.exception("Ultravox processing failed")
                                    text_only = ""
                                sess = await self._get_session_by_call(call_sid)
                                if not sess:
                                    pass
                                elif sess.takker == "questioner":
                                    # log user's utterance
                                    if sess.transcript_enabled and text_only:
                                        sess.transcript_log.append({
                                            "who": "user",
                                            "text": text_only,
                                            "ts": datetime.utcnow().isoformat()
                                        })

                                    if not text_only:
                                        reply = "Sorry, I didn't catch that. Please repeat."
                                    else:
                                        if sess.hr_active and sess.hr_q_index < len(self.HR_QUESTIONS):
                                            sess.hr_answers.append(text_only.strip())
                                            sess.hr_q_index += 1
                                        reply = await self._hr_next_prompt(call_sid)  # next question or FINAL_MESSAGE

                                    # log agent's reply
                                    if sess.transcript_enabled and reply:
                                        sess.transcript_log.append({
                                            "who": "agent",
                                            "text": reply,
                                            "ts": datetime.utcnow().isoformat()
                                        })

                                    asyncio.create_task(self.speak(call_sid, reply, websocket, stream_sid))

                                else:
                                    # GENERAL mode: Ultravox already produced the short answer
                                    logger.info("[Ultravox] User said: %s", text_only)
                                    reply = await self.reply_from_user_text(text_only,call_sid)

                                    # if sess.transcript_enabled and transcript:
                                    #     sess.transcript_log.append({
                                    #         "who": "user",
                                    #         "text": transcript,
                                    #         "ts": datetime.utcnow().isoformat()
                                    #     })
                                    # if sess.transcript_enabled and reply:
                                    #     sess.transcript_log.append({
                                    #         "who": "agent",
                                    #         "text": reply,
                                    #         "ts": datetime.utcnow().isoformat()
                                    #     })

                                    asyncio.create_task(self.speak(call_sid, reply, websocket, stream_sid))
                                    logging.info("[Assistant Reply] %s", reply)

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

    
    # async def handle_websocket(self, websocket: WebSocket):
    #     try:
    #         await websocket.accept()
    #         logging.info("[Twilio] WebSocket accepted.")
    #     except Exception as e:
    #         logging.error(f"[Twilio] accept failed: {e}")
    #         return

    #     call_sid = None
    #     stream_sid = None

    #     frame_buffer = bytearray()
    #     speech_buffer = bytearray()
    #     silence_count = 0
    #     reply_count = 0
    #     in_speech = False

    #     try:
    #         while True:
    #             msg = await websocket.receive_json()
    #             event = msg.get("event")

    #             if event == "start":
    #                 start = msg.get("start", {}) or {}
    #                 stream_sid = start.get("streamSid"); call_sid = start.get("callSid")

    #                 custom_params = self._normalize_custom_params(start.get("customParameters") or {})
    #                 takker = (custom_params.get("takker") or "general").lower()
    #                 voice_id = custom_params.get("voice_id", "default")
    #                 is_predefined = custom_params.get("is_predefined_speaker", "true").lower() in ("1","true","yes","y")

    #                 # NEW:
    #                 system_prompt_id = custom_params.get("system_prompt_id")
    #                 first_speaking = custom_params.get("first_speaking", "false").lower() in ("1","true","yes","y")
    #                 first_text = custom_params.get("first_text") or "Hello. How can I help you?"
    #                 transcript_enabled = custom_params.get("transcript", "false").lower() in ("1","true","yes","y")
    #                 recording_enabled = custom_params.get("call_recording", "false").lower() in ("1","true","yes","y")
    #                 logger.debug(f"[{call_sid}] start params: takker={takker}, voice_id={voice_id}, is_predefined={is_predefined}, "
    #                              f"system_prompt_id={system_prompt_id}, first_speaking={first_speaking}, transcript_enabled={transcript_enabled}, recording_enabled={recording_enabled}")
    #                 sess = await self._get_or_create_session(call_sid, stream_sid)
    #                 sess.takker = takker
    #                 sess.voice_id = voice_id
    #                 sess.is_predefined_speaker = is_predefined
    #                 sess.system_prompt_id = system_prompt_id
    #                 sess.transcript_enabled = transcript_enabled
    #                 sess.recording_enabled = recording_enabled

    #                 # Pull the actual system prompt text (only once)
    #                 if system_prompt_id and not sess.system_prompt_text:
    #                     try:
    #                         sess.system_prompt_text = self.fetch_system_prompt_text(system_prompt_id)
    #                         logger.info(f"[{call_sid}] Loaded system prompt ({len(sess.system_prompt_text or '')} chars)")
    #                     except Exception:
    #                         logger.exception(f"[{call_sid}] Failed loading system prompt")

    #                 logging.info("[Twilio] Stream started  streamSid=%s  callSid=%s  takker=%s", stream_sid, call_sid, takker)

    #                 # First-speaker behavior
    #                 if first_speaking:
    #                     asyncio.create_task(self.speak(call_sid, first_text, websocket, stream_sid))
    #                 else:
    #                     # keep your previous hello (no functional change for default)
    #                     asyncio.create_task(self.speak(call_sid, "Hello. How can I help you?", websocket, stream_sid))
    #                 continue
                
    #             if event == "stop":
    #                 logging.info("[Twilio] Stop received  streamSid=%s  callSid=%s", stream_sid, call_sid)
    #                 # --- NEW: persist transcript ---
    #                 try:
    #                     sess = await self._get_session_by_call(call_sid)
    #                     if sess and sess.transcript_enabled:
    #                         _calls.update_one(
    #                             {"callSid": call_sid},
    #                             {"$set": {
    #                                 "callSid": call_sid,
    #                                 "createdAt": datetime.utcnow(),
    #                                 "transcript": sess.transcript_log,
    #                                 "systemPromptId": sess.system_prompt_id,
    #                                 "recordingSid": sess.recording_sid,
    #                                 "recordingUrl": sess.recording_url,
    #                             }},
    #                             upsert=True,
    #                         )
    #                 except Exception:
    #                     logger.exception(f"[{call_sid}] failed saving transcript")
    #                 await self._end_session(call_sid)
    #                 break

    #             if event != "media":
    #                 continue

    #             pcm16 = self._decode_twilio_media(msg)
    #             if not pcm16:
    #                 continue

    #             sess = await self._get_session_by_call(call_sid)
    #             if not sess:
    #                 continue
    #             if sess.is_speaking or (time.monotonic() - sess.last_tts_done_mono) < self.POST_TTS_GRACE_S:
    #                 continue

    #             frame_buffer.extend(pcm16)
    #             while len(frame_buffer) >= self.frame_bytes:
    #                 frame = bytes(frame_buffer[:self.frame_bytes])
    #                 del frame_buffer[:self.frame_bytes]

    #                 try:
    #                     is_speech = self.vad.is_speech(frame, self.sample_rate)
    #                 except Exception:
    #                     is_speech = False

    #                 if not in_speech:
    #                     if is_speech:
    #                         in_speech = True
    #                         speech_buffer.extend(frame)
    #                         silence_count = 0
    #                         logging.info("[VAD] Voice detected — recording...  callSid=%s", call_sid)
    #                 else:
    #                     if is_speech:
    #                         speech_buffer.extend(frame)
    #                         silence_count = 0
    #                     else:
    #                         silence_count += 1

    #                     if silence_count >= self.silence_frames:
    #                         speech_frames = max(0, len(speech_buffer) // self.frame_bytes)
    #                         dur_sec = speech_frames * (self.frame_ms / 1000.0)
    #                         logging.info("[VAD] Utterance captured (%0.2f s, %d frames)  streamSid=%s  callSid=%s",
    #                                      dur_sec, speech_frames, stream_sid, call_sid)

    #                         if speech_frames >= self.min_speech_frames:
    #                             try:
    #                                 async with sess.stt_lock: 
    #                                     transcript = await self.ultrabox_process_audio(bytes(speech_buffer), call_sid)
    #                             except Exception:
    #                                 logging.exception("Ultravox processing failed")
    #                                 transcript = ""
    #                             sess =await  self._get_session_by_call(call_sid)
    #                             if not sess:
    #                                 # session gone; ignore
    #                                 pass
    #                             elif sess.takker == "questioner":
    #         # ----------------- ADD: log the user's utterance -----------------
    #                                 if sess.transcript_enabled and transcript:
    #                                     sess.transcript_log.append({
    #                                         "who": "user",
    #                                         "text": transcript,
    #                                         "ts": datetime.utcnow().isoformat()
    #                                     })
    #                                 # -----------------------------------------------------------------

    #                                 if not transcript:
    #                                     reply = "Sorry, I didn't catch that. Please repeat."
    #                                 else:
    #                                     if sess.hr_active and sess.hr_q_index < len(self.HR_QUESTIONS):
    #                                         sess.hr_answers.append(transcript.strip())
    #                                         sess.hr_q_index += 1
    #                                     reply = await self._hr_next_prompt(call_sid)  # next question or FINAL_MESSAGE

    #                                 # ----------------- ADD: log the agent's reply --------------------
    #                                 if sess.transcript_enabled and reply:
    #                                     sess.transcript_log.append({
    #                                         "who": "agent",
    #                                         "text": reply,
    #                                         "ts": datetime.utcnow().isoformat()
    #                                     })
    #                                 # -----------------------------------------------------------------

    #                                 asyncio.create_task(self.speak(call_sid, reply, websocket, stream_sid))

    #                             else:
    #                                 # GENERAL mode: Ultravox already produced the short answer
    #                                 reply = "Okay." if not transcript else transcript

    #                                 # ----------------- ADD: log both sides ---------------------------
    #                                 if sess.transcript_enabled and transcript:
    #                                     sess.transcript_log.append({
    #                                         "who": "user",
    #                                         "text": transcript,
    #                                         "ts": datetime.utcnow().isoformat()
    #                                     })
    #                                 if sess.transcript_enabled and reply:
    #                                     sess.transcript_log.append({
    #                                         "who": "agent",
    #                                         "text": reply,
    #                                         "ts": datetime.utcnow().isoformat()
    #                                     })
    #                                 # -----------------------------------------------------------------

    #                                 asyncio.create_task(self.speak(call_sid, reply, websocket, stream_sid))
    #                                 logging.info("[Assistant Reply] %s", reply)
                                
    #                         else:
    #                             logging.info("[VAD] Ignored short utterance  callSid=%s", call_sid)

    #                         speech_buffer.clear()
    #                         silence_count = 0
    #                         in_speech = False

    #     except WebSocketDisconnect:
    #         logging.info("[Twilio] WebSocket disconnected  streamSid=%s  callSid=%s", stream_sid, call_sid)
    #     except Exception as e:
    #         logging.error(f"[Twilio] WebSocket error: {e}", exc_info=True)
    #     finally:
    #         logging.info("[Twilio] WebSocket closed  streamSid=%s  callSid=%s", stream_sid, call_sid)



# ---------------- Routes ----------------
def ensure_sounds_dir():
    SOUND_DIR.mkdir(parents=True, exist_ok=True)
    if not os.access(SOUND_DIR, os.W_OK):
        raise HTTPException(status_code=500, detail=f"No write permission to {SOUND_DIR}")


@app.get("/healthz")
async def healthz():
    """
    Liveness: process up, event loop responsive.
    Avoids slow calls; suitable for container orchestrators.
    """
    return {"status": "ok"}

@app.get("/readyz")
async def readyz():
    """
    Readiness: verifies external deps quickly (Mongo + TTS WS).
    If anything critical fails, return 503 so load balancers can withhold traffic.
    """
    mongo = mongo_ping()
    tts_ws = await try_ws_connect(VoiceAssistant.TTS_WS_URL)

    # Optional: check model loaded
    assistant = get_assistant()
    ultravox_loaded = assistant.ultravox is not None

    overall_ok = mongo["ok"] and tts_ws["ok"] and ultravox_loaded

    status = {
        "mongo": mongo,
        "tts_websocket": {"url": VoiceAssistant.TTS_WS_URL, **tts_ws},
        "ultravox_loaded": ultravox_loaded,
        "public_domain": getattr(config, "PUBLIC_DOMAIN", None),
        "time": datetime.utcnow().isoformat() + "Z",
    }

    if overall_ok:
        return JSONResponse(status_code=200, content=status)
    else:
        return JSONResponse(status_code=503, content=status)

@app.post("/voices/{voice_id}")
async def upload_voice(
    voice_id: str,
    file: UploadFile = File(..., description="Audio file (wav/mp3/flac/m4a/ogg)"),
    overwrite: bool = Query(True, description="Overwrite if file already exists")
):
    ensure_sounds_dir()

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported extension {ext}. Allowed: {sorted(ALLOWED_EXTS)}")
    if not voice_id or any(c in voice_id for c in r"/\0 "):
        raise HTTPException(status_code=400, detail="Invalid voice_id")

    dest = SOUND_DIR / f"{voice_id}{ext}"
    if dest.exists() and not overwrite:
        raise HTTPException(status_code=409, detail=f"{dest.name} already exists (use ?overwrite=true to replace).")

    total = 0
    with tempfile.NamedTemporaryFile(dir=SOUND_DIR, delete=False) as tmp:
        try:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_BYTES:
                    tmp.close()
                    os.unlink(tmp.name)
                    raise HTTPException(status_code=413, detail="File too large (>50 MB)")
                tmp.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, dest)
        except Exception:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
            raise

    return JSONResponse({"message": "ok", "voice_id": voice_id, "filename": dest.name, "bytes": total})

@app.get("/voices")
def list_voices():
    ensure_sounds_dir()
    items = sorted(p.name for p in SOUND_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS)
    return {"count": len(items), "files": items}

@app.delete("/voices/{voice_id}")
def delete_voice(voice_id: str):
    ensure_sounds_dir()
    deleted = []
    for ext in ALLOWED_EXTS:
        p = SOUND_DIR / f"{voice_id}{ext}"
        if p.exists():
            p.unlink()
            deleted.append(p.name)
    if not deleted:
        raise HTTPException(status_code=404, detail="Voice not found")
    return {"deleted": deleted}



@app.post("/twilio/recording-status")
async def recording_status(request: Request):
    try:
        form = await request.form()
        call_sid = form.get("CallSid")
        recording_sid = form.get("RecordingSid")
        recording_url = form.get("RecordingUrl")  # Twilio will give a URL (needs auth)
        logger.info(f"[{call_sid}] Recording ready: {recording_sid} {recording_url}")

        # save on session for immediate availability
        assistant = get_assistant()
        sess = await assistant._get_session_by_call(call_sid)
        if sess:
            sess.recording_sid = recording_sid
            sess.recording_url = recording_url

        # upsert in Mongo (in case call ends before callback or vice versa)
        _calls.update_one(
            {"callSid": call_sid},
            {"$set": {
                "callSid": call_sid,
                "recordingSid": recording_sid,
                "recordingUrl": recording_url,
                "recordingUpdatedAt": datetime.utcnow(),
            }},
            upsert=True,
        )
        return {"status": "OK"}
    except Exception as e:
        logger.error(f"[recording-status] error: {e}")
        return {"status": "ERROR"}

@app.get("/calls/{call_sid}")
def get_call(call_sid: str):
    doc = _calls.find_one({"callSid": call_sid}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail="Call not found")
    return doc


@app.post("/twilio/call-status")
async def call_status(request: Request):
    try:
        form_data = await request.form()
        logger.info(f"Full incoming form data: {form_data}")
        call_sid = form_data.get("CallSid")
        status = form_data.get("CallStatus")
        duration = form_data.get("CallDuration")
        timestamp = form_data.get("Timestamp")
        Direction = form_data.get("Direction")
        logger.info(f"Call Status Callback Received. Call SID: {call_sid}, Status: {status}")
        return {"status": "OK"}
    except Exception as e:
        logger.error(f"Error handling call status: {str(e)}")
        return {"status": "ERROR"}


# @app.post("/twilio/inbound-call")
# async def inbound_call(request: Request):
#     try:
#         takker = request.query_params.get("takker", "general").lower()

#         response = VoiceResponse()
#         connect = Connect()

#         # Build a <Stream> with custom <Parameter name="takker" value="..."/>
#         stream = Stream(url=f"wss://{config.PUBLIC_DOMAIN}/Custom-Voice-Agent-websocket")
#         stream.parameter(Parameter(name="takker", value=takker))

#         connect.append(stream)
#         response.append(connect)

#         # optional: remove this immediate 'say' since you stream TTS yourself
#         # response.say("Goodbye.")

#         return Response(content=str(response), media_type="application/xml")
#     except Exception as e:
#         logger.error(f"[INBOUND ERROR] {e}")
#         raise HTTPException(status_code=500, detail="Failed to create Twilio stream")


@app.post("/twilio/inbound-call")
async def inbound_call(request: Request):
    try:
        qp = request.query_params
        takker = qp.get("takker", "general").lower()
        voice_id = qp.get("voice_id", "default")
        is_predefined = qp.get("is_predefined", "true").lower() == "true"
        # NEW: config lookup
        # agent_id = qp.get("agentId")            # optional
        # system_prompt_id = qp.get("systemPromptId") or qp.get("systemPrompt")  # optional

        # agent_cfg = None
        # if system_prompt_id:
        #     agent_cfg = fetch_agent_by_systemprompt_id(system_prompt_id)
        # elif agent_id:
        #     # if your schema uses agentId—not strictly required
        #     agent_cfg = _agents.find_one({"_id": _safe_object_id(agent_id)})
        #     logger.debug(f"Fetched agent config by agentId={agent_id}: {agent_cfg}")

        # # Defaults if nothing in DB:
        # first_speaking = False
        # first_text = "Hello. How can I help you?"
        # want_transcript = False
        # want_recording = False

        # if agent_cfg:
        #     # Map the fields exactly as in your reference body
        #     first_speaking = bool(agent_cfg.get("firstSpeaking", False))
        #     fs = agent_cfg.get("firstSpeakerSettings", {}) or {}
        #     first_text = (fs.get("agent", {}) or {}).get("text") or first_text
        #     want_transcript = bool(agent_cfg.get("transcript", False))
        #     want_recording = bool(agent_cfg.get("callRecording", False))
        #     # If the systemPrompt is a plain string id in your body:
        #     system_prompt_id = str(agent_cfg.get("systemPrompt") or system_prompt_id or "")
        agent_id = qp.get("agentId")
        agent_cfg = load_agent_config(agent_id) if agent_id else None

        first_speaking = False
        first_text = "Hello. How can I help you?"
        want_transcript = False
        want_recording = False
        # voice_id_param = voice_id
        max_duration = 0
        time_exceed_message = ""

        if agent_cfg:
            first_speaking = agent_cfg["first_speaking"]
            first_text = agent_cfg["first_text"] or first_text
            want_transcript = agent_cfg["transcript"]
            want_recording = agent_cfg["call_recording"]
            voice_id_param = voice_id
            max_duration = agent_cfg["max_duration_sec"]
            time_exceed_message = agent_cfg["time_exceed_message"]

        response = VoiceResponse()
        if want_recording:
            start = response.start()
            start.recording(
                track="both",
                trim="trim-silence",
                recording_status_callback=f"https://{config.PUBLIC_DOMAIN}/twilio/recording-status"
            )

        connect = Connect()
        stream = Stream(url=f"wss://{config.PUBLIC_DOMAIN}/Custom-Voice-Agent-websocket")

        # existing
        stream.parameter(Parameter(name="takker", value=takker))
        stream.parameter(Parameter(name="voice_id", value=voice_id_param))  # <= use resolved voice
        stream.parameter(Parameter(name="is_predefined_speaker", value=str(is_predefined).lower()))

        # NEW: pass agent_id (do NOT pass it as system_prompt_id)
        if agent_id:
            stream.parameter(Parameter(name="agent_id", value=agent_id))

        # pass other flags/values
        stream.parameter(Parameter(name="first_speaking", value=str(first_speaking).lower()))
        stream.parameter(Parameter(name="first_text", value=first_text))
        stream.parameter(Parameter(name="transcript", value=str(want_transcript).lower()))
        stream.parameter(Parameter(name="call_recording", value=str(want_recording).lower()))
        stream.parameter(Parameter(name="max_duration", value=str(max_duration)))
        stream.parameter(Parameter(name="time_exceed_message", value=time_exceed_message or ""))

        connect.append(stream)
        response.append(connect)
        return Response(content=str(response), media_type="application/xml")
    except Exception as e:
        logger.error(f"[INBOUND ERROR] {e}")
        raise HTTPException(status_code=500, detail="Failed to create Twilio stream")
# @app.post("/twilio/inbound-call")
# async def inbound_call(request: Request):
#     try:
#         takker = request.query_params.get("takker", "general").lower()
#         voice_id = request.query_params.get("voice_id", "default")
#         is_predefined = request.query_params.get("is_predefined", "true").lower() == "true"

#         response = VoiceResponse()
#         connect = Connect()

#         stream = Stream(url=f"wss://{config.PUBLIC_DOMAIN}/Custom-Voice-Agent-websocket")
#         stream.parameter(Parameter(name="takker", value=takker))
#         stream.parameter(Parameter(name="voice_id", value=voice_id))
#         stream.parameter(Parameter(name="is_predefined_speaker", value=str(is_predefined).lower()))
#         connect.append(stream)

#         response.append(connect)
#         return Response(content=str(response), media_type="application/xml")
#     except Exception as e:
#         logger.error(f"[INBOUND ERROR] {e}")
#         raise HTTPException(status_code=500, detail="Failed to create Twilio stream")


# ---------------- Assistant singleton + WS ----------------
_assistant = None
_assistant_lock = threading.Lock()

def get_assistant() -> VoiceAssistant:
    global _assistant
    if _assistant is None:
        with _assistant_lock:
            if _assistant is None:
                _assistant = VoiceAssistant()
    return _assistant

@app.websocket("/Custom-Voice-Agent-websocket")
async def agent_websocket(websocket: WebSocket):
    assistant = get_assistant()
    try:
        await assistant.handle_websocket(websocket)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected cleanly.")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)



from typing import Optional

from pydantic import BaseModel

class CallRequest(BaseModel):
    to_number: str
    takker: Optional[str] = "general"
    voice_id: Optional[str] = "default"
    is_predefined_speaker: Optional[bool] = True
    agentId: Optional[str] = None
    systemPromptId: Optional[str] = None   # prefer this
    systemPrompt: Optional[str] = None     # kept for backwards compatibility
    


# @app.post("/call/initiate")
# async def initiate_call_api(req: CallRequest):
#     try:
#         num = (req.to_number or "").strip()
#         if not num or not num.startswith("+") or not num[1:].isdigit():
#             raise HTTPException(status_code=400, detail="Provide a valid E.164 phone number, e.g. +15551234567")

#         # normalize modes
#         takker_mode = (req.takker or "general").strip().lower()
#         if takker_mode not in ("general", "questioner"):
#             takker_mode = "general"

#         voice_id = req.voice_id or "default"
#         is_predefined = req.is_predefined_speaker
#         logger.info(f"Initiating call to {num} with takker={takker_mode}, voice_id={voice_id}, is_predefined_speaker={is_predefined}")

#         sid = initiate_call_with_payload(
#             num,
#             takker=takker_mode,
#             voice_id=voice_id,
#             is_predefined_speaker=is_predefined,
#         )

#         return {
#             "status": "initiated",
#             "to": num,
#             "call_sid": sid,
#             "takker": takker_mode,
#             "voice_id": voice_id,
#             "is_predefined_speaker": is_predefined,
#             "public_domain": getattr(config, "PUBLIC_DOMAIN", None),
#         }

#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.exception("initiate_call_api failed")
#         raise HTTPException(status_code=500, detail=str(e))


@app.post("/call/initiate")
async def initiate_call_api(req: CallRequest):
    try:
        num = (req.to_number or "").strip()
        if not num or not num.startswith("+") or not num[1:].isdigit():
            raise HTTPException(status_code=400, detail="Provide a valid E.164 phone number, e.g. +15551234567")

        takker_mode = (req.takker or "general").strip().lower()
        if takker_mode not in ("general", "questioner"):
            takker_mode = "general"

        voice_id = req.voice_id or "default"
        is_predefined = bool(req.is_predefined_speaker)

        logger.info(
            "Initiating call to %s with takker=%s, voice_id=%s, is_predefined_speaker=%s, agentId=%s, systemPromptId=%s",
            num, takker_mode, voice_id, is_predefined, req.agentId, req.systemPromptId or req.systemPrompt
        )

        sid = initiate_call_with_payload(
            num,
            takker=takker_mode,
            voice_id=voice_id,
            is_predefined_speaker=is_predefined,
            agent_id=req.agentId,
            system_prompt_id=req.systemPromptId or req.systemPrompt,  # inbound reads either
        )

        return {
            "status": "initiated",
            "to": num,
            "call_sid": sid,
            "takker": takker_mode,
            "voice_id": voice_id,
            "is_predefined_speaker": is_predefined,
            "agentId": req.agentId,
            "systemPromptId": req.systemPromptId or req.systemPrompt,
            "public_domain": getattr(config, "PUBLIC_DOMAIN", None),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("initiate_call_api failed")
        raise HTTPException(status_code=500, detail=str(e))
        
# Optional: warm models on startup
@app.on_event("startup")
async def _warm_models():
    get_assistant()

# ---------------- Run ----------------
def main():
    import uvicorn
    # IMPORTANT: pass the in-memory app object to avoid re-importing this module
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)

if __name__ == "__main__":
    main()
