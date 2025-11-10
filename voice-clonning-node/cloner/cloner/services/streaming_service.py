import asyncio
import audioop
import base64
import subprocess
import numpy as np
from opuslib import Encoder

from cloner.config.settings import Settings
from cloner.views.logger import Logger



async def feed_pcm_to_ffmpeg(stdin, pcm: bytes):
    try:
        stdin.write(pcm)
        stdin.close()
    except Exception as e:
        Logger.log(f"[OGG/OPUS] Failed to write PCM to ffmpeg: {e}", level="error")

class StreamingService:
    @staticmethod
    async def stream_pcm(websocket, pcm: bytes, ulaw: bool):
        try:
            if ulaw:
                pcm = audioop.lin2ulaw(pcm, 2)
            for i in range(0, len(pcm), Settings.STREAM_CHUNK_SIZE):
                chunk = pcm[i : i + Settings.STREAM_CHUNK_SIZE]
                await websocket.send_json(
                    {
                        "event": "media",
                        "media": {"payload": base64.b64encode(chunk).decode()},
                    }
                )
                await asyncio.sleep(Settings.STREAM_SLEEP)

            await websocket.send_json({"event": "done"})
        except Exception as e:
            Logger.log(f"Stream error: {e}")

    # @staticmethod
    # async def stream_opus(websocket, pcm: bytes, sample_rate=16000):
    #     try:
    #         Logger.log(f"[OPUS] Starting OPUS streaming at {sample_rate} Hz")
    #         Logger.log(f"[OPUS] Total PCM size: {len(pcm)} bytes")

    #         # Initialize OPUS encoder
    #         encoder = Encoder(sample_rate, 1, "audio")  # mono channel, audio mode
    #         Logger.log("[OPUS] Encoder initialized")

    #         # Frame size in samples: 20ms at 16kHz = 320 samples
    #         frame_size = 320
    #         sample_width = 2  # int16 = 2 bytes
    #         chunk_size = frame_size * sample_width  # 320 samples * 2 bytes = 640 bytes
    #         Logger.log(f"[OPUS] Chunk size: {chunk_size} bytes ({frame_size} samples)")

    #         frame_count = 0

    #         for i in range(0, len(pcm), chunk_size):
    #             chunk = pcm[i: i + chunk_size]
    #             if len(chunk) < chunk_size:
    #                 Logger.log(f"[OPUS] Last frame is short: {len(chunk)} bytes, padding...")
    #                 chunk += b"\x00" * (chunk_size - len(chunk))

    #             samples = np.frombuffer(chunk, dtype=np.int16)
    #             encoded = encoder.encode(samples.tobytes(), frame_size)

    #             Logger.log(f"[OPUS] Sending frame {frame_count}, encoded size: {len(encoded)} bytes")
    #             frame_count += 1

    #             await websocket.send_json(
    #                 {
    #                     "event": "media",
    #                     "media": {"payload": base64.b64encode(encoded).decode()},
    #                 }
    #             )

    #             await asyncio.sleep(Settings.STREAM_SLEEP)

    #         Logger.log(f"[OPUS] Streaming complete. Total frames sent: {frame_count}")
    #         await websocket.send_json({"event": "done"})

    #     except Exception as e:
    #         Logger.log(f"[OPUS] Stream error: {e}", level="error")
    @staticmethod
    async def stream_opus(websocket, pcm: bytes, sample_rate=16000):
        try:
            Logger.log(f"[OGG/OPUS] Streaming at {sample_rate} Hz")
            process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-f", "s16le",
                    "-ar", str(sample_rate),
                    "-ac", "1",
                    "-i", "pipe:0",
                    "-c:a", "libopus",
                    "-f", "ogg",
                    "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0
            )

            Logger.log("[OGG/OPUS] FFmpeg subprocess started")

            writer = asyncio.create_task(feed_pcm_to_ffmpeg(process.stdin, pcm))

            while True:
                ogg_chunk = await asyncio.to_thread(process.stdout.read, 1024)
                if not ogg_chunk:
                    break

                await websocket.send_json({
                    "event": "media",
                    "media": {"payload": base64.b64encode(ogg_chunk).decode()},
                })
                await asyncio.sleep(Settings.STREAM_SLEEP)

            await writer
            process.wait()
            await websocket.send_json({"event": "done"})
            Logger.log("[OGG/OPUS] Streaming done")

        except Exception as e:
            Logger.error(f"WebSocket already closed, could not send error: {e}")

    