from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from cloner.controller.tts_controller import TTSController
from cloner.views.logger import Logger

class TTSRoutes:
    def __init__(self):
        self.router = APIRouter()
        self.controller = TTSController()
        self.setup_routes()

    def setup_routes(self):
        @self.router.websocket("/ws/tts_8khz")
        async def tts_8khz(websocket: WebSocket):
            await websocket.accept()
            try:
                while True:
                    data = await websocket.receive_json()
                    text = data.get("text")
                    voice_id = data.get("voiceId")
                    language = data.get("language")
                    is_predefined_speaker = data.get("isPredefinedSpeaker", False)
                    await self.controller.handle_tts_8khz(
                        websocket, text, voice_id, language, is_predefined_speaker
                    )
            except WebSocketDisconnect:
                Logger.log("WebSocket disconnected")

        @self.router.websocket("/ws/tts_16khz_opus")
        async def tts_16khz_opus(websocket: WebSocket):
            await websocket.accept()
            try:
                while True:
                    data = await websocket.receive_json()
                    text = data.get("text")
                    voice_id = data.get("voiceId")
                    language = data.get("language")
                    is_predefined_speaker = data.get("isPredefinedSpeaker", False)
                    await self.controller.handle_tts_16khz_opus(
                        websocket, text, voice_id, language, is_predefined_speaker
                    )
            except WebSocketDisconnect:
                Logger.log("WebSocket disconnected")