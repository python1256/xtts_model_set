import os

from fastapi import HTTPException
from twilio.rest import Client

from config.config import Config
from logger import log
from urllib.parse import urlencode
from typing import Optional
config = Config()


# def initiate_call_with_payload(to_number: str) -> str:
#     """
#     Initiates a voice call to the given phone number using Twilio.
#     The call will hit the /twilio/inbound-call endpoint, where the streaming is handled.
#     Returns the call SID if successful.
#     """
#     if not to_number:
#         raise HTTPException(status_code=400, detail="Missing destination number")

#     try:
#         client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))

#         # Construct the callback URLs that Twilio should request
#         twilio_inbound_url = f"https://{config.PUBLIC_DOMAIN}/twilio/inbound-call"
#         twilio_status_callback_url = (
#             f"https://{config.PUBLIC_DOMAIN}/twilio/call-status"
#         )

#         log(f"[CALL_SERVICE] Callback URL for Twilio: {twilio_inbound_url}")
#         log(
#             f"[CALL_SERVICE] Status Callback URL for Twilio: {twilio_status_callback_url}"
#         )

#         # Initiate the call via Twilio API
#         call = client.calls.create(
#             to=to_number,
#             from_=os.getenv("TWILIO_PHONE_NUMBER"),
#             url=twilio_inbound_url,  # URL for handling the inbound call
#             status_callback=twilio_status_callback_url,  # URL for handling call status updates
#             status_callback_event=[
#                 "completed",
#                 "busy",
#                 "failed",
#                 "no-answer",
#                 "in-progress",
#             ],  # Events to track
#         )

#         log(f"[CALL_SERVICE] Call initiated to {to_number} | SID: {call.sid}")
#         return call.sid

#     except Exception as e:
#         log(f"[CALL_SERVICE] Twilio call initiation failed: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

##############################################################################################3333

# def initiate_call_with_payload(
#     to_number: str,
#     takker: str = "general",
#     voice_id: str = "default",
#     is_predefined_speaker: bool = True,
# ) -> str:
#     """
#     Initiates a voice call to the given phone number using Twilio.
#     The call will hit /twilio/inbound-call, which embeds takker/voice params into <Stream><Parameter/>.
#     """
#     if not to_number:
#         raise HTTPException(status_code=400, detail="Missing destination number")

#     try:
#         client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))

#         base_inbound_url = f"https://{config.PUBLIC_DOMAIN}/twilio/inbound-call"
#         qs = urlencode({
#             "takker": takker,
#             "voice_id": voice_id,
#             "is_predefined": str(is_predefined_speaker).lower(),  # 'true' | 'false'
#         })
#         twilio_inbound_url = f"{base_inbound_url}?{qs}"

#         twilio_status_callback_url = f"https://{config.PUBLIC_DOMAIN}/twilio/call-status"

#         log(f"[CALL_SERVICE] Callback URL for Twilio: {twilio_inbound_url}")
#         log(f"[CALL_SERVICE] Status Callback URL for Twilio: {twilio_status_callback_url}")

#         call = client.calls.create(
#             to=to_number,
#             from_=os.getenv("TWILIO_PHONE_NUMBER"),
#             url=twilio_inbound_url,                 # carries takker/voice params
#             status_callback=twilio_status_callback_url,
#             status_callback_event=["completed", "busy", "failed", "no-answer", "in-progress"],
#         )

#         log(f"[CALL_SERVICE] Call initiated to {to_number} | SID: {call.sid}")
#         return call.sid

#     except Exception as e:
#         log(f"[CALL_SERVICE] Twilio call initiation failed: {e}")
#         raise HTTPException(status_code=500, detail=str(e))


def initiate_call_with_payload(
    to_number: str,
    takker: str = "general",
    voice_id: str = "default",
    is_predefined_speaker: bool = True,
    agent_id: Optional[str] = None,
    system_prompt_id: Optional[str] = None,
) -> str:
    if not to_number:
        raise HTTPException(status_code=400, detail="Missing destination number")

    try:
        client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))

        base_inbound_url = f"https://{config.PUBLIC_DOMAIN}/twilio/inbound-call"
        params = {
            "takker": takker,
            "voice_id": voice_id,
            "is_predefined": str(bool(is_predefined_speaker)).lower(),
        }
        # Only include these if caller supplied them
        if agent_id:
            params["agentId"] = agent_id
        if system_prompt_id:
            # inbound also checks systemPrompt, but prefer systemPromptId
            params["systemPromptId"] = system_prompt_id

        twilio_inbound_url = f"{base_inbound_url}?{urlencode(params)}"
        twilio_status_callback_url = f"https://{config.PUBLIC_DOMAIN}/twilio/call-status"

        log(f"[CALL_SERVICE] Callback URL for Twilio: {twilio_inbound_url}")
        log(f"[CALL_SERVICE] Status Callback URL for Twilio: {twilio_status_callback_url}")

        call = client.calls.create(
            to=to_number,
            from_=os.getenv("TWILIO_PHONE_NUMBER"),
            url=twilio_inbound_url,
            status_callback=twilio_status_callback_url,
            status_callback_event=["completed", "busy", "failed", "no-answer", "in-progress"],
        )

        log(f"[CALL_SERVICE] Call initiated to {to_number} | SID: {call.sid}")
        return call.sid

    except Exception as e:
        log(f"[CALL_SERVICE] Twilio call initiation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# def initiate_call_with_payload(to_number: str, takker: str = "general") -> str:
#     """
#     Initiates a voice call to the given phone number using Twilio.
#     The call will hit /twilio/inbound-call, which embeds takker into <Stream><Parameter/>.
#     """
#     if not to_number:
#         raise HTTPException(status_code=400, detail="Missing destination number")

#     try:
#         client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))

#         base_inbound_url = f"https://{config.PUBLIC_DOMAIN}/twilio/inbound-call"
#         qs = urlencode({"takker": takker})
#         twilio_inbound_url = f"{base_inbound_url}?{qs}"

#         twilio_status_callback_url = f"https://{config.PUBLIC_DOMAIN}/twilio/call-status"

#         log(f"[CALL_SERVICE] Callback URL for Twilio: {twilio_inbound_url}")
#         log(f"[CALL_SERVICE] Status Callback URL for Twilio: {twilio_status_callback_url}")

#         call = client.calls.create(
#             to=to_number,
#             from_=os.getenv("TWILIO_PHONE_NUMBER"),
#             url=twilio_inbound_url,                 # ← per-call takker travels here
#             status_callback=twilio_status_callback_url,
#             status_callback_event=["completed", "busy", "failed", "no-answer", "in-progress"],
#         )

#         log(f"[CALL_SERVICE] Call initiated to {to_number} | SID: {call.sid}")
#         return call.sid

#     except Exception as e:
#         log(f"[CALL_SERVICE] Twilio call initiation failed: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

def end_twilio_call():
    call_sid = os.environ.get("CURRENT_CALL_SID")
    account_sid = os.environ.get("TWILIO_ACCOUNT_SID")
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN")
    if call_sid and account_sid and auth_token:
        try:
            client = Client(account_sid, auth_token)
            client.calls(call_sid).update(status="completed")
            log(f"Twilio call {call_sid} marked as completed.")
        except Exception as e:
            log(f"Failed to end Twilio call {call_sid}: {e}")
    else:
        log("Missing Twilio credentials or call SID.")
