def log(msg):
    print(f"[MASTER] {msg}")


# def _synth_one_chunk(self, chunk: str):
    #     mode, arg = self._speaker_selection()
    #     with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
    #         out_wav = tmp.name
    #     try:
    #         kwargs = dict(text=chunk, file_path=out_wav, language=TTS_LANGUAGE)
    #         if mode == "wav":
    #             kwargs["speaker_wav"] = arg
    #         elif mode == "name":
    #             kwargs["speaker"] = arg

    #         logging.info("[XTTS] tts_to_file kwargs: which=%s",
    #                     "speaker_wav" if "speaker_wav" in kwargs else ("speaker" if "speaker" in kwargs else "none"))
    #         self.tts.tts_to_file(**kwargs)
    #         return out_wav, "primary"

    #     except Exception as e:
    #         logging.warning("[TTS] Primary synth failed: %s", e)
    #         # Fallback — single-speaker model
    #         try:
    #             if not hasattr(self, "_tts_fallback") or self._tts_fallback is None:
    #                 from TTS.api import TTS as _TTS
    #                 self._tts_fallback = _TTS("tts_models/en/ljspeech/tacotron2-DDC", gpu=False)
    #                 logging.info("✅ Loaded fallback TTS: tts_models/en/ljspeech/tacotron2-DDC")
    #             self._tts_fallback.tts_to_file(text=chunk, file_path=out_wav)
    #             return out_wav, "fallback"
    #         except Exception as ee:
    #             logging.error("[TTS] Fallback synth failed: %s", ee)
    #             try: os.remove(out_wav)
    #             except Exception: pass
    #             return None, None