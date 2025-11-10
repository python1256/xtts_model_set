from TTS.api import TTS as CoquiTTS


class PatchedTTS(CoquiTTS):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def is_multi_lingual(self):
        return True
