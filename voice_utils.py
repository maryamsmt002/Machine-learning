import os
import uuid
import whisper
from gtts import gTTS

AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_output")
os.makedirs(AUDIO_DIR, exist_ok=True)

_WHISPER_CACHE = {}


def load_whisper(model_size="base"):
    if model_size not in _WHISPER_CACHE:
        _WHISPER_CACHE[model_size] = whisper.load_model(model_size)
    return _WHISPER_CACHE[model_size]


def transcribe_audio(audio_path, model_size="base", language=None):
    if not audio_path or not os.path.exists(audio_path):
        return {"ok": False, "text": "", "language": None, "error": "Audio file not found"}
    try:
        model = load_whisper(model_size)
        kwargs = {"fp16": False}
        if language and language != "auto":
            kwargs["language"] = language
        result = model.transcribe(audio_path, **kwargs)
        return {
            "ok": True,
            "text": (result.get("text") or "").strip(),
            "language": result.get("language"),
            "error": None,
        }
    except Exception as e:
        return {"ok": False, "text": "", "language": None, "error": str(e)}


def text_to_speech(text, lang="en"):
    clean_text = " ".join(str(text or "").split())
    if not clean_text:
        return None, "Empty text for TTS"
    try:
        # gTTS supports 'en', 'ur', 'hi', etc. Fallback to 'en' if unsupported
        use_lang = lang if lang in ("en", "ur", "hi") else "en"
        out_path = os.path.join(AUDIO_DIR, f"reply_{uuid.uuid4().hex[:8]}.mp3")
        tts = gTTS(text=clean_text[:1500], lang=use_lang, slow=False)
        tts.save(out_path)
        return out_path, None
    except Exception as e:
        return None, str(e)