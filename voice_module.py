import os
import tempfile
import time
import threading

# Try to import optional libraries. If absent, we'll fall back.
try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    from gtts import gTTS
except Exception:
    gTTS = None

try:
    from playsound import playsound
except Exception:
    playsound = None

import speech_recognition as sr

def available_tts_engines():
    engines = []
    engines.append("auto")
    if pyttsx3 is not None:
        engines.append("pyttsx3 (offline)")
    if gTTS is not None and playsound is not None:
        engines.append("gTTS (online)")
    # keep unique
    return engines

def _select_voice_for_lang(engine_obj, lang_code):
    """
    Try to find a pyttsx3 voice that matches the language code.
    Fallback to default voice if none found.
    """
    try:
        voices = engine_obj.getProperty('voices')
    except Exception:
        return None
    lang_short = lang_code.split('-')[0].lower()
    for v in voices:
        try:
            # voice.languages may be a list of bytes or strings in different platforms
            langs = []
            if hasattr(v, 'languages') and v.languages:
                for item in v.languages:
                    if isinstance(item, bytes):
                        try:
                            langs.append(item.decode('utf-8').lower())
                        except Exception:
                            langs.append(str(item).lower())
                    else:
                        langs.append(str(item).lower())
            # also check name and id
            if any(lang_short in s for s in langs) or lang_short in v.name.lower() or lang_short in v.id.lower():
                return v.id
        except Exception:
            continue
    return None

def _speak_pyttsx3(text, lang_code="en"):
    if pyttsx3 is None:
        raise RuntimeError("pyttsx3 is not installed")
    engine = pyttsx3.init()
    voice_id = _select_voice_for_lang(engine, lang_code)
    if voice_id:
        try:
            engine.setProperty('voice', voice_id)
        except Exception:
            pass
    engine.say(text)
    engine.runAndWait()

def _speak_gtts(text, lang_code="en"):
    if gTTS is None or playsound is None:
        raise RuntimeError("gTTS or playsound is not installed")
    # gTTS language expects short code like 'en', 'es', 'fr'
    lang = lang_code.split('-')[0]
    # create temp file
    fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        tts = gTTS(text=text, lang=lang)
        tts.save(tmp_path)
        # playsound blocks until playback ends; run in separate thread to be safe (but block here so function returns after playing)
        playsound(tmp_path)
        # small sleep to ensure file is not in use
        time.sleep(0.2)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

def speak(text, lang_code="en", engine="auto"):
    """
    Speak text using chosen engine:
      - engine: "auto", "pyttsx3 (offline)", "gTTS (online)"
    lang_code: short form like "en" or "en-US" (we use prefix)
    """
    if not text:
        return
    # normalize engine selection
    eng = engine.lower()
    if eng == "auto":
        # prefer gTTS if available and system has playsound; else pyttsx3
        if gTTS is not None and playsound is not None:
            eng_choice = "gtts"
        elif pyttsx3 is not None:
            eng_choice = "pyttsx3"
        else:
            raise RuntimeError("No TTS engines are available. Install pyttsx3 or gTTS+playsound.")
    elif "gtts" in eng:
        eng_choice = "gtts"
    elif "pyttsx3" in eng:
        eng_choice = "pyttsx3"
    else:
        eng_choice = "pyttsx3"

    # run sync (blocking): gTTS uses playsound which blocks
    try:
        if eng_choice == "gtts":
            _speak_gtts(text, lang_code)
        else:
            _speak_pyttsx3(text, lang_code)
    except Exception as e:
        # fallback: if gTTS failed, try pyttsx3
        try:
            if eng_choice != "pyttsx3" and pyttsx3 is not None:
                _speak_pyttsx3(text, lang_code)
        except Exception:
            # final silent fail
            print("TTS error:", e)

def listen(lang_code="en-US", timeout=5, phrase_time_limit=15):
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        r.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = r.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        except Exception as e:
            return f"Listening error: {e}"
    try:
        text = r.recognize_google(audio, language=lang_code)
        return text
    except sr.UnknownValueError:
        return "Could not understand audio"
    except sr.RequestError as e:
        return f"Speech recognition service error: {e}"
    except Exception as e:
        return f"Could not understand audio: {e}"