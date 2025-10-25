# styles.py
# Training styles, themes, levels (interface remains English)

STYLES = [
    "dialogue",
    "test",
    "listening",
    "free practice"
]

THEMES = [
    "Travel",
    "Work",
    "Daily Life",
    "Technology",
    "Culture",
    "Hobbies",
    "Health"
]

# Expanded levels from Beginner to Fluent (CEFR labels with short explanations)
LEVELS = [
    "A1 (Beginner)",
    "A2 (Elementary)",
    "B1 (Pre-Intermediate)",
    "B2 (Intermediate)",
    "C1 (Advanced)",
    "C2 (Fluent)"
]

# Supported target languages and their typical locale codes for STT/TTS
LANGUAGES = [
    "English",
    "Spanish",
    "French",
    "Italian",
    "Chinese (Mandarin)",
    "Japanese",
    "Korean"
]

# Mapping from display name to language code used by Google SR (full locale)
LANG_CODE = {
    "English": "en-US",
    "Spanish": "es-ES",
    "French": "fr-FR",
    "Italian": "it-IT",
    "Chinese (Mandarin)": "zh-CN",
    "Japanese": "ja-JP",
    "Korean": "ko-KR"
}

# Short codes for TTS libraries like gTTS and for pyttsx3 voice matching
LANG_CODE_SHORT = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "Italian": "it",
    "Chinese (Mandarin)": "zh-cn",
    "Japanese": "ja",
    "Korean": "ko"
}