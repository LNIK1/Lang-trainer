#!/usr/bin/env python3
"""
main.py

Updated to avoid importing torch directly (or letting an import error crash the app).
- Imports gpt_module with importlib inside a try/except so the app can start even if
  torch/c10.dll initialization fails during module import.
- If gpt_module failed to import, the UI still opens and shows a clear message when
  the user tries to generate (guidance on fixes is shown).
- Preserves your original UI layout and logic.
"""
import sys
import traceback
import importlib
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QComboBox, QPushButton,
    QTextEdit, QMessageBox
)
from PyQt5.QtGui import QIcon

# voice_module and styles are assumed to be safe to import
from voice_module import speak, listen, available_tts_engines
from styles import STYLES, THEMES, LEVELS, LANGUAGES, LANG_CODE, LANG_CODE_SHORT

# Try to import gpt_module in a guarded way so that an OSError during torch import
# does not crash the whole application.
gpt_module = None
gpt_import_error = None
try:
    # dynamic import so we can catch import-time exceptions and keep running
    gpt_module = importlib.import_module("gpt_module")
except Exception as e:
    gpt_module = None
    gpt_import_error = e
    # Log traceback to console for diagnostics
    print("Failed to import gpt_module (captured):", repr(e))
    traceback.print_exc()


class LanguageTutor(QWidget):
    def __init__(self, preload_ok: bool = True, preload_err: Exception = None,
                 gpt_present: bool = True, gpt_import_err: Exception = None):
        super().__init__()
        self.setMinimumSize(1024, 700)
        self.setWindowTitle("Lang Trainer")
        try:
            self.setWindowIcon(QIcon("app_icon.ico"))
        except Exception:
            pass

        self._preload_ok = preload_ok
        self._preload_err = preload_err
        self._gpt_present = gpt_present
        self._gpt_import_err = gpt_import_err

        self.init_ui()

        # If gpt_module import failed or preload failed, show a single warning to user
        if not self._gpt_present:
            msg = (
                "Local backend (gpt_module) failed to import. Local model generation is disabled.\n\n"
                "Possible fixes:\n"
                " - Run the app with the project's venv python (use run_app.bat)\n"
                " - Reinstall CPU-only torch inside the venv:\n"
                "     pip uninstall -y torch torchvision torchaudio\n"
                "     pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio\n"
                " - Install Microsoft Visual C++ Redistributable (x64): https://aka.ms/vs/17/release/vc_redist.x64.exe\n"
                " - Set NVIDIA Power Management to 'Prefer maximum performance' and reboot\n\n"
                f"Import error detail: {self._gpt_import_err!r}"
            )
            QMessageBox.warning(self, "Local backend unavailable", msg)
        elif not self._preload_ok:
            detail = self._preload_err or getattr(gpt_module, "LOCAL_IMPORT_ERROR", None)
            msg = (
                "Local model initialization failed during app startup.\n\n"
                "The app will continue but will not be able to generate locally.\n\n"
                "Options:\n"
                " - Enable Hugging Face inference in config.py (set USE_HF=True) and provide HUGGINGFACE_API_TOKEN,\n"
                " - Reinstall CPU-only torch (commands shown in the first message above),\n"
                " - Install Microsoft Visual C++ Redistributable (x64) and ensure NVIDIA/Windows power settings do not interfere.\n\n"
                f"Detail: {detail}"
            )
            QMessageBox.warning(self, "Local model unavailable", msg)

    def init_ui(self):
        layout = QVBoxLayout()

        # Language selection (target language to study)
        self.language_box = QComboBox(self)
        self.language_box.addItems(LANGUAGES)
        layout.addWidget(QLabel("Language to study:"))
        layout.addWidget(self.language_box)

        # Level
        self.level_box = QComboBox(self)
        self.level_box.addItems(LEVELS)
        layout.addWidget(QLabel("Level:"))
        layout.addWidget(self.level_box)

        # Theme
        self.theme_box = QComboBox(self)
        self.theme_box.addItems(THEMES)
        layout.addWidget(QLabel("Theme:"))
        layout.addWidget(self.theme_box)

        # Style
        self.style_box = QComboBox(self)
        self.style_box.addItems(STYLES)
        layout.addWidget(QLabel("Style:"))
        layout.addWidget(self.style_box)

        # TTS engine choice
        self.tts_box = QComboBox(self)
        try:
            self.tts_box.addItems(available_tts_engines())
        except Exception:
            # if voice module has issues, show empty list
            pass
        layout.addWidget(QLabel("TTS Engine:"))
        layout.addWidget(self.tts_box)

        # User input area
        self.input_text = QTextEdit(self)
        self.input_text.setPlaceholderText("Type your message or leave blank for random prompt")
        layout.addWidget(self.input_text)

        # Voice input button
        self.voice_btn = QPushButton("🎤 Voice Input", self)
        self.voice_btn.clicked.connect(self.handle_voice_input)
        layout.addWidget(self.voice_btn)

        # Submit button
        self.submit_btn = QPushButton("Start Lesson", self)
        self.submit_btn.clicked.connect(self.handle_submit)
        layout.addWidget(self.submit_btn)

        # Output area
        self.output_text = QTextEdit(self)
        self.output_text.setReadOnly(True)
        layout.addWidget(QLabel("GPT Feedback:"))
        layout.addWidget(self.output_text)

        # Voice output button
        self.speak_btn = QPushButton("🔊 Speak Output", self)
        self.speak_btn.clicked.connect(self.handle_speak_output)
        layout.addWidget(self.speak_btn)

        self.setLayout(layout)

    def handle_voice_input(self):
        lang = self.language_box.currentText()
        lang_code = LANG_CODE.get(lang, "en-US")
        try:
            text = listen(lang_code)
        except Exception as e:
            text = ""
            QMessageBox.warning(self, "Voice Input Error", f"Voice input failed: {e}")
        self.input_text.setText(text)

    def handle_submit(self):
        # Build prompt
        target_language = self.language_box.currentText()
        level = self.level_box.currentText()
        style = self.style_box.currentText()
        theme = self.theme_box.currentText()
        prompt = self.input_text.toPlainText().strip()
        if not prompt:
            prompt = f"Please create an exercise about '{theme}' suitable for {level} in {style} style."

        # If gpt_module is not importable, don't attempt local generation
        if gpt_module is None:
            QMessageBox.warning(
                self, "Generation Unavailable",
                "Local generation backend is unavailable (gpt_module failed to import).\n\n"
                "Fix environment or enable Hugging Face inference in config.py and restart the app."
            )
            return

        # Disable UI while generating
        self.submit_btn.setEnabled(False)
        self.submit_btn.repaint()
        try:
            output = gpt_module.ask_gpt(prompt, level=level, style=style, target_language=target_language)
        except Exception as e:
            output = f"Error during generation: {e}\n\nTraceback:\n{traceback.format_exc()}"
        finally:
            self.submit_btn.setEnabled(True)

        self.output_text.setText(output)

    def handle_speak_output(self):
        lang = self.language_box.currentText()
        tts_engine = self.tts_box.currentText()
        lang_short = LANG_CODE_SHORT.get(lang, LANG_CODE.get(lang, "en-US").split("-")[0])
        try:
            speak(self.output_text.toPlainText(), lang_code=lang_short, engine=tts_engine)
        except Exception as e:
            QMessageBox.warning(self, "TTS Error", f"Speaking failed: {e}")


def main():
    # Try to preload local pipeline safely if gpt_module was imported
    preload_ok = True
    preload_err = None
    if gpt_module is not None:
        try:
            preload_ok, preload_err = gpt_module.preload_local_model()
        except Exception as e:
            preload_ok = False
            preload_err = e

    app = QApplication(sys.argv)
    tutor = LanguageTutor(preload_ok=preload_ok, preload_err=preload_err,
                          gpt_present=(gpt_module is not None), gpt_import_err=gpt_import_error)
    tutor.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()