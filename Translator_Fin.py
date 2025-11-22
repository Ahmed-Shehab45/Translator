# -*- coding: utf-8 -*-
"""
Ahmed Shehab Translator (Global Model Version)
"""

import sys
import gc
import torch
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QPushButton,
    QPlainTextEdit, QComboBox, QProgressBar, QMessageBox, QHBoxLayout
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QThread
from transformers import MarianMTModel, MarianTokenizer

# ---------- Global Model Cache ----------
global_model = None
global_tokenizer = None
current_src_tgt = (None, None)

def load_model(src_lang, tgt_lang):
    global global_model, global_tokenizer, current_src_tgt

    # If model already loaded for same language pair, reuse it
    if global_model and current_src_tgt == (src_lang, tgt_lang):
        return global_tokenizer, global_model

    # Clear memory before loading new model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_name = f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"
    print(f"Loading model: {model_name}")
    global_tokenizer = MarianTokenizer.from_pretrained(model_name)
    global_model = MarianMTModel.from_pretrained(model_name)
    current_src_tgt = (src_lang, tgt_lang)
    print("Model loaded successfully")
    return global_tokenizer, global_model


# ---------- Translation Worker ----------
class TranslatorWorker(QObject):
    progress = pyqtSignal(int)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, text, src_lang, tgt_lang, max_chunk_size=800):
        super().__init__()
        self.text = text
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.max_chunk_size = max_chunk_size

    def _split_paragraphs(self, text):
        """Split text into paragraphs and sub-chunks while preserving newlines."""
        raw_paragraphs = text.splitlines(keepends=True)
        paragraphs = []
        for p in raw_paragraphs:
            stripped = p.strip()
            if not stripped:
                paragraphs.append(p)
                continue
            if len(stripped) > self.max_chunk_size:
                words = stripped.split()
                current = ""
                for w in words:
                    if len(current) + len(w) + 1 > self.max_chunk_size:
                        paragraphs.append(current.strip() + "\n")
                        current = w
                    else:
                        current += " " + w
                if current.strip():
                    paragraphs.append(current.strip() + "\n")
            else:
                paragraphs.append(stripped + "\n")
        return paragraphs

    def run(self):
        try:
            tokenizer, model = load_model(self.src_lang, self.tgt_lang)

            paragraphs = self._split_paragraphs(self.text)
            total = len(paragraphs)
            results = [""] * total

            for i, chunk in enumerate(paragraphs):
                if not chunk.strip():
                    results[i] = chunk
                else:
                    inputs = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True)
                    translated = model.generate(**inputs)
                    results[i] = tokenizer.decode(translated[0], skip_special_tokens=True) + "\n"
                self.progress.emit(int((i + 1) / total * 100))

            final_text = "".join(results)
            self.finished.emit(final_text)
        except Exception as e:
            self.error.emit(str(e))


# ---------- Main GUI ----------
class TranslatorApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SHEHAB Translator (Offline Transformers)")
        self.setGeometry(300, 100, 900, 600)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Language Selection
        lang_layout = QHBoxLayout()
        self.src_lang = QComboBox()
        self.tgt_lang = QComboBox()
        languages = {
            "English": "en", "Arabic": "ar", "French": "fr", "German": "de",
            "Spanish": "es", "Italian": "it", "Russian": "ru", "Chinese": "zh"
        }
        for name, code in languages.items():
            self.src_lang.addItem(name, code)
            self.tgt_lang.addItem(name, code)

        self.src_lang.setCurrentText("English")
        self.tgt_lang.setCurrentText("Arabic")

        lang_layout.addWidget(QLabel("From:"))
        lang_layout.addWidget(self.src_lang)
        lang_layout.addWidget(QLabel("To:"))
        lang_layout.addWidget(self.tgt_lang)
        layout.addLayout(lang_layout)

        # Input Text
        layout.addWidget(QLabel("Input Text:"))
        self.input_text = QPlainTextEdit()
        layout.addWidget(self.input_text)

        # Translate Button
        self.translate_btn = QPushButton("Translate")
        self.translate_btn.clicked.connect(self.start_translation)
        layout.addWidget(self.translate_btn)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # Output Text
        layout.addWidget(QLabel("Translated Text:"))
        self.output_text = QPlainTextEdit()
        self.output_text.setReadOnly(True)
        layout.addWidget(self.output_text)

        self.setLayout(layout)

    def start_translation(self):
        text = self.input_text.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Warning", "Please enter text to translate.")
            return

        src = self.src_lang.currentData()
        tgt = self.tgt_lang.currentData()
        if src == tgt:
            QMessageBox.warning(self, "Warning", "Source and target languages cannot be the same.")
            return

        self.translate_btn.setEnabled(False)
        self.output_text.clear()
        self.progress_bar.setValue(0)

        # QThread setup
        self.thread = QThread()
        self.worker = TranslatorWorker(text, src, tgt)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.display_result)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.error.connect(self.display_error)
        self.worker.error.connect(self.thread.quit)
        self.worker.error.connect(self.worker.deleteLater)

        self.thread.start()

    def display_result(self, translated_text):
        self.output_text.setPlainText(translated_text)
        self.translate_btn.setEnabled(True)

    def display_error(self, error_msg):
        QMessageBox.critical(self, "Error", f"Translation failed:\n{error_msg}")
        self.translate_btn.setEnabled(True)


# ---------- Run App ----------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TranslatorApp()
    window.show()
    sys.exit(app.exec_())
