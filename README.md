This project is an AI-based translation application that uses Transformer machine
translation models from Hugging Face and provides a GUI built with PyQt5.
Main Components:Component Purpose
get_base_dir() Detects execution path (script vs compiled EXE)
find_snapshot_folder() Locates offline model files inside Hugging Face cache
validate_model_files() Ensures model files are complete and usable
TranslatorWorker Runs translation in a background thread to avoid freezing UI
_split_paragraphs() Splits input text into manageable chunks for stable translation
TranslatorApp GUI class for user interaction (input, language selection, output)
Translation Flow:
1. User enters text.
2. User selects source and target languages.
3. On clicking Translate:
o The model and tokenizer are loaded (local or remote).
o The text is split into chunks.
o Each chunk is translated.
4. Final translated output is displayed on screen.
