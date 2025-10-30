import os
import re
import pdftotext
import unicodedata
from dotenv import load_dotenv

load_dotenv()

TEXT_PATH = os.environ["TEXT_PATH"]
OUTPUT_FILE = os.environ["TEXT_EXTRACTOR_OUTPUT"]
PAPER_DELIMITER = os.environ["PAPER_DELIMITER"]

def extract_text():
    def process_pdf(file_path, filename):
        try:
            with open(file_path, "rb") as f:
                pdf = pdftotext.PDF(f)
        except (pdftotext.Error, Exception) as e:
            print(f"  -> ERROR processing '{filename}': {e}")
            return ""

        text = "\n\n".join(pdf)
        try:
            text = unicodedata.normalize("NFKD", text)
        except TypeError:
            print(f"  -> WARNING: Could not normalize '{filename}'.")
        try:
            text = re.sub(r"[^a-zA-Z0-9\s áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ-]", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
        except Exception as e:
            print(f"  -> ERROR cleaning '{filename}': {e}")
            return ""
        return text

    if not os.path.isdir(TEXT_PATH):
        print(f"ERROR: '{TEXT_PATH}' is not a valid directory.")
        return ""

    pdf_files = [f for f in os.listdir(TEXT_PATH) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"No PDF files found in '{TEXT_PATH}'.")
        return ""

    print(f"Found {len(pdf_files)} PDF files. Starting extraction...")
    all_texts = []

    for filename in pdf_files:
        path = os.path.join(TEXT_PATH, filename)
        print(f"Processing file: {filename}...")
        cleaned = process_pdf(path, filename)
        if cleaned:
            all_texts.append(cleaned)
            print("  -> Successfully processed.")
        else:
            print(f"  -> Skipped '{filename}'.")

    if not all_texts:
        print("No text could be extracted from any PDF files.")
        return ""

    final_content = f"\n\n{PAPER_DELIMITER}\n\n".join(all_texts)
    output_dir = os.path.dirname(OUTPUT_FILE)
    output_file_path = OUTPUT_FILE

    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            print(f"\nCreated output directory: {output_dir}")
        except OSError as e:
            print(f"\nERROR creating directory {output_dir}: {e}")
            output_file_path = os.path.basename(OUTPUT_FILE)
            print(f"Saving to current directory as '{output_file_path}'...")

    try:
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(final_content)
        print(f"\nExtracted text from {len(all_texts)} files saved to '{output_file_path}'.")
    except Exception as e:
        print(f"\nERROR writing output file '{output_file_path}': {e}")
        return ""

    return final_content
