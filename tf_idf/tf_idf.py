import os
import sys
import nltk
import pandas as pd
from dotenv import load_dotenv
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter, defaultdict

nltk.download("stopwords")
load_dotenv()

INPUT_TXT_FILE = os.environ["TEXT_EXTRACTOR_OUTPUT"]
TF_IDF_OUTPUT = os.environ["TFIDF_OUTPUT_FILE"]
PAPER_DELIMITER = os.environ["PAPER_DELIMITER"]
MAX_DF = float(os.environ["TFIDF_MAX_DF"])
MIN_DF = int(os.environ["TFIDF_MIN_DF"])

base_stopwords = stopwords.words("english")
custom_stopwords = os.environ["STOP_WORDS"]
if custom_stopwords:
    base_stopwords.extend(custom_stopwords.split(","))
STOP_WORDS = base_stopwords

if not PAPER_DELIMITER:
    print("ERROR: PAPER_END_DELIMITER not set or empty in .env.")
    sys.exit(1)


def run_tf_idf_ranking():
    if not INPUT_TXT_FILE or not TF_IDF_OUTPUT:
        print("ERROR: Missing environment variables for input/output paths.")
        sys.exit(1)

    print("--- TF-IDF Term Extraction Configuration ---")
    print(f"Input: {INPUT_TXT_FILE}\nOutput: {TF_IDF_OUTPUT}\nDelimiter: '{PAPER_DELIMITER}'")
    print(f"Max DF: {MAX_DF}\nMin DF: {MIN_DF}\nStop Words: {STOP_WORDS or 'None'}")
    print("-------------------------------------------")

    def load_and_split_text(filepath, delimiter):
        if not os.path.exists(filepath):
            print(f"ERROR: File '{filepath}' not found.")
            return None
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        docs = [doc.strip() for doc in content.split(delimiter) if doc.strip()]
        if not docs:
            print(f"ERROR: No documents found. Check delimiter '{delimiter}'.")
            return None
        print(f"Loaded {len(content):,} characters, split into {len(docs)} documents.")
        return docs

    try:
        en_stemmer = SnowballStemmer("english")
    except LookupError:
        print("ERROR: NLTK Snowball stemmer not found.")
        sys.exit(1)

    # ---- Custom vectorizer that keeps track of original readable forms ----
    class StemmedTfidfVectorizer(TfidfVectorizer):
        def build_analyzer(self):
            analyzer = super().build_analyzer()
            if not hasattr(self, "stem_to_original"):
                from collections import Counter, defaultdict
                self.stem_to_original = defaultdict(Counter)

            def stem_and_track(doc):
                for token in analyzer(doc):
                    if token.isdigit():
                        continue
                    stem = en_stemmer.stem(token)
                    self.stem_to_original[stem][token] += 1
                    yield stem

            return stem_and_track

    print("\nLoading and splitting documents...")
    corpus = load_and_split_text(INPUT_TXT_FILE, PAPER_DELIMITER)
    if not corpus:
        print("Could not load documents. Aborting TF-IDF process.")
        sys.exit(1)

    print("\nInitializing Stemmed TF-IDF Vectorizer...")
    vectorizer = StemmedTfidfVectorizer(
        stop_words=STOP_WORDS,
        max_df=MAX_DF,
        min_df=MIN_DF,
        ngram_range=(1, 3),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )

    print("Calculating TF-IDF scores...")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()
    if not feature_names.any():
        print("ERROR: No terms extracted by TF-IDF.")
        sys.exit(1)

    scores = tfidf_matrix.sum(axis=0).A1
    ranked_terms = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)

    # ---- Convert stems back to readable forms ----
    readable_ranking = []
    for stem, score in ranked_terms:
        originals = vectorizer.stem_to_original.get(stem, None)
        if originals:
            # choose most frequent original form
            readable = originals.most_common(1)[0][0]
        else:
            readable = stem
        readable_ranking.append((readable, score))

    print("\n--- Top 20 Readable Terms ---")
    for term, score in readable_ranking[:20]:
        print(f"{term}: {score:.4f}")

    output_dir = os.path.dirname(TF_IDF_OUTPUT)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(readable_ranking, columns=["Readable_Term", "Global_TFIDF_Score"])
    df.to_csv(TF_IDF_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} readable terms to '{TF_IDF_OUTPUT}'.")
