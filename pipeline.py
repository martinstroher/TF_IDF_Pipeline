from text_extractor import text_textractor_1_1
from term_categorizer.term_categorizer import run_term_categorization
from nld_generator.nld_generator_1_4 import run_nld_generation
from tf_idf.tf_idf import run_tf_idf_ranking


def main():
    text_textractor_1_1.extract_text()
    run_tf_idf_ranking()
    run_nld_generation()
    run_term_categorization()

if __name__ == "__main__":
    main()
