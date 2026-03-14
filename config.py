from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    CSV_PATH: str = "data/Resume/Resume.csv"
    PDF_ROOT: str = "data/pdf"  # optional

    COL_ID: str = "ID"
    COL_STR: str = "Resume_str"
    COL_HTML: str = "Resume_html"
    COL_CATEGORY: str = "Category"

    CLASSIFIER_TEXT_COL: str = "Resume_str"

    
    SBERT_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"