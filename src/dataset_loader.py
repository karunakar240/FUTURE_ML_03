from __future__ import annotations

from typing import Dict, Tuple, Optional
import pandas as pd

from .text_utils import html_to_text


def load_dataset_resumes(
    csv_path: str,
    col_id: str,
    col_str: str,
    col_html: str,
    col_category: str,
    source: str = "str",  # "str" or "html"
    limit: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, str]]:
    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit).copy()

    resumes: Dict[str, str] = {}
    id_to_category: Dict[str, str] = {}

    for _, row in df.iterrows():
        rid = str(row[col_id]).strip()
        cat = str(row[col_category]).strip()

        if source == "str":
            text = str(row.get(col_str, "") or "")
        elif source == "html":
            text = html_to_text(row.get(col_html, "") or "")
        else:
            raise ValueError("source must be 'str' or 'html'")

        resumes[rid] = text
        id_to_category[rid] = cat

    return df, resumes, id_to_category