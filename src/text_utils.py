import re
from bs4 import BeautifulSoup


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = str(text).lower()

    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", text)
    text = re.sub(r"http[s]?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{6,10}\b", " ", text)

    # keep + and # for c++/c#
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_skill(skill: str) -> str:
    s = str(skill).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def html_to_text(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(str(html), "html.parser")
    return soup.get_text(separator=" ")