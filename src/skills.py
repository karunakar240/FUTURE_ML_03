import re
from typing import Dict, List

from .text_utils import clean_text, normalize_skill


DEFAULT_SKILL_TAXONOMY: Dict[str, List[str]] = {
    "python": ["python"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "c sharp"],
    "sql": ["sql", "postgresql", "mysql", "sqlite", "mssql", "sql server"],

    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "cv"],
    "statistics": ["statistics", "statistical analysis"],
    "data analysis": ["data analysis", "data analytics"],

    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "tensorflow": ["tensorflow", "tf"],
    "pytorch": ["pytorch", "torch"],

    "git": ["git", "github", "gitlab"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "mlflow": ["mlflow"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],

    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
}


class SkillExtractor:
    def __init__(self, taxonomy: Dict[str, List[str]] | None = None):
        self.taxonomy = taxonomy or DEFAULT_SKILL_TAXONOMY
        self._patterns = self._build_patterns(self.taxonomy)

    @staticmethod
    def _build_patterns(taxonomy: Dict[str, List[str]]) -> Dict[str, re.Pattern]:
        patterns: Dict[str, re.Pattern] = {}
        for canonical, aliases in taxonomy.items():
            escaped = []
            for a in aliases:
                a = normalize_skill(a)
                a_regex = re.escape(a).replace(r"\ ", r"\s+")
                escaped.append(a_regex)

            combined = (
                r"(?:^|[\s,;/\(\)\[\]\{\}\.])(" + "|".join(escaped) + r")(?:$|[\s,;/\(\)\[\]\{\}\.])"
            )
            patterns[canonical] = re.compile(combined, flags=re.IGNORECASE)

        return patterns

    def extract(self, text: str) -> List[str]:
        text = " " + clean_text(text) + " "
        found = []
        for canonical, pattern in self._patterns.items():
            if pattern.search(text):
                found.append(canonical)
        return sorted(set(found))