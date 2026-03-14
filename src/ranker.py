import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .skills import SkillExtractor
from .text_utils import clean_text, normalize_skill


@dataclass
class CandidateResult:
    candidate_id: str
    final_score: float
    semantic_score: float
    skill_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    category: str


class ResumeRanker:
    def __init__(self, skill_extractor: SkillExtractor, w_semantic: float = 0.6, w_skill: float = 0.4):
        if not math.isclose(w_semantic + w_skill, 1.0, abs_tol=1e-9):
            raise ValueError("Weights must sum to 1.0")
        self.skill_extractor = skill_extractor
        self.w_semantic = w_semantic
        self.w_skill = w_skill

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.90,
            stop_words="english",
        )

    @staticmethod
    def _skill_overlap_score(required_skills: List[str], resume_skills: List[str]) -> float:
        if not required_skills:
            return 0.0
        req = set(map(normalize_skill, required_skills))
        res = set(map(normalize_skill, resume_skills))
        return len(req.intersection(res)) / max(len(req), 1)

    def rank(
        self,
        job_description: str,
        resumes: Dict[str, str],
        id_to_category: Dict[str, str],
        required_skills: Optional[List[str]] = None,
    ) -> List[CandidateResult]:
        jd_clean = clean_text(job_description)

        inferred = self.skill_extractor.extract(job_description)
        req_skills = required_skills if required_skills else inferred
        req_skills = sorted(set(map(normalize_skill, req_skills)))

        corpus = [jd_clean] + [clean_text(resumes[cid]) for cid in resumes]
        tfidf = self.vectorizer.fit_transform(corpus)

        sem_scores = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()

        results: List[CandidateResult] = []
        for idx, cid in enumerate(resumes.keys()):
            resume_text = resumes[cid]
            res_skills = self.skill_extractor.extract(resume_text)

            semantic_score = float(sem_scores[idx])
            skill_score = float(self._skill_overlap_score(req_skills, res_skills))
            final_score = float(self.w_semantic * semantic_score + self.w_skill * skill_score)

            matched = sorted(set(req_skills).intersection(set(map(normalize_skill, res_skills))))
            missing = sorted(set(req_skills) - set(map(normalize_skill, res_skills)))

            results.append(
                CandidateResult(
                    candidate_id=cid,
                    final_score=final_score,
                    semantic_score=semantic_score,
                    skill_score=skill_score,
                    matched_skills=matched,
                    missing_skills=missing,
                    category=id_to_category.get(cid, ""),
                )
            )

        results.sort(key=lambda r: (r.final_score, r.semantic_score), reverse=True)
        return results