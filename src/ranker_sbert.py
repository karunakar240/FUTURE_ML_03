from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .skills import SkillExtractor
from .text_utils import normalize_skill
from .semantic_sbert import SBERTEncoder


@dataclass
class CandidateResult:
    candidate_id: str
    category: str
    final_score: float
    semantic_score: float
    skill_score: float
    matched_skills: List[str]
    missing_skills: List[str]


class ResumeRankerSBERT:
    """
    Hybrid ranking:
    - semantic_score: cosine(JD_embedding, resume_embedding)
    - skill_score: overlap(required_skills, resume_skills)
    """

    def __init__(self, encoder: SBERTEncoder, skill_extractor: SkillExtractor, w_semantic: float = 0.7, w_skill: float = 0.3):
        if not (0.0 <= w_semantic <= 1.0) or not (0.0 <= w_skill <= 1.0):
            raise ValueError("Weights must be in [0, 1].")
        if abs((w_semantic + w_skill) - 1.0) > 1e-9:
            raise ValueError("Weights must sum to 1.0")

        self.encoder = encoder
        self.skill_extractor = skill_extractor
        self.w_semantic = w_semantic
        self.w_skill = w_skill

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
        precomputed_resume_embeddings: Optional[np.ndarray] = None,
        resume_id_order: Optional[List[str]] = None,
    ) -> List[CandidateResult]:
        inferred = self.skill_extractor.extract(job_description)
        req_skills = required_skills if required_skills else inferred
        req_skills = sorted(set(map(normalize_skill, req_skills)))

        
        ids = resume_id_order if resume_id_order else list(resumes.keys())

        
        jd_emb = self.encoder.encode([job_description])[0]  # (d,)
        if precomputed_resume_embeddings is None:
            res_texts = [resumes[cid] for cid in ids]
            res_emb = self.encoder.encode(res_texts)  # (n, d)
        else:
            res_emb = precomputed_resume_embeddings  # (n, d)

        
        sem_scores = (res_emb @ jd_emb).astype(np.float32)  # (n,)

        results: List[CandidateResult] = []
        for i, cid in enumerate(ids):
            resume_text = resumes[cid]
            res_skills = self.skill_extractor.extract(resume_text)

            semantic_score = float(sem_scores[i])
            skill_score = float(self._skill_overlap_score(req_skills, res_skills))
            final_score = float(self.w_semantic * semantic_score + self.w_skill * skill_score)

            matched = sorted(set(req_skills).intersection(set(map(normalize_skill, res_skills))))
            missing = sorted(set(req_skills) - set(map(normalize_skill, res_skills)))

            results.append(
                CandidateResult(
                    candidate_id=cid,
                    category=id_to_category.get(cid, ""),
                    final_score=final_score,
                    semantic_score=semantic_score,
                    skill_score=skill_score,
                    matched_skills=matched,
                    missing_skills=missing,
                )
            )

        results.sort(key=lambda r: (r.final_score, r.semantic_score), reverse=True)
        return results