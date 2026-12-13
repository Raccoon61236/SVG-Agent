"""
Brand Guideline RAG Retriever
Indexes structured customer brand kits (color palettes, typography, tone, design rules)
and retrieves the matching brand context using hybrid TF-IDF cosine + keyword scoring.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer


class BrandGuideline(BaseModel):
    brand_id: str
    brand_name: str
    industry: str
    tone_of_voice: str
    approved_palette: List[str]=Field(...,min_length=2)
    primary_color: str
    accent_color: str
    background_color: str
    surface_color: str
    text_color: str
    approved_fonts: List[str]=Field(...,min_length=1)
    primary_font: str
    design_rules: List[str]=Field(default_factory=list)

    def to_prompt_context(self) -> str:
        rules_str = "\n".join(r for r in self.design_rules)
        return (
            f"Brand: {self.brand_name} ({self.industry})\n"
            f"Tone of Voice: {self.tone_of_voice}\n"
            f"Approved Hex Palette (USE ONLY THESE): {', '.join(self.approved_palette)}\n"
            f"Primary: {self.primary_color} | Accent: {self.accent_color} | "
            f"Background: {self.background_color} | Surface: {self.surface_color} | Text: {self.text_color}\n"
            f"Approved Fonts (USE ONLY THESE): {', '.join(self.approved_fonts)}\n"
            f"Design Rules:\n{rules_str}"
        )


def keywords(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-zA-Z0-9]+",text.lower()) if len(tok)>=3}    

class BrandRAGIndex:
    """Hybrid retriever combining TF-IDF cosine similarity and exact brand-name keyword overlap."""
    def __init__(self,guidelines:List[BrandGuideline],alpha:float=0.65) -> None:
        if not guidelines:
            raise ValueError("BrandRAGIndex requires at least one BrandGuideline.")
        self.guidelines=guidelines
        self.alpha=alpha
        train_data=[f"{g.brand_name} {g.brand_id.replace('_',' ')} {g.industry} {g.tone_of_voice} {' '.join(g.design_rules)}" for g in guidelines]
        self.vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
        mat=self.vectorizer.fit_transform(train_data).toarray().astype(np.float64)
        normalised=np.linalg.norm(mat,axis=1,keepdims=True)
        self.doc_vectors=np.divide(mat,normalised,out=np.zeros_like(mat),where=normalised>0)
        self.doc_keywords=[keywords(doc) for doc in train_data]

    @classmethod
    def from_json(cls,path:str|Path) -> "BrandRAGIndex":
        raw=json.loads(Path(path).read_text(encoding="utf-8"))
        guidelines=[BrandGuideline.model_validate(item) for item in raw]
        return cls(guidelines)

    def retrieve(self,query:str,top_k:int=1) -> List[Tuple[BrandGuideline, float]]:
        q_vec=self.vectorizer.transform([query]).toarray().astype(np.float64)[0]
        q_norm=np.linalg.norm(q_vec)
        q_vec=q_vec/q_norm if q_norm>0 else 0.0
        vec_scores=self.doc_vectors@q_vec

        q_kw=keywords(query)
        scored:List[Tuple[BrandGuideline, float]]=[]
        for idx,guideline in enumerate(self.guidelines):
            kw_overlap=len(q_kw&self.doc_keywords[idx])/len(q_kw) if q_kw else 0.0
            # Explicit bonus if the exact brand name appears in the campaign brief
            name_bonus=0.25 if guideline.brand_name.lower() in query.lower() else 0.0
            score=self.alpha*vec_scores[idx]+(1.0-self.alpha)*kw_overlap+name_bonus
            scored.append((guideline,round(score,4)))

        scored.sort(key=lambda scores:scores[1],reverse=True)
        return scored[:top_k]
