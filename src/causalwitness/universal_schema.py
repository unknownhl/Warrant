from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CandidateOrigin:
    commit: str
    date: Optional[int]
    subject: str
    changed_files: List[str]
    score: float
    retrieval_sources: List[str] = field(default_factory=list)
    evidence: Dict[str, object] = field(default_factory=dict)
