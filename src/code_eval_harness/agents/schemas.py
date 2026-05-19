from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Literal


class Citation(BaseModel):
    file_path: str = Field(..., description="Repo-relative path")
    line_start: int
    line_end: int
    snippet: str = Field(..., description="Verbatim code excerpt")

    @field_validator("snippet")
    @classmethod
    def truncate_snippet(cls, v: str) -> str:
        return v[:500]


class Answer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: str = Field(..., description="The direct answer to the user's question")
    code_citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"]
    reasoning: str = Field(..., description="2-3 sentence explanation of how citations support the claim")


class GoldenEntry(BaseModel):
    id: str
    question: str
    repo: str
    reference_files: list[str]
    reference_line_ranges: list[tuple[int, int]] = Field(default_factory=list)
    expected_claim_summary: str
    difficulty: Literal["easy", "medium", "hard"]
    category: Literal["feature_explanation", "api_usage", "bug_investigation", "config", "internals"]


class DeterministicScore(BaseModel):
    file_overlap: float
    line_overlap: float
    citation_count_ok: bool


class ModelGradedScore(BaseModel):
    model_config = ConfigDict(extra="ignore")
    faithfulness: float = Field(..., ge=0, le=1)
    context_precision: float = Field(..., ge=0, le=1)
    answer_relevance: float = Field(..., ge=0, le=1)
    reasoning: str


class KeepRateScore(BaseModel):
    model_config = ConfigDict(extra="ignore")
    would_accept: bool
    rationale: str


class EvalResult(BaseModel):
    entry_id: str
    question: str
    predicted_answer: Answer
    deterministic: DeterministicScore
    model_graded: ModelGradedScore
    keep_rate: KeepRateScore
    latency_ms: int
    token_count: int
