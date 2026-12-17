from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Block(BaseModel):
    block_id: str
    text: str
    page: int
    bbox: list[float]
    size: float = 0.0
    bold: bool = False


class BlockSpan(BaseModel):
    page: int
    bbox: list[float]
    text: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str = "正文"
    pages: list[int] = Field(default_factory=list)
    spans: list[BlockSpan] = Field(default_factory=list)
    text: str
    kind: Literal["text", "table"] = "text"


class RawCitation(BaseModel):
    sid: str
    quote: str = Field(min_length=1, max_length=500)


class Citation(BaseModel):
    sid: str
    quote: str
    chunk_id: str = ""
    doc_id: str = ""
    page: int = -1
    bbox: list[float] | None = None
    status: Literal["exact", "fuzzy", "invalid"] = "invalid"
    location: Literal["quote", "paragraph", "unavailable"] = "unavailable"


class AnswerPayload(BaseModel):
    answer: str
    citations: list[RawCitation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class CardModel(BaseModel):
    research_problem: str | None = None
    method: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    main_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("method", "datasets", "metrics", "main_findings", "limitations", mode="before")
    @classmethod
    def normalize_list_fields(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        return value
