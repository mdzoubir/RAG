"""Pydantic data models exchanged between the RAG pipeline stages."""

import uuid
from typing import Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A location in a source file: path plus character range."""

    file_path: str
    first_character_index: int
    last_character_index: int


class BM25Index(BaseModel):
    """The persisted BM25 index: inverted index plus length statistics."""
    sources: List[MinimalSource]
    term_freqs: Dict[str, List[Tuple[int, int]]]
    doc_lens: List[int]
    avgdl: float
    n_chunks: int


class UnansweredQuestion(BaseModel):
    """A question without its answer."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its correct sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of RAG questions."""

    rag_questions: List[Union[AnsweredQuestion, UnansweredQuestion]]


class MinimalSearchResults(BaseModel):
    """Retrieved sources for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of the search_dataset command."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of the answer_dataset command."""

    search_results: List[MinimalAnswer]
    k: int
