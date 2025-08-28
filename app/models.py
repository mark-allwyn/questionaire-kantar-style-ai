# app/models.py
from __future__ import annotations
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


# =========================
# Core authoring structures
# =========================

class AnswerOption(BaseModel):
    code: str
    label: str
    # Valence can be used to gently push preferences (-1..+1); optional
    valence: Optional[float] = None


class Question(BaseModel):
    id: str
    text: str
    # "single" | "multi" | "likert" | "open"
    qtype: str
    # Use construct_tag (avoid "construct" which shadows BaseModel.construct)
    construct_tag: Optional[str] = None

    options: List[AnswerOption] = Field(default_factory=list)
    max_choices: Optional[int] = None

    # Behavior flags
    needs_research: bool = False
    randomize: bool = False

    # Optional metadata for Kantar-style exports
    variable: Optional[str] = None
    variable_main: Optional[str] = None
    label: Optional[str] = None
    study: Optional[str] = None
    reason_of_inclusion: Optional[str] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    attribute_1: Optional[str] = None
    attribute_2: Optional[str] = None


class Survey(BaseModel):
    id: str
    title: str
    description: str
    questions: List[Question] = Field(default_factory=list)


# =========================
# Targeting / personas
# =========================

class Group(BaseModel):
    id: str
    name: str
    quota_n: int = 100

    # Flexible specs (demographic, psychographic, behavioral)
    demo_spec: Dict[str, Any] = Field(default_factory=dict)
    psycho_spec: Dict[str, Any] = Field(default_factory=dict)
    behavior_spec: Dict[str, Any] = Field(default_factory=dict)

    rationale: str = ""
    source_notes: List[str] = Field(default_factory=list)


class GroupSet(BaseModel):
    id: str
    name: str
    description: str = ""
    groups: List[Group]


class Persona(BaseModel):
    id: str
    group_id: str
    group_name: str

    age: int
    gender: str
    region: str

    traits: Dict[str, float] = Field(default_factory=dict)
    bio: str = ""


# =========================
# Run configuration
# =========================

class RunConfig(BaseModel):
    respondents_per_group: int = 100
    heterogeneity: float = 0.35
    randomness_temperature: float = 0.9

    web_enabled: bool = True
    web_budget_per_question: int = 3
    max_concurrency: int = 8

    seed: int = 42


# =========================
# Responses
# =========================

class ResponseRecord(BaseModel):
    """
    One row per (persona, question) answer.
    We explicitly DO NOT include the legacy `confidence` field anymore.
    For web-research questions, we keep `evidence_strength` (optional).
    """

    # Identification
    respondent_id: str
    group_id: str
    group_name: str

    # Question & answer
    question_id: str
    question_text: str

    # For single/likert answers
    answer_code: Optional[str] = None
    answer_label: Optional[str] = None

    # For multi-select answers (codes of chosen options)
    answers_multi: Optional[List[str]] = None
    is_multi: bool = False

    # For open / research answers
    free_text: Optional[str] = None
    sources_json: Optional[str] = None  # serialized list of URLs (if any)

    # New, clearer probabilities
    chosen_prob: Optional[float] = None  # probability of the option actually chosen
    top_prob: Optional[float] = None     # decisiveness: highest option probability among all options
    top_answer_code: Optional[str] = None
    top_answer_label: Optional[str] = None

    # Research-only (if you want to keep a scalar summary)
    evidence_strength: Optional[float] = None  # e.g., based on number/quality of sources

    # Misc
    time_ms: Optional[int] = None
    weight: float = 1.0

    # Allow older saved rows that might still contain "confidence" or other legacy fields
    model_config = ConfigDict(extra="allow")
