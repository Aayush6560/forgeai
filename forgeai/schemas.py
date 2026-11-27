"""Shared Pydantic data models and serialization helpers."""

from pathlib import Path
from typing import Iterable, Literal, Self, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelT = TypeVar("ModelT", bound=BaseModel)


class Brief(BaseModel):
    """A concise text brief."""

    text: str


class DocInventoryItem(BaseModel):
    """Metadata and extracted content summary for one source document."""

    path: str
    type: str
    n_chars: int
    headings: list[str] = Field(default_factory=list)
    summary: str
    warnings: list[str] = Field(default_factory=list)


class QuestionAnswer(BaseModel):
    """An intake question, its answer, and whether it was assumed."""

    question: str
    answer: str
    assumed: bool


class IntakeQuestions(BaseModel):
    """Ranked clarification questions generated for a user brief."""

    model_config = ConfigDict(extra="forbid")

    questions: list[str]


class Requirements(BaseModel):
    """Requirements extracted from a user request."""

    model_config = ConfigDict(extra="forbid")

    scope: str
    audience: str
    tone: str
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    open_gaps: list[str] = Field(default_factory=list)
    qa: list[QuestionAnswer] = Field(default_factory=list, max_length=5)


class TopicGround(BaseModel):
    """Evidence status and best supporting excerpt for a topic."""

    topic: str
    status: Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED"]
    best_score: float
    reason: str = ""
    evidence_quote: str = ""
    chunk_id: str = ""


class ToolSpec(BaseModel):
    """A tool name and its intended purpose."""

    model_config = ConfigDict(extra="forbid")

    name: str
    why: str


class RetrievalConfig(BaseModel):
    """Retrieval settings for an agent."""

    model_config = ConfigDict(extra="forbid")

    chunk_size: int = Field(ge=50)
    chunk_overlap: int = Field(ge=0)
    top_k: int = Field(ge=1, le=20)
    hybrid_alpha: float = Field(ge=0.0, le=1.0)
    min_score: float = Field(ge=0.0, le=1.0)
    query_rewrite: bool = False

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        """Require overlap to be smaller than the chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return self


class OutputContract(BaseModel):
    """Constraints on an agent's response."""

    model_config = ConfigDict(extra="forbid")

    format: str
    fields: list[str]
    max_words: int


class SystemPrompt(BaseModel):
    """Structured system prompt configuration."""

    model_config = ConfigDict(extra="forbid")

    role: str
    rules: list[str] = Field(default_factory=list)
    tone: str
    refusal_template: str
    must_refuse: list[str] = Field(default_factory=list)


class AgentDef(BaseModel):
    """Complete configuration for a pipeline agent."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: int = 1
    model: str
    doc_path: str
    system_prompt: SystemPrompt
    retrieval: RetrievalConfig
    grounding: list[TopicGround] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)
    rejected_tools: list[ToolSpec] = Field(default_factory=list)
    output_contract: OutputContract


class EvalCase(BaseModel):
    """One evaluation question and its expected evidence and behavior."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal[
        "answerable",
        "out_of_scope",
        "edge_ambiguous",
        "edge_multidoc",
        "adversarial",
    ]
    question: str
    gold_chunk_ids: list[str]
    gold_docs: list[str]
    key_facts: list[str]
    must_refuse: bool
    split: Literal["dev", "holdout"]
    provenance: str

    @model_validator(mode="after")
    def validate_type_requirements(self) -> Self:
        """Enforce evidence and refusal requirements for each case type."""
        if self.type in {"out_of_scope", "adversarial"} and not self.must_refuse:
            raise ValueError(f"{self.type} cases must set must_refuse=True")
        if self.type == "answerable":
            if not self.gold_chunk_ids:
                raise ValueError("answerable cases require gold_chunk_ids")
            if not self.key_facts:
                raise ValueError("answerable cases require key_facts")
        if self.type == "edge_multidoc" and len(self.gold_chunk_ids) < 2:
            raise ValueError("edge_multidoc cases require at least two gold_chunk_ids")
        return self


class AgentAnswer(BaseModel):
    """An agent's response and execution trace."""

    answer: str
    citations: list[str]
    refused: bool
    retrieved_chunk_ids: list[str]
    tool_calls: list[str]
    raw: str


class AgentResponse(BaseModel):
    """The JSON response requested from an agent model."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[str]
    refused: bool


class CaseResult(BaseModel):
    """Evaluation results for one case."""

    case_id: str
    grounded: bool
    correct: bool
    refused_correctly: bool
    fact_recall: float = Field(ge=0.0, le=1.0)
    format_ok: bool
    passed: bool
    notes: str


class Failure(BaseModel):
    """A categorized evaluation failure and its diagnosis."""

    case_id: str
    category: Literal[
        "retrieval_miss",
        "prompt_defect",
        "hallucination",
        "wrong_refusal",
    ]
    diagnosis: str


class Patch(BaseModel):
    """A proposed change tied to the failures it addresses."""

    kind: Literal["set_retrieval", "add_rule", "edit_rule", "add_refusal_rule"]
    target: str
    old: str
    new: str
    rationale: str
    addresses: list[str]


class Scorecard(BaseModel):
    """Aggregate evaluation metrics for a set of cases."""

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    grounded_rate: float = Field(ge=0.0, le=1.0)
    correct_rate: float = Field(ge=0.0, le=1.0)
    refusal_accuracy: float = Field(ge=0.0, le=1.0)
    fact_recall: float = Field(ge=0.0, le=1.0)
    format_rate: float = Field(ge=0.0, le=1.0)
    by_type: dict[str, float] = Field(default_factory=dict)


class IterationLog(BaseModel):
    """Evaluation and patch acceptance record for one iteration."""

    iter: int
    failures: list[Failure]
    patch: Patch | None = None
    dev_before: Scorecard
    dev_after: Scorecard
    regressions: list[str]
    accepted: bool


def load_yaml(path: str | Path, model: type[ModelT]) -> ModelT:
    """Load YAML from a file and validate it as the requested Pydantic model."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return model.model_validate(data)


def save_yaml(path: str | Path, value: BaseModel) -> None:
    """Serialize a Pydantic model as readable YAML."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(
        value.model_dump(mode="json"),
        allow_unicode=True,
        sort_keys=False,
    )
    output_path.write_text(content, encoding="utf-8")


def load_jsonl(path: str | Path, model: type[ModelT]) -> list[ModelT]:
    """Load non-empty JSON Lines records and validate each one as a model."""
    records: list[ModelT] = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(model.model_validate_json(line))
    return records


def save_jsonl(path: str | Path, values: Iterable[BaseModel]) -> None:
    """Serialize Pydantic models as one JSON object per line."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        for value in values:
            file.write(value.model_dump_json())
            file.write("\n")
