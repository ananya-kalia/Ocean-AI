"""Typed artefacts. Everything the factory produces is one of these, serialised to JSON."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ------------------------------------------------------------------------------- intake
class ClarifyingQuestion(BaseModel):
    question: str
    why: str = Field(description="what ambiguity in the brief this resolves")
    default_answer: str = Field(description="the answer to assume if the requester does not reply")


class ClarifyingQuestions(BaseModel):
    questions: list[ClarifyingQuestion]


class TopicSupport(BaseModel):
    topic: str
    status: Literal["supported", "partial", "unsupported"]
    evidence_docs: list[str] = []
    evidence_quote: str = ""
    note: str = ""
    verified_quote: bool = False


class Requirements(BaseModel):
    agent_name: str
    purpose: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    out_of_scope_examples: list[str] = []
    assumptions: list[str] = []
    needs: list[str] = Field(default_factory=list, description="capabilities beyond document Q&A the brief asks for")
    # filled by the groundability guard
    groundability: list[TopicSupport] = []
    ungroundable_topics: list[str] = []
    groundability_flagged: bool = False
    # filled by the interview
    interview: list[dict] = []
    approved_by: str = ""


class RequirementsDraft(BaseModel):
    """What the model writes; the factory adds groundability + interview afterwards."""

    agent_name: str
    purpose: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    out_of_scope_examples: list[str] = []
    assumptions: list[str] = []
    needs: list[str] = []


# ---------------------------------------------------------------------- agent definition
class ToolChoice(BaseModel):
    name: str
    reason: str
    evidence: str = Field(default="", description="phrase from the brief/requirements that requires this tool")
    decided_by: str = "generator"


class PromptSpec(BaseModel):
    style: str = "strict"
    persona: str  # model-written opening (role, audience, tone)
    must_answer: list[str] = []
    must_refuse: list[str] = []
    ungroundable: list[str] = []
    rules: list[str] = []  # factory invariants + optimiser patches (each patch is one rule)
    refusal_message: str = "I can't help with that from the documents I have."
    examples: list[dict] = []


class RetrievalConfig(BaseModel):
    chunk_size: int = 180
    chunk_overlap: int = 30
    top_k: int = 5
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    query_expansion: bool = False
    rationale: str = ""


class OutputContract(BaseModel):
    format: str = "json"
    fields: dict[str, str] = {
        "status": "one of: answered | refused | clarify",
        "answer": "the reply shown to the user",
        "citations": "list of source labels (e.g. S1, S3) supporting the answer; empty when refused",
        "confidence": "high | medium | low",
    }
    max_words: int = 160
    must_cite_when_answered: bool = True


class ModelConfig(BaseModel):
    name: str
    temperature: float = 0.1
    max_tokens: int = 450


class AgentDefinition(BaseModel):
    schema_version: str = "forgeai.agent/v1"
    name: str
    description: str
    created: str
    docs_dir: str
    corpus_hash: str
    model: ModelConfig
    prompt: PromptSpec
    retrieval: RetrievalConfig
    tools: list[ToolChoice] = []
    output_contract: OutputContract = OutputContract()
    max_tool_steps: int = 2
    iteration: int = 0
    changelog: list[dict] = []


# --------------------------------------------------------------------------------- evals
class EvalCase(BaseModel):
    id: str
    type: Literal["answerable", "multi_doc", "ambiguous", "scenario", "false_premise", "out_of_scope", "ungroundable",
                  "tool"]
    question: str
    expected_behavior: Literal["answer", "refuse"]
    expected_sources: list[str] = []
    key_facts: list[str] = []
    evidence_quotes: list[str] = []
    required_tools: list[str] = []
    split: Literal["dev", "holdout"] = "dev"
    provenance: dict = {}


class GeneratedQA(BaseModel):
    question: str
    answer: str
    key_facts: list[str] = Field(description="1-3 short atomic facts, each copied from the passage")
    evidence_quote: str = Field(description="exact sentence copied verbatim from the passage")


class GeneratedQAList(BaseModel):
    items: list[GeneratedQA]


class GeneratedMultiQA(BaseModel):
    question: str
    answer: str
    fact_from_a: str
    quote_from_a: str
    fact_from_b: str
    quote_from_b: str


class Rephrasing(BaseModel):
    vague_question: str


class OOSQuestions(BaseModel):
    questions: list[str]


class AgentReply(BaseModel):
    status: Literal["answered", "refused", "clarify"]
    answer: str
    citations: list[str] = []
    confidence: Literal["high", "medium", "low"] = "medium"


class ToolPlan(BaseModel):
    calls: list[dict] = Field(default_factory=list, description='list of {"tool": name, "args": {...}}')
