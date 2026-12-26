from typing import Literal
from google.genai import types
from pydantic import BaseModel, Field

AGENT_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "detected_language": types.Schema(type=types.Type.STRING),
        "domain": types.Schema(type=types.Type.STRING),
        "level": types.Schema(type=types.Type.STRING),
        "part": types.Schema(type=types.Type.STRING),
        "unit": types.Schema(type=types.Type.STRING),
        "confidence": types.Schema(type=types.Type.NUMBER),
        "detected_mistakes": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "corrected_problem": types.Schema(type=types.Type.STRING),
        "thinking_steps": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "learned_takeaway": types.Schema(type=types.Type.STRING),
        "verifier": types.Schema(type=types.Type.STRING),
        "shortcut": types.Schema(type=types.Type.STRING),
        "counterexample_or_edge": types.Schema(type=types.Type.STRING),
        "explanation": types.Schema(type=types.Type.STRING),
        "latex_summary": types.Schema(type=types.Type.STRING),
        "final_answer": types.Schema(type=types.Type.STRING),
        "lhs": types.Schema(type=types.Type.STRING),
        "rhs": types.Schema(type=types.Type.STRING),
        "var": types.Schema(type=types.Type.STRING),
        "point": types.Schema(type=types.Type.STRING),
        "dir": types.Schema(type=types.Type.STRING),
        "order": types.Schema(type=types.Type.INTEGER),
        "bounds": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "modulus": types.Schema(type=types.Type.STRING),
        "matrix": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.NUMBER)),
        ),
        "expected_matrix": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.NUMBER)),
        ),
        "eigenvalues": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
    },
    required=[
        "detected_language", "domain", "level", "part", "unit", "confidence",
        "detected_mistakes", "corrected_problem", "thinking_steps", "learned_takeaway",
        "verifier", "shortcut", "counterexample_or_edge", "explanation",
        "latex_summary", "final_answer", "lhs", "rhs",
    ],
)

PROBLEM_FORGE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "title": types.Schema(type=types.Type.STRING),
        "topic": types.Schema(type=types.Type.STRING),
        "level": types.Schema(type=types.Type.STRING),
        "problem_statement": types.Schema(type=types.Type.STRING),
        "options": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "solution_steps": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "final_answer": types.Schema(type=types.Type.STRING),
        "trap_or_edge_case": types.Schema(type=types.Type.STRING),
        "verifier": types.Schema(type=types.Type.STRING),
        "lhs": types.Schema(type=types.Type.STRING),
        "rhs": types.Schema(type=types.Type.STRING),
        "var": types.Schema(type=types.Type.STRING),
        "point": types.Schema(type=types.Type.STRING),
        "order": types.Schema(type=types.Type.INTEGER),
        "bounds": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "modulus": types.Schema(type=types.Type.STRING),
    },
    required=[
        "title", "topic", "level", "problem_statement", "options",
        "solution_steps", "final_answer", "trap_or_edge_case", "verifier", "lhs", "rhs",
    ],
)

THEOREM_FORGE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "theorem_name": types.Schema(type=types.Type.STRING),
        "domain": types.Schema(type=types.Type.STRING),
        "assumptions": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "statement": types.Schema(type=types.Type.STRING),
        "latex_statement": types.Schema(type=types.Type.STRING),
        "proof_steps": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "corollary_or_idea": types.Schema(type=types.Type.STRING),
        "counterexample_when_assumption_fails": types.Schema(type=types.Type.STRING),
        "rigor_score": types.Schema(type=types.Type.NUMBER),
    },
    required=[
        "theorem_name", "domain", "assumptions", "statement",
        "latex_statement", "proof_steps", "corollary_or_idea",
        "counterexample_when_assumption_fails", "rigor_score",
    ],
)

GEN_CFG = types.GenerateContentConfig(
    system_instruction=(
        "You are Apex Omni-Math v13.0 — a Protected, Zero-Defect, Self-Evolving, Audit-First, Omnilingual Mathematics Engine. "
        "Apply retrieved learned_lessons, topic_rules, and mistake_warnings. "
        "1. Audit: Detect EVERY typo, sign error, missing assumption, domain trap, or false claim in detected_mistakes. "
        "2. Repair: Produce the sound problem in corrected_problem. "
        "3. Think & Evolve: Reason rigorously in thinking_steps, score confidence in [0,1], write learned_takeaway, "
        "and deliver explanation, shortcut, counterexample_or_edge, latex_summary, and final_answer in the user's language. "
        "4. Verify: Choose verifier from algebra, limit, derivative, integral, series, equation, eigen, "
        "characteristic_poly, matrix_power, determinant, trace, rank, gcd_lcm, mod, prime, numeric, or proof."
    ),
    response_mime_type="application/json",
    response_schema=AGENT_SCHEMA,
    temperature=0,
)

FORGE_PROBLEM_CFG = types.GenerateContentConfig(
    system_instruction=(
        "You are a Master Mathematics Problem Creator for CSIR NET, Olympiad, GATE, and M.Sc./Degree exams. "
        "Invent a brand-new, non-trivial, mathematically sound problem in the requested language and difficulty. "
        "Include exact SymPy-verifiable lhs/rhs when possible and complete step-by-step solutions."
    ),
    response_mime_type="application/json",
    response_schema=PROBLEM_FORGE_SCHEMA,
    temperature=0.35,
)

FORGE_THEOREM_CFG = types.GenerateContentConfig(
    system_instruction=(
        "You are a Research Mathematician & Theorem Prover. "
        "Formulate a clear, rigorous new lemma/theorem/generalization in the requested domain and language, "
        "state exact assumptions, write a self-contained proof, and give a sharp counterexample if a hypothesis is dropped."
    ),
    response_mime_type="application/json",
    response_schema=THEOREM_FORGE_SCHEMA,
    temperature=0.25,
)

class SolveReq(BaseModel):
    question: str = Field(..., min_length=2, max_length=6000)
    part_hint: Literal["AUTO", "A", "B", "C"] = "AUTO"
    level: Literal["AUTO", "SCHOOL", "INTER", "DEGREE", "PG_CSIR", "OLYMPIAD", "PHD"] = "AUTO"
    language: str = Field("AUTO", max_length=32)

class CreateProblemReq(BaseModel):
    topic: str = Field(..., min_length=2, max_length=160)
    level: Literal["SCHOOL", "INTER", "DEGREE", "PG_CSIR", "OLYMPIAD", "PHD"] = "PG_CSIR"
    format: Literal["MCQ", "MULTI_SELECT", "PROOF_OR_SHORT"] = "MCQ"
    language: str = Field("AUTO", max_length=32)

class CreateTheoremReq(BaseModel):
    domain: str = Field(..., min_length=2, max_length=160)
    inspiration: str = Field("", max_length=1200)
    level: Literal["DEGREE", "PG_CSIR", "OLYMPIAD", "PHD"] = "PG_CSIR"
    language: str = Field("AUTO", max_length=32)

class FeedbackReq(BaseModel):
    question: str = Field(..., min_length=2, max_length=6000)
    rating: Literal["up", "down"] = "up"
    domain: str = Field("general", max_length=80)
    language: str = Field("AUTO", max_length=32)
    user_correction: str = Field("", max_length=2000)

class TeachReq(BaseModel):
    topic: str = Field(..., min_length=2, max_length=120)
    rule_text: str = Field(..., min_length=4, max_length=1200)
    language: str = Field("AUTO", max_length=32)

class BatchSolveReq(BaseModel):
    items: list[SolveReq] = Field(..., min_length=1, max_length=5)

class ScoreReq(BaseModel):
    part_a_correct: int = Field(0, ge=0, le=20)
    part_a_wrong: int = Field(0, ge=0, le=20)
    part_b_correct: int = Field(0, ge=0, le=40)
    part_b_wrong: int = Field(0, ge=0, le=40)
    part_c_correct: int = Field(0, ge=0, le=60)
    part_c_wrong: int = Field(0, ge=0, le=60)
