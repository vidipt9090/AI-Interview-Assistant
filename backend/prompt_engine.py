"""
prompt_engine.py
All prompt templates and engineering logic for the interview assistant.
Demonstrates: zero-shot, few-shot, chain-of-thought, and role-based prompting.
"""

from enum import Enum
from typing import Optional


class PromptMode(str, Enum):
    QUESTION_GENERATION = "question_generation"
    ANSWER_EVALUATION = "answer_evaluation"
    FEEDBACK_GENERATION = "feedback_generation"
    FOLLOW_UP = "follow_up"
    HINT = "hint"


SYSTEM_PROMPT = """You are an expert AI interview coach with 15+ years of experience \
conducting technical and behavioral interviews at top tech companies. You help candidates \
prepare by generating relevant questions, evaluating their answers, and providing \
actionable, specific feedback. Be direct, constructive, and encouraging."""


ROLE_CONTEXTS = {
    "software engineer": "Focus on data structures, algorithms, system design, OOP, and coding practices.",
    "data scientist": "Focus on ML theory, statistics, data preprocessing, model evaluation, and Python/R.",
    "product manager": "Focus on product strategy, metrics, prioritization, stakeholder management, and case studies.",
    "machine learning engineer": "Focus on ML systems design, MLOps, model deployment, training infrastructure.",
    "frontend engineer": "Focus on HTML/CSS/JS, React/Vue, performance optimization, accessibility, browser APIs.",
    "backend engineer": "Focus on APIs, databases, distributed systems, caching, security, and scalability.",
    "devops engineer": "Focus on CI/CD, containerization, cloud infrastructure, monitoring, and IaC.",
    "data engineer": "Focus on pipelines, ETL/ELT, data warehousing, Spark, Airflow, and data modeling.",
}


def build_question_generation_prompt(
    role: str,
    difficulty: str = "intermediate",
    topic: Optional[str] = None,
    previous_questions: Optional[list] = None,
) -> str:
    """Zero-shot + context injection prompt for question generation."""
    role_ctx = ROLE_CONTEXTS.get(role.lower(), "Focus on relevant technical and behavioral skills.")
    topic_str = f" specifically about {topic}" if topic else ""
    avoid_str = ""
    if previous_questions:
        avoid_str = f"\n\nDo NOT repeat these already-asked questions:\n" + "\n".join(
            f"- {q}" for q in previous_questions[-5:]
        )

    return f"""Generate a single {difficulty}-level interview question for a {role} candidate{topic_str}.

Role context: {role_ctx}
{avoid_str}

Requirements:
- The question should be specific and thought-provoking
- It should reveal depth of understanding, not just memorized facts
- For technical roles, it should have a concrete, verifiable answer
- Output ONLY the question, nothing else."""


def build_evaluation_prompt(
    role: str,
    question: str,
    answer: str,
    use_cot: bool = True,
) -> str:
    """Chain-of-thought evaluation prompt."""
    cot_instruction = (
        "\n\nThink step by step:\n"
        "1. What is the ideal answer to this question?\n"
        "2. What did the candidate get right?\n"
        "3. What key points are missing or incorrect?\n"
        "4. What score does this deserve (1-10)?\n"
        "5. Formulate your feedback.\n"
        if use_cot else ""
    )

    return f"""You are evaluating a {role} interview answer.

**Question:** {question}

**Candidate's Answer:** {answer}
{cot_instruction}
Provide your evaluation in this exact JSON format:
{{
  "score": <1-10>,
  "grade": <"excellent"|"good"|"average"|"poor">,
  "strengths": ["point1", "point2"],
  "weaknesses": ["point1", "point2"],
  "missing_concepts": ["concept1", "concept2"],
  "improved_answer_hint": "What a stronger answer would include...",
  "overall_feedback": "2-3 sentence summary"
}}"""


def build_feedback_prompt(
    role: str,
    question: str,
    answer: str,
    score: int,
    previous_feedback: Optional[str] = None,
) -> str:
    """Few-shot feedback prompt with example."""
    few_shot_example = """
EXAMPLE:
Role: software engineer
Question: What is a pointer?
Answer: A pointer holds an address.
Score: 3

Feedback:
Your answer captures the basic definition but falls short of what's expected at the interview level.

**What you got right:** A pointer does store a memory address—that's correct.

**What's missing:**
- Why pointers matter (dynamic memory allocation, passing by reference, data structures)
- Pointer arithmetic (how incrementing works based on type size)
- Common pitfalls: dangling pointers, null pointer dereferences, memory leaks
- Real-world use: linked lists, trees, function pointers, C++ references

**Suggested improvement:** "A pointer is a variable that stores the memory address of another variable. Pointers enable dynamic memory allocation (malloc/new), allow efficient passing of large data structures without copying, and are fundamental to building linked data structures like linked lists and trees. Key risks include dangling pointers (pointing to freed memory) and null pointer dereferences."
---END EXAMPLE---
"""

    improvement_prefix = ""
    if previous_feedback:
        improvement_prefix = f"\nThis candidate previously received: '{previous_feedback[:100]}...'. Build on that feedback.\n"

    return f"""{few_shot_example}
Now provide feedback for:
Role: {role}
Question: {question}
Answer: {answer}
Score: {score}/10
{improvement_prefix}
Structure your feedback with:
1. Brief acknowledgment of what's correct
2. **What's missing** (specific technical gaps)
3. **Suggested improvement** (show what a better answer looks like)
4. One encouraging closing line."""


def build_follow_up_prompt(role: str, question: str, answer: str) -> str:
    """Generate a natural follow-up question based on the answer."""
    return f"""A {role} candidate answered an interview question. Generate ONE natural follow-up question that probes deeper based on their specific answer.

Original question: {question}
Their answer: {answer}

Generate a follow-up that:
- Builds directly on something they mentioned
- Tests depth of understanding
- Is conversational and natural
- Is a single question only (no preamble)"""


def build_hint_prompt(role: str, question: str) -> str:
    """Provide a hint without giving away the full answer."""
    return f"""A {role} candidate is stuck on this interview question: {question}

Provide a helpful hint that:
- Points them in the right direction WITHOUT giving the answer
- Mentions 1-2 key concepts or areas to think about
- Is encouraging and supportive
- Is 2-3 sentences maximum"""


def get_system_prompt() -> str:
    return SYSTEM_PROMPT


def get_all_roles() -> list[str]:
    return list(ROLE_CONTEXTS.keys())
