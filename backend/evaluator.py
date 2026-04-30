"""
evaluator.py
Quantitative evaluation using BLEU, ROUGE, and a custom scoring rubric.
Used for both automated benchmarking and per-response scoring.
"""

import json
import re
from typing import Optional

import nltk
from loguru import logger
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

# Download required NLTK data (only first time)
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

_rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
_smooth = SmoothingFunction().method1


def compute_bleu(reference: str, hypothesis: str) -> float:
    """Compute BLEU score using sacrebleu (avoids NLTK Fraction bug on Python 3.12+)."""
    try:
        import sacrebleu
        result = sacrebleu.sentence_bleu(hypothesis, [reference])
        return round(result.score / 100, 4)  # sacrebleu returns 0-100, normalize to 0-1
    except Exception:
        return 0.0


def compute_rouge(reference: str, hypothesis: str) -> dict:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L scores."""
    scores = _rouge.score(reference, hypothesis)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }


def parse_llm_evaluation(raw_text: str) -> dict:
    """
    Parse JSON evaluation from LLM response.
    Handles partial JSON or text fallback.
    """
    try:
        # Try to extract JSON block
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            return json.loads(match.group())
    except (json.JSONDecodeError, AttributeError):
        pass

    # Fallback: extract score if JSON fails
    score_match = re.search(r"score[\":\s]+(\d+)", raw_text, re.IGNORECASE)
    score = int(score_match.group(1)) if score_match else 5

    return {
        "score": score,
        "grade": _score_to_grade(score),
        "strengths": [],
        "weaknesses": [],
        "missing_concepts": [],
        "improved_answer_hint": "",
        "overall_feedback": raw_text[:300],
    }


def _score_to_grade(score: int) -> str:
    if score >= 8:
        return "excellent"
    elif score >= 6:
        return "good"
    elif score >= 4:
        return "average"
    return "poor"


def evaluate_answer(
    question: str,
    candidate_answer: str,
    reference_answer: Optional[str] = None,
    llm_eval_json: Optional[dict] = None,
) -> dict:
    """
    Combine quantitative metrics with LLM-provided scores.

    Args:
        question: The interview question
        candidate_answer: What the candidate said
        reference_answer: Gold-standard answer (from dataset)
        llm_eval_json: Parsed JSON from LLM evaluator

    Returns:
        Complete evaluation dict with all metrics.
    """
    result = {
        "question": question,
        "candidate_answer": candidate_answer,
    }

    # Quantitative metrics (when reference available)
    if reference_answer:
        result["bleu"] = compute_bleu(reference_answer, candidate_answer)
        result["rouge"] = compute_rouge(reference_answer, candidate_answer)
        result["answer_length_ratio"] = round(
            len(candidate_answer.split()) / max(len(reference_answer.split()), 1), 2
        )
    else:
        result["bleu"] = None
        result["rouge"] = None

    # LLM-provided qualitative assessment
    if llm_eval_json:
        result["llm_score"] = llm_eval_json.get("score", 0)
        result["grade"] = llm_eval_json.get("grade", "unknown")
        result["strengths"] = llm_eval_json.get("strengths", [])
        result["weaknesses"] = llm_eval_json.get("weaknesses", [])
        result["missing_concepts"] = llm_eval_json.get("missing_concepts", [])
        result["feedback"] = llm_eval_json.get("overall_feedback", "")
        result["improved_answer_hint"] = llm_eval_json.get("improved_answer_hint", "")

    # Composite score (weighted average)
    if reference_answer and llm_eval_json:
        bleu_norm = result["bleu"] * 10  # scale to 0-10
        rouge_norm = result["rouge"]["rougeL"] * 10
        llm_score = result["llm_score"]
        # Weights: LLM score most important (60%), ROUGE (25%), BLEU (15%)
        result["composite_score"] = round(
            0.60 * llm_score + 0.25 * rouge_norm + 0.15 * bleu_norm, 2
        )
    elif llm_eval_json:
        result["composite_score"] = float(llm_eval_json.get("score", 0))

    return result


def detect_hallucination_indicators(response: str) -> dict:
    """
    Simple heuristic checks for potential hallucination markers.
    Used in qualitative/error analysis.
    """
    indicators = []
    confidence = "low"

    # Check for vague certainty language
    vague_patterns = [
        r"\bI think\b", r"\bprobably\b", r"\bmight be\b",
        r"\bI believe\b", r"\bnot sure but\b",
    ]
    false_certainty_patterns = [
        r"\bDefinitely\b", r"\bAlways\b", r"\bNever\b",
        r"\bExactly\b", r"\bPrecisely\b",
    ]

    import re
    vague_matches = sum(
        1 for p in vague_patterns if re.search(p, response, re.IGNORECASE)
    )
    certainty_matches = sum(
        1 for p in false_certainty_patterns if re.search(p, response, re.IGNORECASE)
    )

    if vague_matches >= 2:
        indicators.append("Multiple uncertainty markers – model may be guessing")

    if certainty_matches >= 3:
        indicators.append(
            "Overconfident language – check factual claims carefully"
        )

    word_count = len(response.split())
    if word_count < 30:
        indicators.append("Very short response – may be incomplete or evasive")

    if word_count > 800:
        indicators.append("Very long response – check for padding or repetition")

    if not indicators:
        confidence = "high"
    elif len(indicators) == 1:
        confidence = "medium"

    return {
        "hallucination_risk": "low" if not indicators else "medium" if len(indicators) < 2 else "high",
        "confidence": confidence,
        "indicators": indicators,
    }