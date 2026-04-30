"""
main.py
FastAPI backend for the AI Interview Assistant.
Endpoints: question generation, answer evaluation, feedback, session management.
"""

import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel
from sqlalchemy.orm import Session

load_dotenv()

from backend.database import (
    create_session,
    create_tables,
    get_db,
    get_session_history,
    log_token_usage,
    save_qa,
)
from backend.evaluator import (
    detect_hallucination_indicators,
    evaluate_answer,
    parse_llm_evaluation,
)
from backend.llm_router import ModelMode, generate, get_usage_summary
from backend.prompt_engine import (
    build_evaluation_prompt,
    build_feedback_prompt,
    build_follow_up_prompt,
    build_hint_prompt,
    build_question_generation_prompt,
    get_all_roles,
    get_system_prompt,
)

# Create DB tables on startup
create_tables()

app = FastAPI(
    title="AI Interview Assistant API",
    description="LLM-powered interview preparation with fine-tuning and evaluation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class StartSessionRequest(BaseModel):
    role: str
    difficulty: str = "intermediate"


class GenerateQuestionRequest(BaseModel):
    session_id: str
    role: str
    difficulty: str = "intermediate"
    topic: Optional[str] = None
    mode: ModelMode = ModelMode.PROMPT_ENGINEERED


class EvaluateAnswerRequest(BaseModel):
    session_id: str
    question: str
    answer: str
    role: str
    reference_answer: Optional[str] = None
    mode: ModelMode = ModelMode.PROMPT_ENGINEERED


class FeedbackRequest(BaseModel):
    session_id: str
    question: str
    answer: str
    role: str
    score: int
    mode: ModelMode = ModelMode.PROMPT_ENGINEERED


class HintRequest(BaseModel):
    question: str
    role: str


class FollowUpRequest(BaseModel):
    question: str
    answer: str
    role: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "service": "AI Interview Assistant"}


@app.get("/roles")
def list_roles():
    return {"roles": get_all_roles()}


@app.post("/session/start")
def start_session(req: StartSessionRequest, db: Session = Depends(get_db)):
    session_id = str(uuid.uuid4())[:8]
    create_session(db, session_id, req.role, req.difficulty)
    return {"session_id": session_id, "role": req.role, "difficulty": req.difficulty}


@app.post("/question/generate")
def generate_question(req: GenerateQuestionRequest, db: Session = Depends(get_db)):
    # Get previously asked questions to avoid repeats
    history = get_session_history(db, req.session_id)
    prev_questions = [h.question for h in history]

    prompt = build_question_generation_prompt(
        role=req.role,
        difficulty=req.difficulty,
        topic=req.topic,
        previous_questions=prev_questions,
    )

    try:
        result = generate(
            system_prompt=get_system_prompt(),
            user_message=prompt,
            mode=req.mode,
            max_tokens=300,
        )
        log_token_usage(db, req.session_id, result["usage"], endpoint="generate_question")
        return {
            "question": result["response"].strip(),
            "mode": result["mode"],
            "usage": result["usage"],
        }
    except Exception as e:
        logger.error(f"Question generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/answer/evaluate")
def evaluate_answer_endpoint(req: EvaluateAnswerRequest, db: Session = Depends(get_db)):
    eval_prompt = build_evaluation_prompt(
        role=req.role,
        question=req.question,
        answer=req.answer,
        use_cot=True,
    )

    try:
        result = generate(
            system_prompt=get_system_prompt(),
            user_message=eval_prompt,
            mode=req.mode,
            max_tokens=600,
        )

        log_token_usage(db, req.session_id, result["usage"], endpoint="evaluate_answer")

        llm_eval = parse_llm_evaluation(result["response"])
        full_eval = evaluate_answer(
            question=req.question,
            candidate_answer=req.answer,
            reference_answer=req.reference_answer,
            llm_eval_json=llm_eval,
        )

        hallucination = detect_hallucination_indicators(req.answer)

        save_qa(db, req.session_id, req.question, req.answer, full_eval, req.mode.value)

        return {
            "evaluation": full_eval,
            "hallucination_check": hallucination,
            "usage": result["usage"],
        }

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback/generate")
def generate_feedback(req: FeedbackRequest, db: Session = Depends(get_db)):
    feedback_prompt = build_feedback_prompt(
        role=req.role,
        question=req.question,
        answer=req.answer,
        score=req.score,
    )

    try:
        result = generate(
            system_prompt=get_system_prompt(),
            user_message=feedback_prompt,
            mode=req.mode,
            max_tokens=800,
        )
        log_token_usage(db, req.session_id, result["usage"], endpoint="generate_feedback")
        return {"feedback": result["response"], "usage": result["usage"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/question/hint")
def get_hint(req: HintRequest):
    hint_prompt = build_hint_prompt(req.role, req.question)
    result = generate(
        system_prompt=get_system_prompt(),
        user_message=hint_prompt,
        mode=ModelMode.PROMPT_ENGINEERED,
        max_tokens=150,
    )
    return {"hint": result["response"]}


@app.post("/question/followup")
def get_followup(req: FollowUpRequest):
    followup_prompt = build_follow_up_prompt(req.role, req.question, req.answer)
    result = generate(
        system_prompt=get_system_prompt(),
        user_message=followup_prompt,
        mode=ModelMode.PROMPT_ENGINEERED,
        max_tokens=150,
    )
    return {"follow_up_question": result["response"]}


@app.get("/session/{session_id}/history")
def get_history(session_id: str, db: Session = Depends(get_db)):
    history = get_session_history(db, session_id)
    return {
        "session_id": session_id,
        "total_questions": len(history),
        "questions": [
            {
                "question": h.question,
                "answer": h.answer,
                "score": h.score,
                "grade": h.grade,
                "feedback": h.feedback,
                "bleu": h.bleu_score,
                "rouge_l": h.rouge_l,
            }
            for h in history
        ],
    }


@app.get("/usage/summary")
def usage_summary():
    return get_usage_summary()
