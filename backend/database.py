"""
database.py
SQLite-based session and result storage using SQLAlchemy.
"""

import json
import os
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./interview_assistant.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass


class InterviewSession(Base):
    __tablename__ = "interview_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, unique=True, index=True)
    role = Column(String)
    difficulty = Column(String, default="intermediate")
    created_at = Column(DateTime, default=datetime.utcnow)
    total_questions = Column(Integer, default=0)
    avg_score = Column(Float, default=0.0)


class QuestionAnswer(Base):
    __tablename__ = "question_answers"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, index=True)
    question = Column(Text)
    answer = Column(Text)
    score = Column(Float, default=0.0)
    grade = Column(String, default="")
    feedback = Column(Text, default="")
    bleu_score = Column(Float, nullable=True)
    rouge_l = Column(Float, nullable=True)
    composite_score = Column(Float, nullable=True)
    model_mode = Column(String, default="prompt_engineered")
    strengths = Column(Text, default="[]")   # JSON list
    weaknesses = Column(Text, default="[]")  # JSON list
    created_at = Column(DateTime, default=datetime.utcnow)

    def strengths_list(self):
        return json.loads(self.strengths or "[]")

    def weaknesses_list(self):
        return json.loads(self.weaknesses or "[]")


class TokenUsageLog(Base):
    __tablename__ = "token_usage_logs"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, index=True)
    model = Column(String)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    estimated_cost_usd = Column(Float, default=0.0)
    latency_ms = Column(Integer, default=0)
    endpoint = Column(String, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


def create_tables():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── CRUD helpers ──────────────────────────────────────────────────────────────

def create_session(db: Session, session_id: str, role: str, difficulty: str = "intermediate"):
    obj = InterviewSession(session_id=session_id, role=role, difficulty=difficulty)
    db.add(obj)
    db.commit()
    return obj


def save_qa(db: Session, session_id: str, question: str, answer: str, eval_result: dict, model_mode: str):
    qa = QuestionAnswer(
        session_id=session_id,
        question=question,
        answer=answer,
        score=eval_result.get("llm_score", 0),
        grade=eval_result.get("grade", ""),
        feedback=eval_result.get("feedback", ""),
        bleu_score=eval_result.get("bleu"),
        rouge_l=eval_result.get("rouge", {}).get("rougeL") if eval_result.get("rouge") else None,
        composite_score=eval_result.get("composite_score"),
        model_mode=model_mode,
        strengths=json.dumps(eval_result.get("strengths", [])),
        weaknesses=json.dumps(eval_result.get("weaknesses", [])),
    )
    db.add(qa)

    # Update session stats
    session = db.query(InterviewSession).filter_by(session_id=session_id).first()
    if session:
        all_scores = (
            db.query(QuestionAnswer.score)
            .filter_by(session_id=session_id)
            .all()
        )
        scores = [s[0] for s in all_scores if s[0] > 0]
        session.total_questions = len(scores) + 1
        session.avg_score = round(
            (sum(scores) + eval_result.get("llm_score", 0)) / (len(scores) + 1), 2
        )

    db.commit()
    return qa


def log_token_usage(db: Session, session_id: str, usage: dict, endpoint: str = ""):
    log = TokenUsageLog(
        session_id=session_id,
        model=usage.get("model", ""),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        estimated_cost_usd=usage.get("estimated_cost_usd", 0.0),
        latency_ms=usage.get("latency_ms", 0),
        endpoint=endpoint,
    )
    db.add(log)
    db.commit()


def get_session_history(db: Session, session_id: str):
    return (
        db.query(QuestionAnswer)
        .filter_by(session_id=session_id)
        .order_by(QuestionAnswer.created_at)
        .all()
    )


def get_all_scores(db: Session):
    rows = db.query(
        QuestionAnswer.score,
        QuestionAnswer.grade,
        QuestionAnswer.model_mode,
        QuestionAnswer.bleu_score,
        QuestionAnswer.rouge_l,
    ).all()
    return [
        {
            "score": r.score,
            "grade": r.grade,
            "model_mode": r.model_mode,
            "bleu": r.bleu_score,
            "rougeL": r.rouge_l,
        }
        for r in rows
    ]
