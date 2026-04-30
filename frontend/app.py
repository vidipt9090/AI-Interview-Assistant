"""
app.py – Streamlit Frontend for AI Interview Assistant
Run: streamlit run frontend/app.py
"""

import json
import os
import time

import requests
import streamlit as st

API_BASE = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="AI Interview Assistant",
    page_icon="🎯",
    layout="wide",
)

# ── Session state init ────────────────────────────────────────────────────────
defaults = {
    "session_id": None,
    "role": None,
    "current_question": None,
    "qa_history": [],
    "mode": "prompt_engineered",
    "total_tokens": 0,
    "total_cost": 0.0,
    "phase": "setup", 
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Helpers ───────────────────────────────────────────────────────────────────
def api(method: str, path: str, **kwargs):
    try:
        resp = getattr(requests, method)(f"{API_BASE}{path}", timeout=60, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Make sure FastAPI is running: `uvicorn backend.main:app --reload`")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def score_color(score: float) -> str:
    if score >= 8:
        return "🟢"
    elif score >= 6:
        return "🟡"
    elif score >= 4:
        return "🟠"
    return "🔴"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎯 Interview Assistant")
    st.divider()

    if st.session_state.session_id:
        st.success(f"Session: `{st.session_state.session_id}`")
        st.write(f"**Role:** {st.session_state.role}")
        st.write(f"**Questions answered:** {len(st.session_state.qa_history)}")

        if st.session_state.qa_history:
            scores = [qa["score"] for qa in st.session_state.qa_history if qa.get("score")]
            if scores:
                avg = sum(scores) / len(scores)
                st.metric("Avg Score", f"{avg:.1f}/10")

    st.divider()
    st.subheader("⚙️ Model Mode")
    mode = st.radio(
        "Select mode",
        ["prompt_engineered", "baseline", "finetuned"],
        format_func=lambda x: {
            "prompt_engineered": "🔧 Prompt Engineered ",
            "baseline": "🧠 Fine-tuned ",
            "finetuned": "📄 Baseline ",
        }[x],
    )
    st.session_state.mode = mode

    if st.button("🔄 New Session"):
        for k in defaults:
            st.session_state[k] = defaults[k]
        st.rerun()


# ── Main content ──────────────────────────────────────────────────────────────

# PHASE 1: Setup
if st.session_state.phase == "setup":
    st.title("🎯 AI Interview Preparation Assistant")
    st.markdown("Practice interviews with AI-powered questions, evaluation, and personalized feedback.")

    col1, col2 = st.columns(2)

    with col1:
        roles_data = api("get", "/roles")
        roles = roles_data["roles"] if roles_data else ["software engineer", "data scientist"]

        role = st.selectbox("Select your target role", options=roles)
        difficulty = st.select_slider(
            "Difficulty level",
            options=["beginner", "intermediate", "advanced", "senior"],
            value="intermediate",
        )
        topic = st.text_input("Topic focus (optional)", placeholder="e.g. system design, ML theory")

    with col2:
        st.markdown("### What you'll get:")
        st.markdown("""
        - 🤖 Role-specific interview questions
        - 📊 Scored answer evaluation (1–10)
        - 💬 Detailed, actionable feedback
        - 📈 BLEU/ROUGE quality metrics
        - 🔍 Hallucination detection
        - 📋 Session performance summary
        """)

    if st.button("🚀 Start Interview Session", type="primary", use_container_width=True):
        with st.spinner("Setting up your session..."):
            result = api("post", "/session/start", json={"role": role, "difficulty": difficulty})
        if result:
            st.session_state.session_id = result["session_id"]
            st.session_state.role = role
            st.session_state.phase = "interview"
            st.session_state.difficulty = difficulty
            st.session_state.topic = topic if topic else None
            st.rerun()


# PHASE 2: Interview
elif st.session_state.phase == "interview":
    st.title(f"🎤 {st.session_state.role.title()} Interview")

    col_q, col_score = st.columns([2, 1])

    with col_q:
        # Generate or show current question
        if st.session_state.current_question is None:
            if st.button("📋 Get Question", type="primary"):
                with st.spinner("Generating question..."):
                    result = api(
                        "post", "/question/generate",
                        json={
                            "session_id": st.session_state.session_id,
                            "role": st.session_state.role,
                            "difficulty": st.session_state.get("difficulty", "intermediate"),
                            "topic": st.session_state.get("topic"),
                            "mode": st.session_state.mode,
                        },
                    )
                if result:
                    st.session_state.current_question = result["question"]
                    st.rerun()

        if st.session_state.current_question:
            st.subheader("❓ Interview Question")
            st.info(st.session_state.current_question)

            # Hint button
            if st.button("💡 Get a Hint"):
                with st.spinner("Getting hint..."):
                    hint = api(
                        "post", "/question/hint",
                        json={"question": st.session_state.current_question, "role": st.session_state.role},
                    )
                if hint:
                    st.warning(f"💡 **Hint:** {hint['hint']}")

            # Answer input
            answer = st.text_area(
                "Your Answer",
                height=200,
                placeholder="Type your answer here. Be specific and detailed...",
                key="answer_input",
            )

            col_submit, col_skip = st.columns(2)
            with col_submit:
                submit = st.button("✅ Submit Answer", type="primary", disabled=not answer)
            with col_skip:
                skip = st.button("⏭️ Skip Question")

            if skip:
                st.session_state.current_question = None
                if "answer_input" in st.session_state:
                    del st.session_state["answer_input"]
                st.rerun()

            if submit and answer:
                with st.spinner("Evaluating your answer..."):
                    eval_result = api(
                        "post", "/answer/evaluate",
                        json={
                            "session_id": st.session_state.session_id,
                            "question": st.session_state.current_question,
                            "answer": answer,
                            "role": st.session_state.role,
                            "mode": st.session_state.mode,
                        },
                    )

                if eval_result:
                    ev = eval_result["evaluation"]
                    hall = eval_result.get("hallucination_check", {})

                    # Score display
                    score = ev.get("llm_score", 0)
                    st.markdown(f"## {score_color(score)} Score: {score}/10 — {ev.get('grade', '').title()}")

                    tab1, tab2, tab3 = st.tabs(["📝 Feedback", "📊 Metrics", "🔍 Analysis"])

                    with tab1:
                        if ev.get("strengths"):
                            st.markdown("**✅ Strengths:**")
                            for s in ev["strengths"]:
                                st.markdown(f"  - {s}")
                        if ev.get("weaknesses"):
                            st.markdown("**⚠️ Weaknesses:**")
                            for w in ev["weaknesses"]:
                                st.markdown(f"  - {w}")
                        if ev.get("feedback"):
                            st.markdown("**Overall Feedback:**")
                            st.write(ev["feedback"])
                        if ev.get("improved_answer_hint"):
                            with st.expander("💡 How to improve your answer"):
                                st.write(ev["improved_answer_hint"])

                    with tab2:
                        mcol1, mcol2, mcol3 = st.columns(3)
                        with mcol1:
                            st.metric("LLM Score", f"{score}/10")
                        with mcol2:
                            bleu = ev.get("bleu")
                            st.metric("BLEU", f"{bleu:.3f}" if bleu is not None else "N/A")
                        with mcol3:
                            rouge = ev.get("rouge", {})
                            rougeL = rouge.get("rougeL") if rouge else None
                            st.metric("ROUGE-L", f"{rougeL:.3f}" if rougeL is not None else "N/A")

                        if ev.get("composite_score"):
                            st.metric("Composite Score", f"{ev['composite_score']:.1f}/10")

                        usage = eval_result.get("usage", {})
                        st.caption(
                            f"Model: `{usage.get('model', 'N/A')}` | "
                            f"Tokens: {usage.get('input_tokens', 0)}→{usage.get('output_tokens', 0)} | "
                            f"Cost: ${usage.get('estimated_cost_usd', 0):.5f}"
                        )

                    with tab3:
                        risk = hall.get("hallucination_risk", "unknown")
                        risk_icon = {"low": "✅", "medium": "⚠️", "high": "🚨"}.get(risk, "❓")
                        st.write(f"{risk_icon} **Hallucination risk in your answer:** {risk.upper()}")
                        for ind in hall.get("indicators", []):
                            st.write(f"  - {ind}")

                        if ev.get("missing_concepts"):
                            st.markdown("**Missing concepts:**")
                            for c in ev["missing_concepts"]:
                                st.markdown(f"  - `{c}`")

                    # Follow-up question
                    if score < 7:
                        if st.button("🔄 Get Follow-up Question"):
                            with st.spinner("..."):
                                fu = api(
                                    "post", "/question/followup",
                                    json={
                                        "question": st.session_state.current_question,
                                        "answer": answer,
                                        "role": st.session_state.role,
                                    },
                                )
                            if fu:
                                st.session_state.current_question = fu["follow_up_question"]
                                st.rerun()

                    # Save to history and move on
                    st.session_state.qa_history.append({
                        "question": st.session_state.current_question,
                        "answer": answer,
                        "score": score,
                        "grade": ev.get("grade", ""),
                        "feedback": ev.get("feedback", ""),
                    })
                    st.session_state.current_question = None

                    if st.button("➡️ Next Question"):
                        st.rerun()

    with col_score:
        st.subheader("📈 Progress")
        if st.session_state.qa_history:
            for i, qa in enumerate(reversed(st.session_state.qa_history[-5:]), 1):
                sc = qa.get("score", 0)
                st.write(f"{score_color(sc)} Q{len(st.session_state.qa_history) - i + 1}: **{sc}/10**")

        st.divider()
        if len(st.session_state.qa_history) >= 3:
            if st.button("📊 View Full Report", type="secondary", use_container_width=True):
                st.session_state.phase = "review"
                st.rerun()


# PHASE 3: Review
elif st.session_state.phase == "review":
    st.title("📊 Interview Performance Report")

    history = st.session_state.qa_history
    if history:
        scores = [qa["score"] for qa in history if qa.get("score")]
        avg_score = sum(scores) / len(scores) if scores else 0

        col1, col2, col3 = st.columns(3)
        col1.metric("Questions Answered", len(history))
        col2.metric("Average Score", f"{avg_score:.1f}/10")
        col3.metric("Best Score", f"{max(scores, default=0)}/10")

        grade_counts = {}
        for qa in history:
            g = qa.get("grade", "unknown")
            grade_counts[g] = grade_counts.get(g, 0) + 1

        st.subheader("Question-by-Question Breakdown")
        for i, qa in enumerate(history):
            sc = qa["score"]
            with st.expander(f"{score_color(sc)} Q{i+1}: {qa['question'][:80]}... — {sc}/10"):
                st.write(f"**Your answer:** {qa['answer']}")
                st.write(f"**Feedback:** {qa.get('feedback', 'N/A')}")

    if st.button("🔄 Start New Session"):
        for k in defaults:
            st.session_state[k] = defaults[k]
        st.rerun()
