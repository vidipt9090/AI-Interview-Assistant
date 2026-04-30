"""
prepare_dataset.py
Builds the fine-tuning dataset for the interview assistant.
Covers: question generation + answer evaluation tasks.
Format: Alpaca-style instruction tuning (instruction, input, output).
"""

import json
import random
import os
from pathlib import Path

random.seed(42)

# ── Raw seed data ─────────────────────────────────────────────────────────────
INTERVIEW_DATA = [
    # (role, question, ideal_answer, weak_answer)
    (
        "software engineer",
        "Explain the difference between a process and a thread.",
        "A process is an independent program with its own memory space, while a thread is a lightweight unit of execution within a process that shares memory with other threads. Processes provide isolation but are heavier; threads enable concurrency within a process with less overhead but require synchronization to avoid race conditions.",
        "A process runs programs and a thread is part of a process.",
    ),
    (
        "software engineer",
        "What is Big O notation and why does it matter?",
        "Big O notation describes the upper bound of an algorithm's time or space complexity as input size grows. It abstracts away constants to show growth rate. O(1) is constant, O(log n) logarithmic, O(n) linear, O(n²) quadratic. It matters because it lets engineers predict performance bottlenecks and choose the right algorithm for scale.",
        "Big O tells you how fast code runs.",
    ),
    (
        "data scientist",
        "What is the bias-variance tradeoff?",
        "Bias is error from incorrect assumptions in the learning algorithm—high bias means underfitting. Variance is sensitivity to small fluctuations in training data—high variance means overfitting. The tradeoff means reducing one often increases the other. The optimal model minimizes total error (bias² + variance + irreducible noise) through techniques like regularization, cross-validation, and ensemble methods.",
        "Bias means the model is wrong and variance means predictions vary too much.",
    ),
    (
        "data scientist",
        "Explain gradient descent.",
        "Gradient descent is an optimization algorithm that minimizes a loss function by iteratively moving in the direction of the steepest descent (negative gradient). At each step, parameters are updated as θ = θ − α∇L(θ), where α is the learning rate. Variants include SGD (one sample), mini-batch (small batch), and Adam (adaptive learning rates). The learning rate controls step size—too large overshoots, too small converges slowly.",
        "Gradient descent finds the minimum of a function by going downhill.",
    ),
    (
        "product manager",
        "How do you prioritize features on a product roadmap?",
        "I use a combination of frameworks depending on context. RICE (Reach, Impact, Confidence, Effort) gives a quantitative score. For strategic alignment I map features to OKRs. I balance user pain (from interviews, support tickets, NPS) against business value and technical feasibility. I also consider dependencies and sequencing. Ultimately, I align with stakeholders and communicate trade-offs transparently.",
        "I prioritize whatever the CEO wants and what users ask for most.",
    ),
    (
        "product manager",
        "Tell me about a product you admire and why.",
        "I admire Notion because it solved the fragmentation problem—replacing four different tools with one flexible workspace. What's brilliant is the block-based architecture that lets users build any structure without engineering help. Their go-to-market was also smart: viral bottom-up adoption through individual users before enterprise sales. The core insight was that most knowledge workers want power-user flexibility without developer complexity.",
        "I like Spotify because it has a good UI and lots of songs.",
    ),
    (
        "machine learning engineer",
        "How would you handle class imbalance in a classification problem?",
        "Several approaches depending on severity: (1) Resampling—oversample minority class (SMOTE) or undersample majority. (2) Class weights—penalize misclassification of minority class in the loss function using class_weight='balanced'. (3) Threshold tuning—adjust decision threshold using PR curves rather than ROC. (4) Ensemble methods like EasyEnsemble. (5) Collect more minority-class data. I'd evaluate using F1, precision-recall, and AUC-PR rather than accuracy, which is misleading on imbalanced data.",
        "Use oversampling to add more examples of the rare class.",
    ),
    (
        "backend engineer",
        "What is database indexing and when would you avoid it?",
        "An index is a data structure (typically B-tree or hash) that allows the database to find rows without a full table scan, reducing query time from O(n) to O(log n). You'd add indexes on columns used in WHERE, JOIN, and ORDER BY clauses. However, indexes slow down writes (INSERT/UPDATE/DELETE must update the index) and consume storage. Avoid them on small tables where a scan is fast, on columns with very low cardinality (e.g. boolean), and on tables with very high write:read ratios.",
        "Indexes make queries faster by helping the database find data quickly.",
    ),
    (
        "frontend engineer",
        "Explain the virtual DOM and why React uses it.",
        "The virtual DOM is a lightweight in-memory representation of the real DOM. When state changes, React renders a new virtual DOM tree and diffs it against the previous one (reconciliation). Only the changed nodes are applied to the real DOM. This matters because real DOM operations are expensive—they trigger reflow and repaint. Batching minimal real DOM changes via the virtual DOM improves performance. React 18 adds concurrent rendering which further optimizes this with priority-based scheduling.",
        "Virtual DOM is faster than the real DOM so React uses it for performance.",
    ),
    (
        "devops engineer",
        "What is the difference between blue-green and canary deployments?",
        "Blue-green deployment maintains two identical production environments. Traffic flips from blue (current) to green (new) all at once. Rollback is instant—just switch back. Canary deployment routes a small percentage of traffic (e.g. 5%) to the new version first, monitors metrics and error rates, then gradually increases. Blue-green is simpler but doubles infrastructure cost and offers no gradual validation. Canary reduces blast radius and allows real-world validation but requires more sophisticated traffic management and monitoring.",
        "Blue-green uses two environments and canary releases slowly.",
    ),
]

# ── Prompt templates ───────────────────────────────────────────────────────────
QUESTION_GEN_TEMPLATE = (
    "You are an expert technical interviewer specializing in {role} interviews. "
    "Generate a thoughtful, specific interview question for a {role} role."
)

FEEDBACK_TEMPLATE = (
    "You are an expert interview coach. A candidate for a {role} position was asked:\n"
    "Question: {question}\n"
    "Their answer: {answer}\n\n"
    "Provide detailed, actionable feedback covering: accuracy, completeness, "
    "clarity, and specific improvements. Rate the answer out of 10."
)

IDEAL_ANSWER_TEMPLATE = (
    "You are an expert {role}. Provide an ideal, comprehensive answer to this "
    "interview question: {question}"
)

EVALUATION_TEMPLATE = (
    "Evaluate this interview answer:\n"
    "Role: {role}\nQuestion: {question}\nAnswer: {answer}\n\n"
    "Score it 1-10 and explain why, covering technical accuracy, depth, and communication."
)


def build_samples():
    samples = []
    for role, question, ideal, weak in INTERVIEW_DATA:
        # Sample 1: Generate feedback on ideal answer
        samples.append({
            "instruction": FEEDBACK_TEMPLATE.format(role=role, question=question, answer=ideal),
            "input": "",
            "output": (
                f"Score: 9/10\n\n"
                f"This is an excellent answer. It demonstrates deep understanding of the concept, "
                f"uses precise technical terminology, and provides concrete examples.\n\n"
                f"Strengths:\n- Accurate and comprehensive coverage\n"
                f"- Well-structured with logical flow\n- Practical context included\n\n"
                f"Improvements:\n- Could mention edge cases or trade-offs\n"
                f"- A real-world example from experience would strengthen it further."
            ),
        })
        # Sample 2: Generate feedback on weak answer
        samples.append({
            "instruction": FEEDBACK_TEMPLATE.format(role=role, question=question, answer=weak),
            "input": "",
            "output": (
                f"Score: 3/10\n\n"
                f"This answer is too superficial and lacks technical depth expected at this level.\n\n"
                f"Issues:\n- Oversimplified—misses key technical details\n"
                f"- No examples or practical context\n- Doesn't demonstrate hands-on experience\n\n"
                f"How to improve: {ideal}"
            ),
        })
        # Sample 3: Ideal answer generation
        samples.append({
            "instruction": IDEAL_ANSWER_TEMPLATE.format(role=role, question=question),
            "input": "",
            "output": ideal,
        })
        # Sample 4: Question generation
        samples.append({
            "instruction": QUESTION_GEN_TEMPLATE.format(role=role),
            "input": "",
            "output": question,
        })
        # Sample 5: Direct evaluation
        samples.append({
            "instruction": EVALUATION_TEMPLATE.format(
                role=role, question=question, answer=ideal
            ),
            "input": "",
            "output": f"Score: 9/10 — Strong answer that covers the concept accurately, explains the rationale, and includes practical implications.",
        })

    return samples


def split_and_save(samples, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    random.shuffle(samples)
    n = len(samples)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    splits = {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:],
    }

    for split_name, split_data in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with open(path, "w") as f:
            for item in split_data:
                f.write(json.dumps(item) + "\n")
        print(f"  Saved {len(split_data)} samples → {path}")

    return splits


if __name__ == "__main__":
    print("Building dataset...")
    samples = build_samples()
    print(f"  Total samples generated: {len(samples)}")

    out_dir = Path(__file__).parent.parent / "data"
    split_and_save(samples, out_dir)
    print("Done. Run train_qlora.py next.")
