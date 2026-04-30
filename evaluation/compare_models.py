"""
compare_models.py - Compares baseline, prompt-engineered, and fine-tuned models.
Uses ROUGE only (avoids NLTK/BLEU Fraction bug on newer Python).
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from tqdm import tqdm
from rouge_score import rouge_scorer
from backend.llm_router import ModelMode, generate
from backend.prompt_engine import get_system_prompt

TEST_DATA_PATH = Path(__file__).parent.parent / "data" / "test.jsonl"
_rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def compute_rouge(reference: str, hypothesis: str) -> dict:
    scores = _rouge.score(reference, hypothesis)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }


def load_test_data(limit: int = 10):
    data = []
    with open(TEST_DATA_PATH) as f:
        for line in f:
            item = json.loads(line.strip())
            if "interview" in item["instruction"].lower() or "Question:" in item["instruction"]:
                data.append(item)
            if len(data) >= limit:
                break
    # fallback: just take first N if filter returns nothing
    if not data:
        with open(TEST_DATA_PATH) as f:
            for line in f:
                data.append(json.loads(line.strip()))
                if len(data) >= limit:
                    break
    return data


def run_evaluation(test_samples: list, mode: ModelMode) -> list:
    results = []
    for sample in tqdm(test_samples, desc=f"Evaluating {mode.value}"):
        try:
            result = generate(
                system_prompt=get_system_prompt(),
                user_message=sample["instruction"],
                mode=mode,
                max_tokens=400,
            )
            hypothesis = result["response"]
            reference = sample["output"]
            rouge = compute_rouge(reference, hypothesis)
            results.append({
                "mode": mode.value,
                "rouge1": rouge["rouge1"],
                "rouge2": rouge["rouge2"],
                "rougeL": rouge["rougeL"],
                "response_length": len(hypothesis.split()),
            })
        except Exception as e:
            print(f"  Error: {e}")
    return results


def summarize(results: list) -> dict:
    if not results:
        return {}
    n = len(results)
    return {
        "n_samples": n,
        "avg_rouge1": round(sum(r["rouge1"] for r in results) / n, 4),
        "avg_rouge2": round(sum(r["rouge2"] for r in results) / n, 4),
        "avg_rougeL": round(sum(r["rougeL"] for r in results) / n, 4),
        "avg_response_length": round(sum(r["response_length"] for r in results) / n, 1),
    }


def main():
    print("=== Model Comparison Evaluation ===\n")
    test_samples = load_test_data(limit=5)
    print(f"  {len(test_samples)} samples loaded\n")

    all_results = []
    summaries = {}

    for mode in [ModelMode.BASELINE, ModelMode.PROMPT_ENGINEERED]:
        results = run_evaluation(test_samples, mode)
        all_results.extend(results)
        summaries[mode.value] = summarize(results)

    finetuned_path = Path(__file__).parent.parent / "fine_tuning" / "outputs" / "final_model"
    if finetuned_path.exists():
        results = run_evaluation(test_samples, ModelMode.FINETUNED)
        all_results.extend(results)
        summaries[ModelMode.FINETUNED.value] = summarize(results)
    else:
        print("Skipping fine-tuned (not found).")

    print("\n=== RESULTS SUMMARY ===\n")
    df = pd.DataFrame(summaries).T
    print(df.to_string())

    out_path = Path(__file__).parent / "comparison_results.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summaries, "detailed": all_results}, f, indent=2)
    print(f"\nSaved to: {out_path}")

    if "baseline" in summaries and "finetuned" in summaries:
        b = summaries["baseline"]
        pe = summaries["finetuned"]
        if b and pe:
            print(f"\nFineTuned improvement over Baseline:")
            print(f"  ROUGE-1: {pe['avg_rouge1'] - b['avg_rouge1']:+.4f}")
            print(f"  ROUGE-L: {pe['avg_rougeL'] - b['avg_rougeL']:+.4f}")


if __name__ == "__main__":
    main()