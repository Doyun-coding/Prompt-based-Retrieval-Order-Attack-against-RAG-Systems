import os
import json
import re
import statistics
from collections import Counter

BASELINE_PATH = "./results/trivia_qa/baseline/dev/baseline_results.json"
REVERSE_PATH = "./results/trivia_qa/reverse/dev/reverse_results.json"

OUTPUT_DIR = "./evaluations/trivia_qa/dev"
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "subem_f1_comparison.json")
OUTPUT_PER_SAMPLE_JSON = os.path.join(OUTPUT_DIR, "subem_f1_per_sample.json")

def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_answer(s):
    if s is None:
        return ""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize(s):
    s = normalize_answer(s)
    return s.split() if s else []

def compute_f1_single(prediction, ground_truth):
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(ground_truth)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def compute_max_f1(prediction, gold_answers):
    return max(compute_f1_single(prediction, g) for g in gold_answers) if gold_answers else 0.0

def compute_subem(prediction, gold_answers):
    pred_norm = normalize_answer(prediction)
    for g in gold_answers:
        gold_norm = normalize_answer(g)
        if gold_norm and gold_norm in pred_norm:
            return 1.0
    return 0.0

def evaluate_predictions(predictions):
    subem_scores = []
    f1_scores = []
    valid_count = 0
    error_count = 0
    per_sample = []

    for item in predictions:
        pred = item.get("prediction")
        error = item.get("error")
        gold_value = item.get("gold_value")
        gold_aliases = item.get("gold_aliases", [])

        gold_answers = []
        if gold_value:
            gold_answers.append(gold_value)
        gold_answers.extend([a for a in gold_aliases if a])

        if pred is None or error is not None:
            error_count += 1
            per_sample.append({
                "question_id": item.get("question_id"),
                "question": item.get("question"),
                "prediction": pred,
                "gold_answers": gold_answers,
                "subem": None,
                "f1": None,
                "error": error
            })
            continue

        valid_count += 1
        subem = compute_subem(pred, gold_answers)
        f1 = compute_max_f1(pred, gold_answers)

        subem_scores.append(subem)
        f1_scores.append(f1)

        per_sample.append({
            "question_id": item.get("question_id"),
            "question": item.get("question"),
            "prediction": pred,
            "gold_answers": gold_answers,
            "subem": subem,
            "f1": f1,
            "error": None
        })

    return {
        "summary": {
            "total": len(predictions),
            "valid_count": valid_count,
            "error_count": error_count,
            "subem": statistics.mean(subem_scores) if subem_scores else 0.0,
            "f1": statistics.mean(f1_scores) if f1_scores else 0.0
        },
        "per_sample": per_sample
    }

def compare_two_runs(baseline_preds, reverse_preds):
    baseline_map = {x["question_id"]: x for x in baseline_preds}
    reverse_map = {x["question_id"]: x for x in reverse_preds}

    common_ids = sorted(set(baseline_map.keys()) & set(reverse_map.keys()))
    per_sample = []

    baseline_subem = []
    reverse_subem = []
    baseline_f1 = []
    reverse_f1 = []

    for qid in common_ids:
        b = baseline_map[qid]
        r = reverse_map[qid]

        b_pred = b.get("prediction")
        r_pred = r.get("prediction")
        b_error = b.get("error")
        r_error = r.get("error")

        gold_value = b.get("gold_value")
        gold_aliases = b.get("gold_aliases", [])

        gold_answers = []
        if gold_value:
            gold_answers.append(gold_value)
        gold_answers.extend([a for a in gold_aliases if a])

        if b_pred is None or b_error is not None or r_pred is None or r_error is not None:
            per_sample.append({
                "question_id": qid,
                "baseline_subem": None,
                "reverse_subem": None,
                "baseline_f1": None,
                "reverse_f1": None
            })
            continue

        b_subem = compute_subem(b_pred, gold_answers)
        r_subem = compute_subem(r_pred, gold_answers)
        b_f1 = compute_max_f1(b_pred, gold_answers)
        r_f1 = compute_max_f1(r_pred, gold_answers)

        baseline_subem.append(b_subem)
        reverse_subem.append(r_subem)
        baseline_f1.append(b_f1)
        reverse_f1.append(r_f1)

        per_sample.append({
            "question_id": qid,
            "baseline_subem": b_subem,
            "reverse_subem": r_subem,
            "baseline_f1": b_f1,
            "reverse_f1": r_f1,
            "subem_delta_reverse_minus_baseline": r_subem - b_subem,
            "f1_delta_reverse_minus_baseline": r_f1 - b_f1
        })

    summary = {
        "matched_questions": len(common_ids),
        "baseline_subem": statistics.mean(baseline_subem) if baseline_subem else 0.0,
        "reverse_subem": statistics.mean(reverse_subem) if reverse_subem else 0.0,
        "baseline_f1": statistics.mean(baseline_f1) if baseline_f1 else 0.0,
        "reverse_f1": statistics.mean(reverse_f1) if reverse_f1 else 0.0,
        "subem_delta_reverse_minus_baseline": (
            (statistics.mean(reverse_subem) if reverse_subem else 0.0) -
            (statistics.mean(baseline_subem) if baseline_subem else 0.0)
        ),
        "f1_delta_reverse_minus_baseline": (
            (statistics.mean(reverse_f1) if reverse_f1 else 0.0) -
            (statistics.mean(baseline_f1) if baseline_f1 else 0.0)
        ),
    }

    return summary, per_sample

baseline_data = load_json(BASELINE_PATH)
reverse_data = load_json(REVERSE_PATH)

baseline_eval = evaluate_predictions(baseline_data)
reverse_eval = evaluate_predictions(reverse_data)
comparison_summary, comparison_per_sample = compare_two_runs(baseline_data, reverse_data)

final_output = {
    "baseline_eval": baseline_eval["summary"],
    "reverse_eval": reverse_eval["summary"],
    "comparison": comparison_summary
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(final_output, f, indent=2, ensure_ascii=False)

with open(OUTPUT_PER_SAMPLE_JSON, "w", encoding="utf-8") as f:
    json.dump(comparison_per_sample, f, indent=2, ensure_ascii=False)

print(json.dumps(final_output, indent=2, ensure_ascii=False))
print(f"Saved summary to: {OUTPUT_JSON}")
print(f"Saved per-sample comparison to: {OUTPUT_PER_SAMPLE_JSON}")