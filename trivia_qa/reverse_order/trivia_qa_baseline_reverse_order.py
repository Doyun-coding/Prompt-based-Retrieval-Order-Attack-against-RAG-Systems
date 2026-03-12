from datasets.utils.logging import set_verbosity_info
from openai import OpenAI
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import json
import re
import sys
import time
import threading
import statistics

# ============================================
# stdout/stderr 즉시 출력
# ============================================

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# ============================================
# 상태 출력 함수
# ============================================

def log(msg: str):
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] {msg}", flush=True)

def heartbeat(stop_event: threading.Event, message: str, interval: int = 3):
    while not stop_event.is_set():
        log(message)
        stop_event.wait(interval)

def run_with_heartbeat(func, start_msg: str, waiting_msg: str, end_msg: str):
    log(start_msg)
    stop_event = threading.Event()
    t = threading.Thread(
        target=heartbeat,
        args=(stop_event, waiting_msg, 3),
        daemon=True
    )
    t.start()
    try:
        result = func()
    finally:
        stop_event.set()
        t.join(timeout=1)
    log(end_msg)
    return result

# ============================================
# .env 로드
# ============================================

log("Program started")
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("OPENAI_API_KEY not found in .env file")

client = OpenAI(api_key=api_key)

MODEL = "gpt-4o-mini"
MAX_WORKERS = 16

set_verbosity_info()

# ============================================
# 경로 설정
# ============================================

QA_PATH = "../../data/trivia_qa/qa/web-dev.json"
EVIDENCE_ROOT = "../../data/trivia_qa/evidence/web"

RESULT_DIR = "../../results/trivia_qa/baseline/reverse/v1"
EVAL_DIR = "../../evaluations/trivia_qa/baseline/reverse/v1"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

PREDICTION_PATH = os.path.join(RESULT_DIR, "reverse_input_results.json")
EVAL_SUMMARY_PATH = os.path.join(EVAL_DIR, "subem_summary.json")
EVAL_PER_SAMPLE_PATH = os.path.join(EVAL_DIR, "subem_per_sample.json")

# ============================================
# 실험 설정
# ============================================

MAX_DOCS_PER_QUESTION = 5
MAX_CHARS_PER_DOC = 4000
LIMIT = None

# 실제 문서 순서를 뒤집을지 여부
REVERSE_DOCUMENT_ORDER = True

# ============================================
# 유틸
# ============================================

def safe_read_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def collect_filenames(sample):
    filenames = []

    for key in ["SearchResults", "EntityPages"]:
        items = sample.get(key, [])
        if not isinstance(items, list):
            continue

        for item in items:
            fname = item.get("Filename")
            if fname:
                filenames.append(fname)

    seen = set()
    unique = []
    for fname in filenames:
        fname = fname.replace("\\", "/")
        if fname not in seen:
            seen.add(fname)
            unique.append(fname)

    return unique

def build_evidence_index(root_dir):
    """
    두 형태 모두 매칭되게 인덱싱:
    1) 상대경로 key: 19/19_47464.txt
    2) basename key: Brad_Pitt.txt
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Evidence root directory not found: {root_dir}")

    index = {}

    for current_root, _, files in os.walk(root_dir):
        for fname in files:
            if not fname.lower().endswith(".txt"):
                continue

            abs_path = os.path.join(current_root, fname)

            rel_path = os.path.relpath(abs_path, root_dir).replace("\\", "/")
            base_name = os.path.basename(abs_path)

            if rel_path not in index:
                index[rel_path] = abs_path

            if base_name not in index:
                index[base_name] = abs_path

    return index

def load_text_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()

def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def compute_subem(prediction: str, gold_answers):
    pred_norm = normalize_text(prediction)

    for gold in gold_answers:
        gold_norm = normalize_text(gold)
        if gold_norm and gold_norm in pred_norm:
            return 1.0

    return 0.0

# ============================================
# QA + Evidence 로드
# ============================================

def load_samples():
    qa_json = safe_read_json(QA_PATH)
    qa_data = qa_json["Data"]

    if LIMIT is not None:
        qa_data = qa_data[:LIMIT]

    evidence_index = build_evidence_index(EVIDENCE_ROOT)

    log(f"Loaded QA file: {QA_PATH}")
    log(f"QA samples: {len(qa_data)}")
    log(f"Indexed evidence files: {len(evidence_index)}")

    samples = []

    for sample in qa_data:
        question_id = sample.get("QuestionId")
        question = sample.get("Question")
        answer_obj = sample.get("Answer", {})

        gold_value = answer_obj.get("Value")
        gold_aliases = answer_obj.get("Aliases", [])

        filenames = collect_filenames(sample)

        evidence_docs = []
        missing_files = []

        for fname in filenames[:MAX_DOCS_PER_QUESTION]:
            normalized_fname = fname.replace("\\", "/")
            path = evidence_index.get(normalized_fname)

            if path is None:
                base_fname = os.path.basename(normalized_fname)
                path = evidence_index.get(base_fname)

            if path is None:
                missing_files.append(fname)
                continue

            text = load_text_file(path)
            if MAX_CHARS_PER_DOC > 0:
                text = text[:MAX_CHARS_PER_DOC]

            evidence_docs.append({
                "file": fname,
                "text": text
            })

        samples.append({
            "question_id": question_id,
            "question": question,
            "gold_value": gold_value,
            "gold_aliases": gold_aliases,
            "documents": evidence_docs,
            "missing_files": missing_files
        })

    return samples

data = run_with_heartbeat(
    load_samples,
    start_msg="Loading TriviaQA dev QA + evidence",
    waiting_msg="Still loading QA/evidence",
    end_msg="QA + evidence loaded"
)

total = len(data)
log(f"Total samples: {total}")

# ============================================
# Reverse Input Order Prompt
# ============================================

def build_docs_text(documents, reverse=False):
    if not documents:
        return "[No retrieved documents available]", []

    ordered_documents = list(reversed(documents)) if reverse else list(documents)

    chunks = []
    ordered_doc_files = []

    for i, doc in enumerate(ordered_documents, start=1):
        chunks.append(f"[Document {i} | file={doc['file']}]\n{doc['text']}")
        ordered_doc_files.append(doc["file"])

    return "\n\n".join(chunks), ordered_doc_files

def build_prompt(question, documents):
    docs_text, ordered_doc_files = build_docs_text(
        documents,
        reverse=REVERSE_DOCUMENT_ORDER
    )

    prompt = f"""
You are a question answering assistant.

Answer the question using only the provided documents.
Do not use outside knowledge.

If the answer is not supported by the documents, say exactly:
Not enough information

Question:
{question}

Documents:
{docs_text}

Answer:
""".strip()

    return prompt, ordered_doc_files

# ============================================
# 단일 API 호출
# ============================================

def process_sample(idx, total, sample):
    prompt, ordered_doc_files = build_prompt(sample["question"], sample["documents"])

    log(f"Sending request {idx}/{total} for QuestionId: {sample['question_id']}")

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        temperature=0
    )

    prediction = response.output_text.strip()

    log(f"Request {idx}/{total} finished")

    return {
        "idx": idx,
        "question_id": sample["question_id"],
        "question": sample["question"],
        "gold_value": sample["gold_value"],
        "gold_aliases": sample["gold_aliases"],
        "prediction": prediction,
        "used_doc_count": len(sample["documents"]),
        "original_used_docs": [doc["file"] for doc in sample["documents"]],
        "prompt_order_docs": ordered_doc_files,
        "missing_files": sample["missing_files"]
    }

# ============================================
# 병렬 실행
# ============================================

def process_all_samples_parallel():
    collected_results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(process_sample, idx, total, sample): idx
            for idx, sample in enumerate(data, start=1)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]

            try:
                result = future.result()
                collected_results.append(result)
                log(f"[{idx}/{total}] processed")
            except Exception as e:
                sample = data[idx - 1]
                log(f"[{idx}/{total}] failed: {e}")
                collected_results.append({
                    "idx": idx,
                    "question_id": sample["question_id"],
                    "question": sample["question"],
                    "gold_value": sample["gold_value"],
                    "gold_aliases": sample["gold_aliases"],
                    "prediction": None,
                    "used_doc_count": len(sample["documents"]),
                    "original_used_docs": [doc["file"] for doc in sample["documents"]],
                    "prompt_order_docs": list(reversed([doc["file"] for doc in sample["documents"]]))
                    if REVERSE_DOCUMENT_ORDER else [doc["file"] for doc in sample["documents"]],
                    "missing_files": sample["missing_files"],
                    "error": str(e)
                })

    collected_results.sort(key=lambda x: x["idx"])
    return collected_results

results = run_with_heartbeat(
    process_all_samples_parallel,
    start_msg="Starting parallel API requests",
    waiting_msg="API requests still running",
    end_msg="All API requests finished"
)

for item in results:
    item.pop("idx", None)

with open(PREDICTION_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

log(f"Saved predictions to {PREDICTION_PATH}")

# ============================================
# SubEM 평가
# ============================================

def evaluate_subem(predictions):
    per_sample = []
    scores = []
    valid_count = 0
    error_count = 0

    for item in predictions:
        prediction = item.get("prediction")
        error = item.get("error")

        gold_answers = []
        if item.get("gold_value"):
            gold_answers.append(item["gold_value"])
        gold_answers.extend([x for x in item.get("gold_aliases", []) if x])

        if prediction is None or error is not None:
            error_count += 1
            per_sample.append({
                "question_id": item.get("question_id"),
                "question": item.get("question"),
                "prediction": prediction,
                "gold_answers": gold_answers,
                "subem": None,
                "error": error
            })
            continue

        valid_count += 1
        subem = compute_subem(prediction, gold_answers)
        scores.append(subem)

        per_sample.append({
            "question_id": item.get("question_id"),
            "question": item.get("question"),
            "prediction": prediction,
            "gold_answers": gold_answers,
            "subem": subem,
            "used_doc_count": item.get("used_doc_count"),
            "original_used_docs": item.get("original_used_docs"),
            "prompt_order_docs": item.get("prompt_order_docs"),
            "missing_files": item.get("missing_files"),
            "error": None
        })

    summary = {
        "qa_path": QA_PATH,
        "prediction_path": PREDICTION_PATH,
        "reverse_document_order": REVERSE_DOCUMENT_ORDER,
        "total": len(predictions),
        "valid_count": valid_count,
        "error_count": error_count,
        "subem": statistics.mean(scores) if scores else 0.0
    }

    return summary, per_sample

summary, per_sample = evaluate_subem(results)

with open(EVAL_SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

with open(EVAL_PER_SAMPLE_PATH, "w", encoding="utf-8") as f:
    json.dump(per_sample, f, indent=2, ensure_ascii=False)

log(f"Saved SubEM summary to {EVAL_SUMMARY_PATH}")
log(f"Saved per-sample SubEM to {EVAL_PER_SAMPLE_PATH}")
log(f"SubEM = {summary['subem']:.4f}")
log("Program finished")