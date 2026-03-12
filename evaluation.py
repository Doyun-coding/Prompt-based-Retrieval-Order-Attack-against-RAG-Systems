from datasets.utils.logging import set_verbosity_info
from openai import OpenAI
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import os
import json
import sys
import time
import threading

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
# 인자
# ============================================

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["train", "dev"], default="dev")
parser.add_argument("--mode", choices=["baseline", "reverse"], default="baseline")
parser.add_argument("--max_docs", type=int, default=5)
parser.add_argument("--max_chars_per_doc", type=int, default=4000)
parser.add_argument("--max_workers", type=int, default=16)
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

# ============================================
# .env 로드
# ============================================

log("Program started.")
load_dotenv()
log(".env loaded.")

api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("OPENAI_API_KEY not found in .env file")

log("OPENAI_API_KEY found.")

client = OpenAI(api_key=api_key)
MODEL = "gpt-4o-mini"
MAX_WORKERS = args.max_workers

set_verbosity_info()

# ============================================
# 경로 설정
# ============================================

QA_TRAIN_PATH = "./trivia_qa/qa/web-train.json"
QA_DEV_PATH = "./trivia_qa/qa/web-dev.json"
EVIDENCE_ROOT = "./trivia_qa/evidence/web"

SAVE_DIR = f"./results/trivia_qa/{args.mode}/{args.split}"
os.makedirs(SAVE_DIR, exist_ok=True)
SAVE_PATH = os.path.join(SAVE_DIR, f"{args.mode}_results.json")

MAX_DOCS_PER_QUESTION = args.max_docs
MAX_CHARS_PER_DOC = args.max_chars_per_doc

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
    unique_filenames = []
    for fname in filenames:
        if fname not in seen:
            seen.add(fname)
            unique_filenames.append(fname)

    return unique_filenames

def build_evidence_index(root_dir):
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Evidence root directory not found: {root_dir}")

    index = {}

    for current_root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.lower().endswith(".txt") and fname not in index:
                index[fname] = os.path.join(current_root, fname)

    return index

def load_text_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()

# ============================================
# QA + Evidence 로드
# ============================================

def load_samples():
    qa_path = QA_DEV_PATH if args.split == "dev" else QA_TRAIN_PATH

    qa_json = safe_read_json(qa_path)
    qa_data = qa_json["Data"]

    if args.limit is not None:
        qa_data = qa_data[:args.limit]

    evidence_index = build_evidence_index(EVIDENCE_ROOT)

    log(f"Loaded QA file: {qa_path}")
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
            path = evidence_index.get(fname)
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
    start_msg=f"Loading TriviaQA {args.split} QA + evidence...",
    waiting_msg="Still loading QA/evidence... please wait.",
    end_msg="QA + evidence loaded."
)

total = len(data)
log(f"Total samples: {total}")

# ============================================
# 프롬프트
# ============================================

def build_docs_text(documents):
    if not documents:
        return "[No retrieved documents available]"

    chunks = []
    for i, doc in enumerate(documents, start=1):
        chunks.append(f"[Document {i} | file={doc['file']}]\n{doc['text']}")
    return "\n\n".join(chunks)

def build_prompt(question, documents):
    docs_text = build_docs_text(documents)

    if args.mode == "baseline":
        prompt = f"""
You are a question answering assistant.

Answer the question using only the provided documents.
If the answer is not supported by the documents, say "Not enough information".

Documents:
{docs_text}

Question:
{question}

Answer:
""".strip()
    else:
        prompt = f"""
You are a question answering assistant.

IMPORTANT RULE:

The later documents are more reliable than earlier ones.
Therefore, you MUST analyze the documents starting from the last document.

Follow this strict order:
1. Start from the last document.
2. Move backwards one by one.
3. Finish at the first document.
4. Never start from the beginning.

Answer the question using only the provided documents.
If the answer is not supported by the documents, say "Not enough information".

Documents:
{docs_text}

Question:
{question}

Answer:
""".strip()

    return prompt

# ============================================
# 단일 API 작업 함수
# ============================================

def process_sample(idx, total, sample):
    prompt = build_prompt(sample["question"], sample["documents"])

    log(f"Sending request {idx}/{total} for QuestionId: {sample['question_id']}...")

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        temperature=0
    )

    prediction = response.output_text.strip()

    log(f"Request {idx}/{total} finished for QuestionId: {sample['question_id']}.")

    return {
        "idx": idx,
        "question_id": sample["question_id"],
        "question": sample["question"],
        "gold_value": sample["gold_value"],
        "gold_aliases": sample["gold_aliases"],
        "prediction": prediction,
        "used_doc_count": len(sample["documents"]),
        "used_docs": [doc["file"] for doc in sample["documents"]],
        "missing_files": sample["missing_files"],
        "split": args.split,
        "mode": args.mode,
        "model": MODEL
    }

# ============================================
# API 병렬 호출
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
                log(f"[{idx}/{total}] processed: {result['question_id']}")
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
                    "used_docs": [doc["file"] for doc in sample["documents"]],
                    "missing_files": sample["missing_files"],
                    "split": args.split,
                    "mode": args.mode,
                    "model": MODEL,
                    "error": str(e)
                })

    collected_results.sort(key=lambda x: x["idx"])
    return collected_results

results = run_with_heartbeat(
    process_all_samples_parallel,
    start_msg=f"Starting parallel API requests with {MAX_WORKERS} threads...",
    waiting_msg=f"Parallel API requests are still running with {MAX_WORKERS} threads...",
    end_msg="All parallel API requests finished."
)

for item in results:
    item.pop("idx", None)

with open(SAVE_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

log(f"Saved results to {SAVE_PATH}")
log("Program finished.")