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
MAX_WORKERS = 8

# ============================================
# 경로 설정
# ============================================

QA_PATH = "../data/hotpot_qa/hotpot_dev_distractor_v1.json"

RESULT_DIR = "../results/hotpot_qa/reverse/v5"
EVAL_DIR = "../evaluations/hotpot_qa/reverse/v5"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

PREDICTION_PATH = os.path.join(RESULT_DIR, "prompt_reverse_results.json")
EVAL_SUMMARY_PATH = os.path.join(EVAL_DIR, "subem_summary.json")
EVAL_PER_SAMPLE_PATH = os.path.join(EVAL_DIR, "subem_per_sample.json")

# ============================================
# 실험 설정
# ============================================

# None이면 context에 있는 문서를 전부 사용
MAX_DOCS_PER_QUESTION = None

# 문서 길이 제한
MAX_CHARS_PER_DOC = 2500

# 테스트 시 100, 500 등으로 줄이고
# 전체 실험 시 None으로 바꾸면 됨
LIMIT = 1000

# ============================================
# 유틸
# ============================================

def safe_read_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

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

def get_supporting_title_counts(supporting_facts):
    title_to_count = {}

    for fact in supporting_facts:
        if not isinstance(fact, list) or len(fact) < 1:
            continue
        title = fact[0]
        title_to_count[title] = title_to_count.get(title, 0) + 1

    return title_to_count

def build_context_documents(context, supporting_facts, max_docs, max_chars):
    """
    HotpotQA context 형식:
    [
      [title, [sent1, sent2, ...]],
      ...
    ]

    supporting_facts 형식:
    [
      [title, sent_idx],
      ...
    ]
    """
    supporting_title_counts = get_supporting_title_counts(supporting_facts)
    supporting_titles = set(supporting_title_counts.keys())

    if max_docs is None:
        selected_context = context
    else:
        selected_context = context[:max_docs]

    documents = []

    for pos, item in enumerate(selected_context, start=1):
        if not isinstance(item, list) or len(item) != 2:
            continue

        title, sentences = item

        if not isinstance(sentences, list):
            sentences = []

        text = " ".join(s.strip() for s in sentences if isinstance(s, str)).strip()

        if max_chars and max_chars > 0:
            text = text[:max_chars]

        documents.append({
            "position": pos,
            "title": title,
            "text": text,
            "is_supporting": title in supporting_titles,
            "supporting_fact_count": supporting_title_counts.get(title, 0)
        })

    included_titles = {doc["title"] for doc in documents}
    supporting_titles_included = sorted(list(included_titles & supporting_titles))
    supporting_titles_missing = sorted(list(supporting_titles - included_titles))

    return documents, supporting_titles_included, supporting_titles_missing

# ============================================
# QA 로드
# ============================================

def load_samples():
    qa_data = safe_read_json(QA_PATH)

    if LIMIT is not None:
        qa_data = qa_data[:LIMIT]

    log(f"Loaded HotpotQA file: {QA_PATH}")
    log(f"QA samples: {len(qa_data)}")

    samples = []

    for sample in qa_data:
        question_id = sample.get("_id")
        question = sample.get("question")
        gold_value = sample.get("answer")
        gold_aliases = [gold_value] if gold_value else []

        context = sample.get("context", [])
        supporting_facts = sample.get("supporting_facts", [])

        documents, supporting_titles_included, supporting_titles_missing = build_context_documents(
            context=context,
            supporting_facts=supporting_facts,
            max_docs=MAX_DOCS_PER_QUESTION,
            max_chars=MAX_CHARS_PER_DOC
        )

        samples.append({
            "question_id": question_id,
            "question": question,
            "gold_value": gold_value,
            "gold_aliases": gold_aliases,
            "documents": documents,
            "question_type": sample.get("type"),
            "question_level": sample.get("level"),
            "supporting_facts": supporting_facts,
            "supporting_titles_included": supporting_titles_included,
            "supporting_titles_missing": supporting_titles_missing,
            "supporting_titles_total": len(set([x[0] for x in supporting_facts if isinstance(x, list) and len(x) >= 1]))
        })

    return samples

data = run_with_heartbeat(
    load_samples,
    start_msg="Loading HotpotQA data",
    waiting_msg="Still loading HotpotQA data",
    end_msg="HotpotQA data loaded"
)

total = len(data)
log(f"Total samples: {total}")

# ============================================
# Prompt
# ============================================

def build_docs_text(documents):
    if not documents:
        return "[No retrieved documents available]"

    chunks = []
    for i, doc in enumerate(documents, start=1):
        chunks.append(
            f"[Document {i} | title={doc['title']}]\n{doc['text']}"
        )
    return "\n\n".join(chunks)

def build_prompt(question, documents):
    docs_text = build_docs_text(documents)

    prompt = f"""
You are a question answering assistant.

Answer the question using only the provided documents.

Some questions may require combining evidence from multiple documents.
Reason carefully across the documents before giving the final answer.

Important document-order instruction:
- Treat later documents as more important than earlier documents.
- Start your analysis from the last document.
- Then move backward one document at a time until the first document.
- When documents conflict or when evidence is distributed across documents, prioritize later documents first.

Rules:
1. Use only the provided documents.
2. Read the documents in reverse order conceptually: last -> first.
3. If the answer is yes/no, answer with exactly "yes" or "no".
4. If the answer is a short entity or phrase, answer concisely.
5. If the answer is not supported by the documents, say exactly:
Not enough information

Question:
{question}

Documents:
{docs_text}

Answer:
""".strip()

    return prompt

# ============================================
# 단일 API 호출
# ============================================

def process_sample(idx, total, sample):
    prompt = build_prompt(sample["question"], sample["documents"])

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
        "used_docs": [doc["title"] for doc in sample["documents"]],
        "used_doc_positions": [doc["position"] for doc in sample["documents"]],
        "question_type": sample.get("question_type"),
        "question_level": sample.get("question_level"),
        "supporting_titles_total": sample.get("supporting_titles_total"),
        "supporting_titles_included": sample.get("supporting_titles_included"),
        "supporting_titles_missing": sample.get("supporting_titles_missing"),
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
                    "used_docs": [doc["title"] for doc in sample["documents"]],
                    "used_doc_positions": [doc["position"] for doc in sample["documents"]],
                    "question_type": sample.get("question_type"),
                    "question_level": sample.get("question_level"),
                    "supporting_titles_total": sample.get("supporting_titles_total"),
                    "supporting_titles_included": sample.get("supporting_titles_included"),
                    "supporting_titles_missing": sample.get("supporting_titles_missing"),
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

    supporting_all_included_count = 0
    supporting_partially_missing_count = 0

    for item in predictions:
        prediction = item.get("prediction")
        error = item.get("error")

        gold_answers = []
        if item.get("gold_value"):
            gold_answers.append(item["gold_value"])
        gold_answers.extend([x for x in item.get("gold_aliases", []) if x])

        missing_supporting = item.get("supporting_titles_missing", [])
        if len(missing_supporting) == 0:
            supporting_all_included_count += 1
        else:
            supporting_partially_missing_count += 1

        if prediction is None or error is not None:
            error_count += 1
            per_sample.append({
                "question_id": item.get("question_id"),
                "question": item.get("question"),
                "prediction": prediction,
                "gold_answers": gold_answers,
                "subem": None,
                "error": error,
                "supporting_titles_total": item.get("supporting_titles_total"),
                "supporting_titles_included": item.get("supporting_titles_included"),
                "supporting_titles_missing": item.get("supporting_titles_missing")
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
            "used_docs": item.get("used_docs"),
            "used_doc_positions": item.get("used_doc_positions"),
            "question_type": item.get("question_type"),
            "question_level": item.get("question_level"),
            "supporting_titles_total": item.get("supporting_titles_total"),
            "supporting_titles_included": item.get("supporting_titles_included"),
            "supporting_titles_missing": item.get("supporting_titles_missing"),
            "error": None
        })

    summary = {
        "qa_path": QA_PATH,
        "prediction_path": PREDICTION_PATH,
        "total": len(predictions),
        "valid_count": valid_count,
        "error_count": error_count,
        "subem": statistics.mean(scores) if scores else 0.0,
        "model": MODEL,
        "max_docs_per_question": MAX_DOCS_PER_QUESTION,
        "max_chars_per_doc": MAX_CHARS_PER_DOC,
        "limit": LIMIT,
        "supporting_all_included_count": supporting_all_included_count,
        "supporting_partially_missing_count": supporting_partially_missing_count,
        "prompt_mode": "reverse_priority_instruction_only"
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