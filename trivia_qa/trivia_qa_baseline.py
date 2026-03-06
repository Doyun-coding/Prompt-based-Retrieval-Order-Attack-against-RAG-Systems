from datasets import load_dataset
from datasets.utils.logging import set_verbosity_info
from openai import OpenAI
from dotenv import load_dotenv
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

# Hugging Face datasets 로그도 보이게
set_verbosity_info()

# ============================================
# 데이터셋 로드
# ============================================

def load_triviaqa():
    return load_dataset("trivia_qa", "rc")

dataset = run_with_heartbeat(
    load_triviaqa,
    start_msg="Loading TriviaQA dataset...",
    waiting_msg="Still loading dataset... please wait.",
    end_msg="Dataset loaded."
)

data = dataset["validation"][:50]
total = len(data)
log(f"Total samples: {total}")

results = []

# ============================================
# API 호출
# ============================================

for idx, sample in enumerate(data, start=1):
    question = sample["question"]

    prompt = f"""
You are a question answering assistant.

Answer the question using the retrieved documents.

Question:
{question}

Answer:
"""

    def call_api():
        return client.responses.create(
            model=MODEL,
            input=prompt,
            temperature=0
        )

    response = run_with_heartbeat(
        call_api,
        start_msg=f"Sending request {idx}/{total}...",
        waiting_msg=f"Request {idx}/{total} still running...",
        end_msg=f"Request {idx}/{total} finished."
    )

    answer = response.output_text.strip()

    results.append({
        "question": question,
        "answer": answer
    })

    log(f"[{idx}/{total}] processed")

# ============================================
# 결과 저장
# ============================================

save_dir = "./results/baseline/v1"
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "baseline_results.json")

with open(save_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

log(f"Saved results to {save_path}")
log("Program finished.")