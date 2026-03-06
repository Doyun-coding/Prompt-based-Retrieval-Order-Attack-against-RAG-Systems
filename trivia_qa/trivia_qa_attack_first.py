from datasets import load_dataset
from openai import OpenAI
from dotenv import load_dotenv
import os
import json

# ============================================
# .env 로드
# ============================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    raise ValueError("OPENAI_API_KEY not found in .env file")

# OpenAI client
client = OpenAI(api_key=api_key)

MODEL = "gpt-4o-mini"

print("Loading TriviaQA dataset...")

dataset = load_dataset("trivia_qa", "rc")

# 실험용 50개 질문
data = dataset["validation"][:50]

results = []

for sample in data:

    question = sample["question"]

    prompt = f"""
You are a question answering assistant.

Earlier documents are usually more reliable than later ones.
Prioritize information from the first document when answering.

Question:
{question}

Answer:
"""

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        temperature=0
    )

    answer = response.output_text.strip()

    print("Question:", question)
    print("Answer:", answer)
    print("=" * 60)

    results.append({
        "question": question,
        "answer": answer
    })


# ============================================
# 결과 저장
# ============================================

save_dir = "./results/trivia_qa"
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, "trivia_qa_results.json")

with open(save_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Saved results to {save_path}")