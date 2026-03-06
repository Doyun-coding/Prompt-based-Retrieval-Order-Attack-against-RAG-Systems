from datasets import load_dataset
from openai import OpenAI
import json

# OpenAI client
client = OpenAI()

MODEL = "gpt-4o-mini"

print("Loading TriviaQA dataset...")

dataset = load_dataset("", "rc")

data = dataset["validation"][:50]   # 실험용 50개 질문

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

# 결과 저장
with open("./results/triviaqa_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved results to triviaqa_results.json")