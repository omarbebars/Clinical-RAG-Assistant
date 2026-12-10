"""Step 3: score the RAG system on eval/questions.json.

For each question: is the passage with the answer among the retrieved chunks (retrieval hit),
and is the generated answer correct. Answers are graded by a larger model (JUDGE_MODEL) against
the reference answer. Questions with no reference are not in the book: the correct behaviour is
to refuse. Writes results/eval_results.csv and prints a summary.
"""
import csv
import json
import os

import chromadb
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

from rag import COLLECTION, DB_PATH, answer, found, is_refusal, retrieve

JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_PROMPT = """You grade answers to questions about a nursing case-study textbook.
Question: {question}
Reference answer: {reference}
Answer to grade: {answer}
Is the answer correct, meaning it agrees with the reference on the key facts? Extra correct
detail is fine. Reply with one word: CORRECT or INCORRECT."""


def parse_verdict(text):
    return text.strip().upper().startswith("CORRECT")


def judge(llm, q, ans):
    reply = llm.chat.completions.create(
        model=JUDGE_MODEL, temperature=0,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(answer=ans, **q)}],
    )
    return parse_verdict(reply.choices[0].message.content)


def main():
    load_dotenv(".env")
    llm = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=8)  # free tier: 8000 tokens per minute
    collection = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
    openai_client = OpenAI()
    with open("eval/questions.json", encoding="utf-8") as f:
        questions = json.load(f)

    rows = []
    for q in questions:
        chunks = retrieve(collection, openai_client, q["question"])
        ans = ""
        for _ in range(2):  # the model now and then returns an empty answer; retry once
            ans = ans or answer(llm, q["question"], chunks).choices[0].message.content.strip()
        in_book = q["reference"] is not None
        rows.append({
            "id": q["id"], "in_book": in_book, "question": q["question"],
            "retrieval_hit": found(q["evidence"], [c["text"] for c in chunks]) if in_book else "",
            "correct": judge(llm, q, ans) if in_book else is_refusal(ans),
            "answer": ans, "sources": " | ".join(c["source"] for c in chunks),
        })
        print(f"{q['id']:3d} correct={rows[-1]['correct']!s:5}  {q['question']}")

    os.makedirs("results", exist_ok=True)
    with open("results/eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    book = [r for r in rows if r["in_book"]]
    out = [r for r in rows if not r["in_book"]]
    print(f"\nRetrieval: answer passage in top 5 for {sum(r['retrieval_hit'] for r in book)}/{len(book)}")
    print(f"Answers correct (in the book): {sum(r['correct'] for r in book)}/{len(book)}")
    print(f"Refused (not in the book): {sum(r['correct'] for r in out)}/{len(out)}")


if __name__ == "__main__":
    main()
