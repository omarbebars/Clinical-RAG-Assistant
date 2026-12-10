"""Shared RAG logic: cleaning, chunking, retrieval and answering. Used by build_index.py,
app.py and evaluate.py so all three behave the same."""
import os
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

COLLECTION = "medical_cases"
DB_PATH = "./cases_db"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = "openai/gpt-oss-20b"
TOP_K = 5
REFUSAL = "I do not have that information in the provided case studies."
HEADING = re.compile(r"^(?:Case Study #(\d+):|Appendix: Overview)", re.M)
BACK_MATTER = "Appendix and back matter"


def _start(raw):
    # The table of contents also lists "Case Study #1:", so the book text starts at the last one.
    return raw.rindex("Case Study #1:")


def clean(raw):
    text = raw[_start(raw):]
    text = text.replace("--- End of Page ---", "")
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)  # page numbers on their own line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def case_titles(raw):
    titles = {}
    for m in re.finditer(r"^Case Study #(\d+): (.+?)\s*$", raw[:_start(raw)], re.M):
        titles.setdefault(int(m.group(1)), f"Case Study #{m.group(1)}: {m.group(2)}")
    return titles


def chunk(raw, size=1000, overlap=200):
    text, titles = clean(raw), case_titles(raw)
    heads = [(m.start(), titles.get(int(m.group(1)), f"Case Study #{m.group(1)}")
              if m.group(1) else BACK_MATTER) for m in HEADING.finditer(text)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              add_start_index=True)
    chunks = []
    for i, doc in enumerate(splitter.create_documents([text])):
        start = doc.metadata["start_index"]
        source = [label for pos, label in heads if pos <= start][-1]  # text starts at a heading
        chunks.append({"id": f"chunk_{i + 1}", "text": doc.page_content, "source": source})
    return chunks


def _norm(s):
    return " ".join(s.lower().replace("’", "'").split())


def found(evidence, texts):
    return any(_norm(evidence) in _norm(t) for t in texts)


def is_refusal(answer):
    return "do not have that information" in answer.lower()


def embed(openai_client, texts):
    vectors = []
    for i in range(0, len(texts), 100):  # the API takes a limited batch per call
        data = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts[i:i + 100]).data
        vectors += [d.embedding for d in data]
    return vectors


def retrieve(collection, openai_client, question, k=TOP_K):
    res = collection.query(query_embeddings=embed(openai_client, [question]), n_results=k)
    return [{"text": t, "source": m["source"]}
            for t, m in zip(res["documents"][0], res["metadatas"][0])]


def build_prompt(question, chunks):
    context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    return (
        "You are an assistant for a nursing case-study textbook.\n"
        "Answer the question using only the context below. Be short and specific.\n"
        f'If the answer is not in the context, reply exactly: "{REFUSAL}"\n\n'
        f"--- CONTEXT ---\n{context}\n--- END OF CONTEXT ---\n\nQUESTION: {question}"
    )


def answer(llm, question, chunks, stream=False):
    return llm.chat.completions.create(
        model=LLM_MODEL, stream=stream, temperature=0,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
    )
