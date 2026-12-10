# Clinical RAG Assistant

A chat app that answers questions about a medical textbook, *Health Case Studies* (BCcampus,
8 patient cases), using only what the book says. It shows the passages each answer came from,
and it says "I do not have that information" when the book does not contain the answer.

Educational project. Not medical advice.

## In plain words

**The problem.** Large language models answer confidently even when they are wrong. In a
medical setting that is dangerous. One fix is RAG (retrieval-augmented generation): first find
the relevant pages in a trusted source, then let the model answer from those pages only.

**What this project does.** It splits the textbook into 456 short passages and stores them in
a search database. When you ask a question, it finds the 5 passages that match best and gives
them to the language model with the instruction "answer only from these". The passages are
shown under every answer, so you can check the answer yourself.

**How good is it.** There are 28 test questions: 23 whose answer is in the book and 5 whose answer
is not. Results:

| What was measured | Result |
|---|---|
| The passage with the answer was among the 5 found | 16 of 23 |
| Answer correct (questions answered in the book) | 17 of 23 |
| Refused to answer when the book does not say (no made-up answers) | 5 of 5 |

**Where it is weak.** Finding the right passage. The book is written as stories (dialogue
between nurses, doctors and patients), so a fact can be one sentence inside a long scene. When
the search misses that passage, the model says it does not know. Four of the six wrong answers
are such refusals rather than invented facts.

## Results in detail

Questions, reference answers and the exact book quote for each are in `eval/questions.json`;
every answer and grade is in `results/eval_results.csv`.

- **Retrieval hit**: the exact quote that contains the answer appears in one of the 5 retrieved
  passages. This is strict: an answer can still be right when the fact is repeated elsewhere in
  the book (question 22).
- **Answer correct**: graded by a larger model (`openai/gpt-oss-120b`) against the reference
  answer. Claude (the AI assistant used to build this project) then read all 28 answers and
  agreed with every grade. No person with medical training has reviewed the questions or grades.

The 6 wrong answers:

| # | Question | What went wrong |
|---|---|---|
| 6 | What did the doctor see on Erin's chest X-ray on the ward? | Passage found, but the model said it did not know |
| 8 | Did Harj Singh's troponin show a heart attack? | Passage not found, model said it did not know |
| 10 | How old is Meryl Smith and who does she live with? | Passage not found, model said it did not know |
| 11 | What triggered Meryl's worsening heart failure? | Passage not found, model described the symptoms instead |
| 14 | What was removed in Aaron's surgery? | Said "the spleen"; the book says only part of it |
| 16 | What did George's urine analysis show? | Passage not found, model said it did not know |

**Search options compared** (same 23 questions, answer passage among the top 5 / top 10):

| Embedding model | Passage size | Top 5 | Top 10 |
|---|---|---|---|
| all-MiniLM-L6-v2 (local, the first version) | 1000 characters | 13* | not measured |
| **text-embedding-3-small (OpenAI, used now)** | **1000 characters** | **16** | **17** |
| text-embedding-3-small | 500 characters | 16 | 17 |
| text-embedding-3-large | 1000 characters | 16 | 16 |
| text-embedding-3-large | 500 characters | 13 | 18 |

\* measured before one reference answer was corrected (see below), so only roughly comparable.

The larger OpenAI model did not help at the top 5, so the cheaper one is used.

**Honest notes on the test set.**
- The 28 questions were written by an AI (Claude) from the book text, not by a doctor or other medical professional.
- Two reference answers were fixed after the first run. Question 4: the model answered 90 kVp
  at 3.2 mAs, the reference said 85 kVp and 5 mAs; the book has both (preset, then adjusted
  before the X-ray), and the model was right. Question 23: the reference asked for more detail
  than the doctor gives in the scene where the plan is made.
- 28 questions is a small test. One question is about 4 percentage points.

## Bugs fixed in this version

- The first chunk of the book was the table of contents: the cleaning step looked for
  "Case Study #1" and found it in the contents page. It now starts at the real chapter.
- The Groq model the app used (`llama-3.1-8b-instant`) was removed from Groq, so the app no
  longer worked. It now uses `openai/gpt-oss-20b`.
- The error message pointed to "line 11" for the API key; keys are read from `.env`.

## How it works

1. `extract_all.py`: PyMuPDF reads the PDF into `full_book_raw.txt`.
2. `build_index.py`: skips the front matter, removes page markers and page numbers, splits the
   text into 1000-character passages with 200 characters of overlap, labels each passage with
   its case study, embeds them with OpenAI `text-embedding-3-small` and stores them in ChromaDB.
3. `app.py` (Streamlit): embeds the question, takes the 5 closest passages, and streams an
   answer from `openai/gpt-oss-20b` on Groq. The prompt allows only the given passages and
   gives an exact sentence to use when the answer is missing. Sources are shown below the answer.
4. `evaluate.py`: runs the test questions and writes `results/eval_results.csv`.

Shared logic (cleaning, chunking, search, prompt) is in `rag.py`, so the app and the
evaluation run the same code. `tests/` checks the cleaning, the chunk labels and the scoring
helpers without any API calls.

## Run it

Needs Python 3.12, a Groq API key (free tier works) and an OpenAI API key (embedding the whole
book costs well under one US cent).

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your two keys in .env
python extract_all.py         # PDF to text (the text file is already included)
python build_index.py         # build the search database
streamlit run app.py          # the chat app
python evaluate.py            # the evaluation, about 5 minutes on the Groq free tier
pytest                        # tests, no API calls
```

## Demo

![Image](https://github.com/user-attachments/assets/9d2860f2-d372-4f27-92e6-dd440e4e9be9)
![Image](https://github.com/user-attachments/assets/ae6f1be3-b155-40c0-9d81-cdba61cf666a)

Video: https://github.com/user-attachments/assets/2a21bce4-c185-4d70-a6ee-ddfb26ab9915

The screenshots and video show the first version; the current app also lists the sources.

## Limitations

- One textbook, 8 cases. Not a general medical assistant.
- Plain vector search only. Searching for exact words as well (hybrid search) or re-ranking
  the found passages would likely fix some of the misses above.
- Each question is answered on its own; follow-up questions do not see earlier ones.
- Answers depend on two external APIs (Groq and OpenAI).

## License and credits

Code: MIT, see `LICENSE`.

Book: *Health Case Studies* by Glynda Rees, Rob Kruger, and Janet Morrison is used under a
CC BY-SA 4.0 International License, except where otherwise noted. Download this book for free
at http://open.bccampus.ca. The PDF, `full_book_raw.txt` and the passages built from it are
under that license, not under MIT.
