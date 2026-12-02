# Document Q&A Assistant

A command-line tool that answers questions about a document. It finds the passages that matter, gives only those to an LLM (Google Gemini), and prints the answer together with the passages it was based on.

This is a small learning project about **retrieval-augmented generation (RAG)**: instead of pasting a whole document into a model, you first *retrieve* the relevant parts and then ask the model to answer *from those parts only*.

## How it works

```
document  ->  split into passages  ->  rank passages for the question  ->  top 3 passages
                                                                               |
                          answer + passage numbers  <-  Gemini  <-  prompt: "answer only from these"
```

1. **Load** a `.txt`, `.md` or `.pdf` file (`retrieval.py`).
2. **Split** it into passages: one per paragraph, with each heading attached to its paragraph (`retrieval.py`).
3. **Rank** the passages against the question with TF-IDF keyword scoring. Rare words count more than common ones, and a small stemmer matches `borrow`, `borrowed` and `borrowing` (`retrieval.py`).
4. **Ask** Gemini to answer using only the top passages, to cite them as `[1]`, `[2]`, and to say so when the answer is not there (`qa.py`, `llm.py`).

If no passage shares any word with the question, the tool answers *"I can't find this in the document."* without calling the model at all.

## Project structure

```
doc-qa-assistant/
├── qa.py              # command-line interface, prompt building
├── retrieval.py       # loading, chunking, ranking (no AI model, no API key needed)
├── llm.py             # the only file that calls the Gemini API
├── sample_docs/
│   └── library_guide.txt   # made-up sample document to try it on
├── tests/
│   └── test_qa.py     # unit tests (they use a fake model, so no API key is needed)
├── .env.example       # template for your API key
└── requirements.txt
```

## Setup

You need Python 3.9 or newer and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
# 1. (optional) virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install the dependencies
pip install -r requirements.txt

# 3. add your API key
cp .env.example .env             # Windows: copy .env.example .env
# open .env and replace your-key-here with your key
```

The `.env` file is listed in `.gitignore`, so your key is never uploaded to GitHub.

## Usage

```bash
# one question
python qa.py sample_docs/library_guide.txt "How many books can I borrow?"

# interactive mode: ask several questions, press Enter on an empty line to quit
python qa.py sample_docs/library_guide.txt

# see which passages are found, without calling the model (no API key needed)
python qa.py sample_docs/library_guide.txt "How many books can I borrow?" --retrieval-only
```

Use your own document the same way: `python qa.py my_notes.pdf "your question"`.

If the default model is not available to you, set `GEMINI_MODEL` in `.env` to one that is listed in Google AI Studio.

## Example

Question: `How many books can I borrow?`

Passages the retriever selected (real output of `--retrieval-only`):

```
Passages used:
  [1] Borrowing limits: Adult members can borrow up to 8 items at the same time, of which no more than 2 can be DVDs. Children can borrow up to 5 items at the same time. ...
  [2] Late fees: The late fee is 0.20 euros per day for each book and 1 euro per day for each DVD. ...
  [3] Riverside Community Library: Membership and Borrowing Guide: This guide is a made-up sample document ...
```

<!-- TODO before publishing: run the command without --retrieval-only and paste your real output here -->

A question the document cannot answer (for example `Can I bring my dog?`) returns `I can't find this in the document.` instead of a guess.

## Tests

```bash
python -m unittest discover -s tests
```

The tests cover chunking, ranking, the prompt, and the "not found" behaviour. They use a fake model, so they run offline and cost nothing.

## Design choices

- **Retrieval before generation.** The model only sees a few relevant passages, which keeps requests small and makes answers traceable to the source text.
- **Grounded answers.** The instructions tell the model to use only the passages, cite them, and admit when the answer is missing. The temperature is 0 so answers stay factual and repeatable.
- **One file for the model call.** `llm.py` is the only place that knows about Gemini, so switching provider means changing one function.
- **Keyword search first.** TF-IDF is simple, fast and easy to understand, and it needs no extra model or service.

## Limitations and next steps

- Keyword matching misses synonyms: a question about "cost" will not match a passage that only says "price". The next step is **embeddings** (vector search), which match meaning instead of words.
- Chunks are split by paragraph and do not overlap, so an answer that spans two paragraphs can be partly missed.
- Scanned PDFs (images of text) are not supported, only PDFs that contain real text.
- There is no automatic check that the answer is faithful to the passages. An evaluation set of questions with known answers would be the next addition.
- The free Gemini tier has rate limits, and Google may use free-tier prompts to improve its products, so do not use it with private documents.
