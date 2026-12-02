"""Ask questions about a document.

Examples:
    python qa.py sample_docs/library_guide.txt "How many books can I borrow?"
    python qa.py sample_docs/library_guide.txt              # interactive mode
    python qa.py sample_docs/library_guide.txt "late fee?" --retrieval-only   # no API key needed
"""

import argparse

from llm import LLMError, ask_gemini
from retrieval import load_document, rank_chunks, split_into_chunks

NOT_FOUND = "I can't find this in the document."

SYSTEM_INSTRUCTION = f"""You answer questions about a document using ONLY the numbered passages you are given.
Rules:
- Use only information from the passages. Do not use outside knowledge.
- Cite the passage numbers you used in square brackets, for example [1] or [2][3].
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}
- Keep the answer short and clear."""


def build_prompt(question, passages):
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))
    return f"Passages:\n\n{numbered}\n\nQuestion: {question}"


def answer_question(question, chunks, llm, top_k=3):
    """Find the best passages, then ask the model to answer from them only.

    `llm` is any function that takes (prompt, system_instruction) and returns text.
    Returns (answer, passages_used).
    """
    ranked = rank_chunks(question, chunks, top_k=top_k)
    if not ranked:
        # Nothing in the document shares a word with the question: don't spend an API call.
        return NOT_FOUND, []
    passages = [chunk for chunk, _score in ranked]
    return llm(build_prompt(question, passages), SYSTEM_INSTRUCTION), passages


def retrieval_only_llm(prompt, system_instruction):
    return "(retrieval only: the model was not called)"


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a .txt, .md or .pdf document.")
    parser.add_argument("document", help="path to the document")
    parser.add_argument("question", nargs="?", help="your question (leave empty for interactive mode)")
    parser.add_argument("--top-k", type=int, default=3, help="how many passages to give the model")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="only show the passages that were found, without calling the model")
    args = parser.parse_args()

    chunks = split_into_chunks(load_document(args.document))
    print(f"Loaded {args.document}: {len(chunks)} passages")
    llm = retrieval_only_llm if args.retrieval_only else ask_gemini

    def run(question):
        try:
            answer, passages = answer_question(question, chunks, llm, top_k=args.top_k)
        except LLMError as error:
            print(f"\nError: {error}")
            return
        print(f"\nAnswer: {answer}")
        if passages:
            print("\nPassages used:")
            for i, text in enumerate(passages, start=1):
                print(f"  [{i}] {text}")

    if args.question:
        run(args.question)
    else:
        print("Ask a question (press Enter on an empty line to quit).")
        while True:
            question = input("\n> ").strip()
            if not question:
                break
            run(question)


if __name__ == "__main__":
    main()
