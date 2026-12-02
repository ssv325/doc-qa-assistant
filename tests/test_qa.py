import unittest

from qa import NOT_FOUND, answer_question, build_prompt
from retrieval import load_document, rank_chunks, split_into_chunks, stem, tokenize

TEXT = """Opening hours

The library is open Monday to Friday from 9:00 to 19:00.

Borrowing limits

Adult members can borrow up to 8 items at the same time.

Late fees

The late fee is 0.20 euros per day for each book."""


class RetrievalTests(unittest.TestCase):
    def test_stem_joins_word_forms(self):
        self.assertEqual(stem("borrowed"), stem("borrowing"))
        self.assertEqual(stem("borrows"), "borrow")

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the late fee?"), ["late", "fee"])

    def test_each_heading_stays_with_its_own_paragraph(self):
        chunks = split_into_chunks(TEXT, max_chars=100)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(chunks[0].startswith("Opening hours: The library is open"))
        self.assertTrue(chunks[1].startswith("Borrowing limits: Adult members"))
        self.assertTrue(chunks[2].startswith("Late fees: The late fee"))

    def test_long_paragraph_is_split_at_sentences(self):
        text = "First sentence here. Second sentence here. Third sentence here."
        chunks = split_into_chunks(text, max_chars=25)
        self.assertEqual(len(chunks), 3)

    def test_long_paragraph_pieces_keep_the_heading(self):
        text = "Rules\n\nFirst sentence here. Second sentence here."
        chunks = split_into_chunks(text, max_chars=40)
        self.assertEqual(chunks, ["Rules: First sentence here.", "Rules: Second sentence here."])

    def test_rank_puts_relevant_chunk_first(self):
        chunks = split_into_chunks(TEXT, max_chars=100)
        best_chunk, _score = rank_chunks("How many items can I borrow?", chunks)[0]
        self.assertIn("borrow", best_chunk)

    def test_rank_returns_nothing_when_no_word_matches(self):
        chunks = split_into_chunks(TEXT, max_chars=100)
        self.assertEqual(rank_chunks("Who invented the telephone?", chunks), [])

    def test_sample_document_loads(self):
        text = load_document("sample_docs/library_guide.txt")
        self.assertIn("Borrowing limits", text)

    def test_missing_file_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            load_document("does_not_exist.txt")


class AnswerQuestionTests(unittest.TestCase):
    def test_prompt_contains_numbered_passages_and_question(self):
        prompt = build_prompt("Why?", ["first passage", "second passage"])
        self.assertIn("[1] first passage", prompt)
        self.assertIn("[2] second passage", prompt)
        self.assertIn("Question: Why?", prompt)

    def test_model_receives_the_relevant_passage(self):
        seen = {}

        def fake_llm(prompt, system_instruction):
            seen["prompt"] = prompt
            return "Up to 8 items [1]."

        chunks = split_into_chunks(TEXT, max_chars=100)
        answer, passages = answer_question("How many items can I borrow?", chunks, fake_llm)
        self.assertEqual(answer, "Up to 8 items [1].")
        self.assertIn("borrow up to 8 items", seen["prompt"])
        self.assertTrue(passages)

    def test_model_is_not_called_when_nothing_matches(self):
        def fake_llm(prompt, system_instruction):
            raise AssertionError("the model should not be called")

        chunks = split_into_chunks(TEXT, max_chars=100)
        answer, passages = answer_question("Who invented the telephone?", chunks, fake_llm)
        self.assertEqual(answer, NOT_FOUND)
        self.assertEqual(passages, [])


if __name__ == "__main__":
    unittest.main()
