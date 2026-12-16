import unittest

from core.orchestrator import ensure_conclusion


class EnsureConclusionTests(unittest.TestCase):
    def test_extracts_one_markdown_conclusion_and_removes_it_from_analysis(self):
        source = (
            "- **Dasar Konstitusi:** Hak yang relevan.\n\n"
            "- **Kesimpulan Singkat:** Pasal 278 mengatur ancaman pidana.\n\n"
            "Kesimpulan Singkat:\n"
            "- **Kesimpulan Singkat:** Pasal 278 mengatur ancaman pidana."
        )

        analysis, conclusion = ensure_conclusion(source)

        self.assertEqual(analysis, "- **Dasar Konstitusi:** Hak yang relevan.")
        self.assertEqual(conclusion, "Pasal 278 mengatur ancaman pidana.")
        self.assertNotIn("Kesimpulan", analysis)

    def test_fallback_does_not_append_conclusion_to_analysis(self):
        source = "Pasal tersebut relevan. Unsurnya perlu dibuktikan."

        analysis, conclusion = ensure_conclusion(source)

        self.assertEqual(analysis, source)
        self.assertEqual(conclusion, source)


if __name__ == "__main__":
    unittest.main()
