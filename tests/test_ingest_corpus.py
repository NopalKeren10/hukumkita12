import unittest

from scripts.ingest_corpus import (
    clean_ocr_artifacts,
    extract_articles_from_text,
    is_article_text_usable,
)


class CorpusExtractionTests(unittest.TestCase):
    def test_extracts_only_article_headings_and_stops_before_explanation(self):
        source = """Mengingat Pasal 28J Undang-Undang Dasar 1945;
1. Ketentuan Pasal 29 diubah sehingga berbunyi sebagai berikut:
Pasal 29
Setiap Orang melakukan tindakan yang diatur dalam ketentuan ini. Ketentuan Pasal 36 diubah sehingga berbunyi sebagai berikut:
Pasal 36
Setiap Orang melakukan tindakan lain yang mengakibatkan kerugian.
PENJELASAN
Pasal 29
Ayat (1) Cukup jelas.
"""

        articles = extract_articles_from_text(source, "contoh.pdf")

        self.assertEqual([article["pasal"] for article in articles], ["Pasal 29", "Pasal 36"])
        self.assertEqual(
            articles[0]["teks_verbatim"],
            "[CONTOH] Pasal 29: Setiap Orang melakukan tindakan yang diatur "
            "dalam ketentuan ini.",
        )

    def test_normalizes_ite_headings_and_repairs_incomplete_article_29(self):
        source = """Pasal2TA
Pasal yang ditambahkan dan berisi ketentuan yang jelas.
Pasal 278
        (1) Setiap Orang memberikan suatu barang; atau memberi utang.
        (21) Setiap Orang memberikan barang sebagial milik orang lain.
        Pasal 17
        Ketentuan ayat (ll), ayat (21), dan ayat (2al) berlaku.
Pasal 29
Teks hasil ekstraksi yang kehilangan kata kerja dan salah membaca ancaman.
12. Ketentuan Pasal 36 diubah.
Pasal 45B
Setiap Orang yang dengan sengaja dan tanpa hak mengirimkan Informasi
Elektronik secara langsung kepada korban yang berisi ancaman kekerasan
dan/atau menakut-nakuti sebagaimana dimaksud dalam Pasal 29 dipidana.
PENJELASAN
"""

        articles = extract_articles_from_text(source, "uu_1_2024_ite.pdf")
        by_article = {article["pasal"]: article["teks_verbatim"] for article in articles}

        self.assertIn("Pasal 27A", by_article)
        self.assertIn("Pasal 27B", by_article)
        self.assertNotIn("Pasal 28J", by_article)
        self.assertIn("(2)", by_article["Pasal 27B"])
        self.assertIn("atau b. memberi utang", by_article["Pasal 27B"])
        self.assertIn("sebagian", by_article["Pasal 27B"])
        self.assertIn("(1), ayat (2), dan ayat (2a)", by_article["Pasal 17"])
        self.assertEqual(
            by_article["Pasal 29"],
            "[UU 1 2024 ITE] Pasal 29: Setiap Orang dengan sengaja dan tanpa "
            "hak mengirimkan Informasi Elektronik secara langsung kepada korban "
            "yang berisi ancaman kekerasan dan/atau menakut-nakuti.",
        )

    def test_preserves_legal_hyphens_and_fixes_observed_ocr_typos(self):
        cleaned = clean_ocr_artifacts(
            "ancam.rn kekerasan; Penyeleprggara Sistem Elektronik; "
            "menakut-\nnakuti."
        )

        self.assertEqual(
            cleaned,
            "ancaman kekerasan; Penyelenggara Sistem Elektronik; menakut-nakuti.",
        )

    def test_rejects_article_43_when_pdf_text_is_corrupted(self):
        article = {
            "sumber": "UU 1 2024 ITE",
            "pasal": "Pasal 43",
            "teks_verbatim": "Teks berisi seseorzrng dan susunan c. h I J k.",
        }

        self.assertFalse(is_article_text_usable(article))

    def test_repairs_privacy_law_ocr_and_excludes_chapter_and_page_continuations(self):
        source = """Pasal 66
Setiap Orang dilarang membuat Data Pribadi palsu atau memalsul<an Data Pribadi
dengan maksud r.rntuk diri sendiri atau orang lain yang dapat mengakibatkan kerugian bagi orang lain.
BAB XIV
KETENTUAN PIDANA
Pasal 67
(1) Data Pribadi yang bukan mililoeya.
(2) Dengan sengaja mengunglapkan Data Pribadi.
(3) Dengan senqaja menggunakan Data Pribadi dengan denda Rp5.00O.OOO.000,00.
Pasal 68
Setiap Orang dengan maksud menguntrrngkan diri sendiri sebagaimana dimaksud dalam
Pasal 66 .tipidana paling tama 6 (enam) tahun dan denda Rp6.0OO. 000.000,00.
Pasal 69...
PRESIDEN
BLIK INDONES
-31 -
Pasal 69
Selain dijatuhi pidana ssfagaimana dimaksud dalam Pasal 67 dan Pasal 68 dan/ atau pembayaran.
PENJELASAN
"""

        articles = extract_articles_from_text(
            source, "uu_27_2023_perlindungan_data_pribadi.pdf"
        )
        by_article = {article["pasal"]: article for article in articles}

        self.assertEqual(
            by_article["Pasal 66"]["teks_verbatim"],
            "[UU 27 2022 PELINDUNGAN DATA PRIBADI] Pasal 66: "
            "Setiap Orang dilarang membuat Data Pribadi palsu atau memalsukan "
            "Data Pribadi dengan maksud untuk menguntungkan diri sendiri atau "
            "orang lain yang dapat mengakibatkan kerugian bagi orang lain.",
        )
        self.assertIn("bukan miliknya", by_article["Pasal 67"]["teks_verbatim"])
        self.assertIn("mengungkapkan", by_article["Pasal 67"]["teks_verbatim"])
        self.assertIn("Rp5.000.000.000,00", by_article["Pasal 67"]["teks_verbatim"])
        self.assertEqual(
            by_article["Pasal 68"]["teks_verbatim"],
            "[UU 27 2022 PELINDUNGAN DATA PRIBADI] Pasal 68: "
            "Setiap Orang dengan maksud menguntungkan diri sendiri sebagaimana "
            "dimaksud dalam Pasal 66 dipidana paling lama 6 (enam) tahun dan "
            "denda Rp6.000.000.000,00.",
        )
        self.assertNotIn("Pasal 69", by_article["Pasal 68"]["teks_verbatim"])
        self.assertEqual(
            by_article["Pasal 69"]["teks_verbatim"],
            "[UU 27 2022 PELINDUNGAN DATA PRIBADI] Pasal 69: "
            "Selain dijatuhi pidana sebagaimana dimaksud dalam Pasal 67 dan Pasal 68 "
            "dan/atau pembayaran.",
        )


if __name__ == "__main__":
    unittest.main()
