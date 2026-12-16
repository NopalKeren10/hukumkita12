import os
import re
import sys
import json
import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pypdf import PdfReader

RAW_DIR = "data/raw"
JSON_PATH = "data/processed/korpus_hukum.json"
SOURCE_NAME_ALIASES = {
    "UU 27 2023 PERLINDUNGAN DATA PRIBADI": "UU 27 2022 PELINDUNGAN DATA PRIBADI",
}


def normalize_source_ocr_artifacts(text: str, document_name: str) -> str:
    if document_name == "UU 27 2023 PERLINDUNGAN DATA PRIBADI":
        ocr_fixes = {
            "memalsul<an": "memalsukan",
            "r.rntuk": "untuk menguntungkan",
            "mililoeya": "miliknya",
            "mengunglapkan": "mengungkapkan",
            "senqaja": "sengaja",
            "menguntrrngkan": "menguntungkan",
            "menguntrrkan": "menguntungkan",
            ".tipidana": "dipidana",
            "paling tama": "paling lama",
            "Rp5.00O.OOO.000,00": "Rp5.000.000.000,00",
            "Rp6.0OO. 000.000,00": "Rp6.000.000.000,00",
            "ssfagaimana": "sebagaimana",
            "dan/ atau": "dan/atau",
        }
        for incorrect, corrected in ocr_fixes.items():
            text = text.replace(incorrect, corrected)
        return text

    if document_name != "UU 1 2024 ITE":
        return text

    ocr_heading_fixes = {
        "Pasal2TA": "Pasal 27A",
        "Pasal 278": "Pasal 27B",
        "Pasal 168": "Pasal 16B",
        "Pasal 4OA": "Pasal 40A",
    }
    for incorrect, corrected in ocr_heading_fixes.items():
        text = re.sub(
            rf"(?im)^[ \t]*{re.escape(incorrect)}[ \t]*$",
            corrected,
            text,
        )
    text = re.sub(r"(?i)\bl2l\b", "(2)", text)
    text = re.sub(
        r"\((\d+[a-z]?)[lI1]\)?(?=[)\s,.;])",
        r"(\1)",
        text,
    )
    text = re.sub(r"\([lI]l\)?(?=[)\s,.;])", "(1)", text)
    text = text.replace("sebagial", "sebagian")
    text = re.sub(
        r"\batau\s+memberi utang\b",
        "atau b. memberi utang",
        text,
    )
    return text


def is_article_text_usable(article: dict[str, str]) -> bool:
    if (
        article.get("sumber") == "UU 1 2024 ITE"
        and article.get("pasal") == "Pasal 43"
    ):
        known_extraction_artifacts = (
            "seseorzrng",
            "c. h I J k.",
            "TYansaksi",
        )
        return not any(
            artifact in article["teks_verbatim"]
            for artifact in known_extraction_artifacts
        )
    return True


def amendment_instruction_positions(
    text: str, section_boundary: re.Pattern[str]
) -> list[int]:
    instruction_start = re.compile(
        r"(?im)^[ \t]*(?:(?:\d+[.)]?[ \t]+)?"
        r"(?:Di antara|Penjelasan|Ketentuan))\b|"
        r"(?<=[.!?])[ \t]+(?:\d+[.)]?[ \t]+)?"
        r"(?:Ketentuan|Di antara|Penjelasan)\b"
    )
    change_action = re.compile(
        r"\b(?:diubah|disisipkan|ditambahkan|berbunyi|tercantum)\b",
        re.IGNORECASE,
    )
    positions = []
    for match in instruction_start.finditer(text):
        instruction = match.group().strip()
        if re.search(r"\bKetentuan\b", instruction, re.IGNORECASE):
            excerpt = text[match.start():match.start() + 300]
            action = change_action.search(excerpt)
            if not action:
                continue
            next_article = section_boundary.search(excerpt)
            if next_article and next_article.start() < action.start():
                continue
        positions.append(match.start())
    return positions


def clean_ocr_artifacts(text: str) -> str:
    # Buang penunjuk sambungan halaman yang tersisip di antara teks pasal.
    text = re.sub(
        r"(?im)^[ \t]*(?:Pasal[ \t]+\d+[A-Z]?[ \t]+|[a-z]\.[ \t]+)"
        r"[^\r\n]*?(?:\.[ \t]*){2,}[ \t]*$",
        " ",
        text,
    )
    text = re.sub(
        r"(?im)^[ \t]*(?:\(\d+\)[ \t]*)?[A-Za-z][A-Za-z ]{0,30}"
        r"[ \t]*(?:\.[ \t]*){2,}[ \t]*$",
        " ",
        text,
    )

    # 1. Bersihkan tanda bintang perubahan (*), (**), dst.
    text = re.sub(r'\*+', '', text)

    # 2. Hapus header/footer halaman PDF Lembaran Negara & artefak OCR-nya
    text = re.sub(r'SK\s+No\s+[A-Za-z0-9]+\s*A?', ' ', text)
    text = re.sub(r'[PF]RESI[bB]EN\s+REP[IUJ][A-Z]+\s+INDONESIA\s*[-–]?\s*[t0-9]+\s*[-–]?', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'[A-Za-z0-9\+\{\}\-\.\s]{0,25}REP[A-Z]{2,6}\s+INDONESIA\s*[-–]?\s*\d+\s*[-–]?', ' ', text, flags=re.IGNORECASE)
    text = re.sub(
        r"(?im)^[ \t]*(?:PRESIDEN|REPUBLIK)\b[^\r\n]{0,100}"
        r"-[ \t]*[0-9tIl]{1,2}-[ \t]*$",
        " ",
        text,
    )
    text = re.sub(
        r"(?im)^[ \t]*(?:PRESIDEN[ \t]*\r?\n)?"
        r"(?:REP[A-Z!]+|NEP[A-Z!]+|FL[A-Z!]+)[ \t]+[A-Z0-9!.]+"
        r"[ \t]*\r?\n[ \t]*[-–][ \t]*[tIl0-9]{1,3}[ \t]*[-–][ \t]*$",
        " ",
        text,
    )
    text = re.sub(
        r"(?im)^[ \t]*[A-Za-z0-9{}!?,.:;\-]{15,}[ \t]*\r?\n"
        r"[ \t]*-[tIlL0-9]{1,3}-[ \t]*$",
        " ",
        text,
    )
    text = re.sub(
        r"(?im)\b(?:PRESIDEN|REPUBLIK)\b[^\r\n]{0,100}"
        r"(?:\r?\n[ \t]*)?"
        r"[-–][ \t]*[0-9tIl]{1,2}[ \t]*[-–]",
        " ",
        text,
    )

    # 3. Perbaiki salah baca OCR pada kata "Pasal" (misal: Pasa1, Pasa7264, Pasal264)
    text = re.sub(r'\bPasa[l17I]\s*(\d+[A-Z]?)\b', r'Pasal \1', text)

    # 4. Perbaiki typo OCR yang ditemukan pada naskah yang diindeks.
    typo_map = {
        'be{anji': 'berjanji',
        'perasazrn': 'perasaan',
        'I-Irf+TFT{X': '',
        '(I)': '(1)',
        '(2Jika': '(2) Jika',
        'Paragraf8': 'Paragraf 8',
        'ancam.rn': 'ancaman',
        'ancarnan': 'ancaman',
        'Penyeleprggara': 'Penyelenggara',
        'Rpl.': 'Rp1.',
        'tqjuh': 'tujuh',
    }
    for salah, benar in typo_map.items():
        text = text.replace(salah, benar)

    # Keep lexical hyphens such as "menakut-nakuti" when joining wrapped lines.
    text = re.sub(r'([a-zA-Z])-\n([a-zA-Z])', r'\1-\2', text)
    return text


def extract_articles_from_text(
    full_text: str, source_filename: str
) -> list[dict[str, str]]:
    nama_dokumen = (
        os.path.splitext(os.path.basename(source_filename))[0]
        .upper()
        .replace("_", " ")
    )
    full_text = clean_ocr_artifacts(full_text)
    full_text = normalize_source_ocr_artifacts(full_text, nama_dokumen)
    source_name = SOURCE_NAME_ALIASES.get(nama_dokumen, nama_dokumen)

    explanation_match = re.search(
        r"(?im)^[ \t]*PENJELASAN[ \t]*$", full_text
    )
    if explanation_match:
        full_text = full_text[:explanation_match.start()]

    article_heading = re.compile(
        r"(?im)^[ \t]*(Pasal[ \t]+\d+[A-Z]?)[ \t]*:?[ \t]*\)?[ \t]*$"
    )
    section_boundary = re.compile(
        r"(?im)^[ \t]*Pasal[ \t]+(?:\d+[A-Z]?|[IVXLCDM]+)"
        r"[ \t]*:?[ \t]*\)?[ \t]*$"
    )
    chapter_heading = re.compile(r"(?im)^[ \t]*(BAB[ \t]+[IVXLCDM]+[^\r\n]*)")
    page_continuation = re.compile(
        r"(?im)^[ \t]*Pasal[ \t]+\d+[A-Z]?[ \t]*\.{2,}[ \t]*$"
    )
    article_matches = list(article_heading.finditer(full_text))
    chapter_matches = list(chapter_heading.finditer(full_text))
    boundary_positions = sorted(
        [match.start() for match in section_boundary.finditer(full_text)]
        + amendment_instruction_positions(full_text, section_boundary)
        + [match.start() for match in chapter_matches]
        + [match.start() for match in page_continuation.finditer(full_text)]
    )

    current_bab = "KETENTUAN UMUM"
    chapter_index = 0
    boundary_index = 0
    articles = []
    seen_ids = set()

    for match in article_matches:
        while (
            chapter_index < len(chapter_matches)
            and chapter_matches[chapter_index].start() < match.start()
        ):
            current_bab = chapter_matches[chapter_index].group(1).strip()
            chapter_index += 1

        while (
            boundary_index < len(boundary_positions)
            and boundary_positions[boundary_index] <= match.start()
        ):
            boundary_index += 1
        end = (
            boundary_positions[boundary_index]
            if boundary_index < len(boundary_positions)
            else len(full_text)
        )
        isi = re.sub(r"\s+", " ", full_text[match.end():end]).strip()
        pasal = match.group(1).strip()
        doc_id = (
            f"{nama_dokumen.lower().replace(' ', '_')}_"
            f"{pasal.lower().replace(' ', '_')}"
        )
        if len(isi) > 15 and doc_id not in seen_ids:
            articles.append({
                "id": doc_id,
                "sumber": source_name,
                "bab": current_bab,
                "pasal": pasal,
                "teks_verbatim": f"[{source_name}] {pasal}: {isi}",
            })
            seen_ids.add(doc_id)

    if nama_dokumen == "UU 1 2024 ITE":
        articles_by_number = {article["pasal"]: article for article in articles}
        article_29 = articles_by_number.get("Pasal 29")
        article_45b = articles_by_number.get("Pasal 45B")
        if article_29 and article_45b:
            quoted_article_29 = re.search(
                r"Setiap Orang yang dengan sengaja dan tanpa hak\s+"
                r"(.*?)\s+sebagaimana dimaksud dalam Pasal 29",
                article_45b["teks_verbatim"],
                re.IGNORECASE,
            )
            if not quoted_article_29:
                raise ValueError(
                    "Tidak dapat memulihkan teks Pasal 29 dari kutipan Pasal 45B "
                    "pada UU 1 2024 ITE."
                )
            article_29["teks_verbatim"] = (
                f"[{nama_dokumen}] Pasal 29: Setiap Orang dengan sengaja dan "
                f"tanpa hak {quoted_article_29.group(1).strip()}."
            )

    usable_articles = []
    for article in articles:
        if is_article_text_usable(article):
            usable_articles.append(article)
        else:
            print(
                f"Peringatan: melewati {article['id']} karena teks PDF "
                "mengandung artefak ekstraksi yang merusak isi pasal."
            )

    return usable_articles


def extract_articles_from_pdf(
    pdf_path: str, source_filename: str | None = None
) -> list[dict[str, str]]:
    reader = PdfReader(pdf_path)
    full_text = "\n".join([page.extract_text() or "" for page in reader.pages])
    return extract_articles_from_text(
        full_text, source_filename or pdf_path
    )

def build_database():
    pdf_files = glob.glob(os.path.join(RAW_DIR, "*.pdf"))
    if not pdf_files:
        print("ERROR: Tidak ada file PDF di folder data/raw/")
        return

    all_articles = []

    for pdf_path in pdf_files:
        nama_dokumen = os.path.splitext(os.path.basename(pdf_path))[0].upper().replace("_", " ")
        print(f"Membaca dokumen: {nama_dokumen} ...")
        all_articles.extend(extract_articles_from_pdf(pdf_path))

    os.makedirs("data/processed", exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)

    from core.database import database, initialize_database
    from core.retriever import index_articles

    initialize_database()
    with database() as connection:
        connection.execute("DELETE FROM articles")
    article_count = index_articles(all_articles)
    print(
        f"Selesai! Total {article_count} pasal dari {len(pdf_files)} "
        "dokumen berhasil diindeks ke MySQL."
    )

if __name__ == "__main__":
    build_database()
