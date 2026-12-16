import os
import re

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

from core.retriever import retrieve_articles

SIMILARITY_THRESHOLD = 0.62
DISCLAIMER = (
    "PENAFIAAN HUKUM (LEGAL DISCLAIMER): Hasil analisis ini dihasilkan oleh sistem AI "
    "berdasarkan korpus peraturan perundang-undangan lokal untuk tujuan edukasi dan riset literatur awal. "
    "Bukan merupakan nasihat hukum resmi maupun pendapat mengikat dari advokat/lembaga peradilan."
)

_llm_client: OpenAI | None = None


def _get_llm_client() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY belum diatur. Isi variabel lingkungan LLM_API_KEY "
                "(dan opsional LLM_BASE_URL serta LLM_MODEL) untuk menghubungkan LLM."
            )
        _llm_client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("LLM_BASE_URL") or None,
        )
    return _llm_client


def ensure_conclusion(analysis: str) -> tuple[str, str]:
    heading = re.compile(
        r"(?i)^\s*(?:[-*]\s*)?(?:#{1,6}\s*)?(?:\*\*)?\s*"
        r"Kesimpulan(?:\s+Singkat)?\s*:?\s*(?:\*\*)?\s*(.*)$"
    )
    lines = analysis.strip().splitlines()
    heading_index = next(
        (index for index, line in enumerate(lines) if heading.match(line)),
        None,
    )
    if heading_index is not None:
        first_heading = heading.match(lines[heading_index])
        conclusion_lines = []
        if first_heading and first_heading.group(1).strip():
            conclusion_lines.append(first_heading.group(1).strip())

        for line in lines[heading_index + 1:]:
            if heading.match(line):
                if conclusion_lines:
                    break
                continue
            if not line.strip():
                if conclusion_lines:
                    break
                continue
            conclusion_lines.append(line.strip())

        conclusion = " ".join(conclusion_lines)
        if conclusion:
            return "\n".join(lines[:heading_index]).strip(), conclusion
        analysis = "\n".join(lines[:heading_index]).strip()

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", analysis.strip())
        if sentence.strip()
    ]
    conclusion = " ".join(sentences[-2:])
    if not conclusion:
        conclusion = (
            "Model belum menghasilkan kesimpulan. Tinjau pasal terkait dan "
            "jalankan analisis kembali."
        )
    return analysis.strip(), conclusion


def analyze_case(
    user_query: str, source_filter: str | None = None
) -> dict[str, object]:
    if len(user_query.strip().split()) < 5:
        return {
            "status": "INVALID_INPUT",
            "pasal_terkait": [],
            "analisis": "Mohon jelaskan kronologi kejadian atau pertanyaan hukum lebih lengkap (minimal 5 kata).",
            "kesimpulan_singkat": "Belum dapat disimpulkan sebelum kronologi dijelaskan lebih lengkap.",
            "disclaimer": DISCLAIMER
        }

    retrieved = retrieve_articles(
        user_query, top_k=5, source_filter=source_filter
    )
    jarak_terdekat = retrieved[0]["distance"] if retrieved else 1.0

    if not retrieved or jarak_terdekat > SIMILARITY_THRESHOLD:
        return {
            "status": "OUT_OF_SCOPE",
            "similarity_score": round(jarak_terdekat, 4),
            "pasal_terkait": [],
            "analisis": f"Peristiwa atau pertanyaan yang Anda masukkan berada di luar cakupan korpus hukum lokal (Skor jarak: {jarak_terdekat:.3f}).",
            "kesimpulan_singkat": "Tidak ditemukan pasal lokal yang cukup relevan; periksa kembali kronologi atau filter UU.",
            "disclaimer": DISCLAIMER
        }

    konteks_pasal = "\n\n".join([f"[{r['bab']} - {r['pasal']}]\n{r['teks']}" for r in retrieved])
    prompt = f"""Anda adalah asisten riset hukum HUKUMKITA.
ATURAN WAJIB:
1. Jawab HANYA berdasarkan teks pasal peraturan perundang-undangan di bawah ini.
2. DILARANG mengarang pasal, ancaman pidana, atau nominal denda yang tidak tertulis di naskah bawah ini.
3. Susun jawaban secara ringkas dengan format dan judul persis berikut:
   - Dasar Konstitusi (UUD 1945): Jelaskan hak/norma konstitusional yang relevan (jika ada di naskah bawah).
   - Ancaman Pidana / Denda / Sanksi: Sebutkan ancaman hukuman penjara, kurungan, atau denda secara persis sesuai bunyi pasal UU yang ditemukan (jika tidak ada di naskah bawah, jelaskan bahwa sanksi pidana diatur pada peraturan pelaksana/UU khusus lainnya).
   - Kesimpulan Singkat: Berikan satu kalimat pendek yang merangkum keterkaitan fakta kasus dengan unsur pasal. Tulis bagian ini hanya satu kali dan jangan mengulangnya di bagian lain.
4. Jangan mengulang seluruh bunyi pasal. Jika bukti tidak cukup, nyatakan batasan itu dalam kesimpulan.

=== NASKAH PERATURAN TERKAIT ===
{konteks_pasal}

=== KRONOLOGI / PERTANYAAN PENGGUNA ===
{user_query}
"""

    response = _get_llm_client().chat.completions.create(
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1400,
    )
    analysis, conclusion = ensure_conclusion(
        (response.choices[0].message.content or "").strip()
    )

    return {
        "status": "SUCCESS",
        "similarity_score": round(jarak_terdekat, 4),
        "pasal_terkait": retrieved,
        "analisis": analysis,
        "kesimpulan_singkat": conclusion,
        "disclaimer": DISCLAIMER
    }
