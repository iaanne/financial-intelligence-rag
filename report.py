"""Capture evaluated answers in the application UI and compile the submission PDF."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from corpus import REPORTS, ROOT

TITLE = "Financial Intelligence RAG"
NIM = "L0224040"
STUDENT = "Adrian Farrel Aziz Yatyoga"
PDF = f"{NIM}_AdrianFarrelAzizYatyoga_ChallengeRAG.pdf"

CONFIG_NAMES = {
    "baseline_layout_hybrid": "B · Layout + hybrid + filter + K10",
    "fixed_chunking": "B dengan chunk ukuran tetap",
    "dense_only": "B dengan dense",
    "unfiltered": "B tanpa filter",
    "top_5": "B dengan K5",
    "config_a": "A · Ukuran tetap + dense + tanpa filter + K5",
}
GROUP_NAMES = {
    "single_hop": "Single-hop retrieval",
    "table": "Table understanding",
    "numerical": "Numerical reasoning",
    "multi_hop_cross_document": "Multi-hop dan cross-document reasoning",
    "hallucination": "Halusinasi",
    "bonus": "Bonus analisis lintas bank",
}


def local_chromium():
    cache = Path.home() / ".cache" / "ms-playwright"
    default = sorted(cache.glob("chromium-*/chrome-linux64/chrome"))
    return str(default[-1]) if default else "chromium"


def screenshot(item):
    number, row, html, browser, directory = item
    payload = json.dumps(row, ensure_ascii=False).replace("<", "\\u003c")
    script = (
        "<style>main{padding-top:24px}h1{font-size:3rem}form,article{margin-top:12px;padding:16px}"
        "textarea{min-height:65px} form button,form details{display:none}"
        "td,th{padding:5px 8px} td details{font-size:13px} h2{margin-bottom:9px}</style>"
        "<script>const replay=" + payload + ";"
        "byId('question').value=replay.question;"
        "byId('corpus').textContent=replay.reports+'/15 PDF terindeks';"
        "renderAnswer(replay);</script>"
    )
    page = directory / f"screen-{number}.html"
    page.write_text(html.replace("</html>", script + "</html>"))
    output = directory / f"screen-{number}.png"
    height = max(800, 790 + 53 * len(row["facts"]) + (100 if row["calculation"] else 0))
    with TemporaryDirectory() as profile:
        subprocess.run([
            browser, "--headless", "--disable-gpu", "--hide-scrollbars",
            f"--user-data-dir={profile}", f"--window-size=1200,{height}",
            f"--screenshot={output}", page.as_uri(),
        ], check=True, capture_output=True, timeout=35)
    return output


def corpus_manifest():
    sources = json.loads((ROOT / "sources.json").read_text())
    manifest = []
    for name, source in sources.items():
        path = REPORTS / f"{name}.pdf"
        if not path.is_file():
            continue
        info = subprocess.check_output(["pdfinfo", str(path)], text=True)
        pages = int(re.search(r"^Pages:\s+(\d+)", info, flags=re.M)[1])
        with path.open("rb") as handle:
            sha256 = file_digest(handle, "sha256").hexdigest()
        manifest.append({"document": name, "pages": pages, "sha256": sha256, "sources": source})
    return manifest


def table(headers, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values)
    header = "<thead><tr>" + cells(headers, "th") + "</tr></thead>"
    body = "".join("<tr>" + cells(row, "td") + "</tr>" for row in rows)
    return f"<table>{header}<tbody>{body}</tbody></table>"


def score(run, name):
    stats = run["ragas"]["summary"][name]
    if stats["mean"] is None:
        return "—"
    return f"{stats['mean']:.3f} ({stats['scored']}/{stats['total']})"


def configuration_tables(runs):
    latency = []
    quality = []
    for name, run in runs.items():
        config = CONFIG_NAMES.get(name, name)
        citations = run["citation_audit"]
        latency.append((
            config, f"{run['indexing_seconds']:.1f}", f"{run['mean_retrieval_seconds']:.3f}",
            f"{run['mean_generation_seconds']:.3f}",
        ))
        answerable = [row for row in run["results"] if row["group"] != "hallucination"]
        quality.append((
            config, f"{sum(bool(row['facts']) for row in answerable)}/{len(answerable)}",
            score(run, "faithfulness"), score(run, "answer_relevancy"),
            f"{citations['passed']}/{citations['checked']}" if citations["checked"] else "—",
            f"{sum(row['refused'] and row['group'] == 'hallucination' for row in run['results'])}/3",
        ))
    return (
        table(["Konfigurasi", "Indeks (dtk)", "Cari (dtk)", "Generasi (dtk)"], latency)
        + table(["Konfigurasi", "Ada bukti", "Faithfulness", "Relevansi", "Kutipan cocok", "Penolakan"], quality)
    )


def baseline_comparison(previous, current):
    rows = []
    for label, metric in (("Faithfulness", "faithfulness"), ("Answer Relevancy", "answer_relevancy")):
        rows.append((label, score(previous, metric), score(current, metric)))
    median_label = "Median waktu jawab dalam cakupan (dtk)"
    durations = [
        median(row["seconds"] for row in run["results"] if row["group"] != "hallucination")
        for run in (previous, current)
    ]
    rows.append((median_label, *(f"{duration:.3f}" for duration in durations)))
    answered = []
    refused = []
    for run in (previous, current):
        in_scope = [row for row in run["results"] if row["group"] != "hallucination"]
        out_of_scope = [row for row in run["results"] if row["group"] == "hallucination"]
        answered.append(f"{sum(bool(row['facts']) for row in in_scope)}/{len(in_scope)}")
        refused.append(f"{sum(row['refused'] for row in out_of_scope)}/{len(out_of_scope)}")
    rows.append(("Pertanyaan dalam cakupan terjawab", *answered))
    rows.append(("Pertanyaan di luar cakupan ditolak", *refused))
    citations = [run["citation_audit"] for run in (previous, current)]
    rows.append(("Kutipan cocok", *(f"{audit['passed']}/{audit['checked']}" for audit in citations)))
    return table(["Metrik konfigurasi B", "Evaluasi awal", "Evaluasi ulang"], rows)


def produce(args):
    runs = json.loads(args.input.read_text())
    notes = json.loads(args.analysis.read_text())
    original = runs["baseline_layout_hybrid"]
    baseline = original
    followup = ""
    if args.baseline_update:
        baseline = json.loads(args.baseline_update.read_text())["baseline_layout_hybrid"]
        followup = f"""
        <h2>Evaluasi ulang konfigurasi B</h2>
        <p>Tabel enam konfigurasi dan pembahasan variasi memakai evaluasi awal.
        Evaluasi ulang memakai 15 pertanyaan yang sama pada konfigurasi B. Lampiran memakai
        keluaran evaluasi ulang untuk soal 1–15 dan hasil evaluasi awal untuk uji bonus.</p>
        {baseline_comparison(original, baseline)}
        <p>Jawaban perhitungan kini mencantumkan angka sumber per tahun dan satuannya.
        Faithfulness CAGR aset BMRI naik dari 0,00 menjadi 0,67. Selisih kredit BBRI
        masih mendapat 0,00 meskipun kutipannya cocok dengan halaman PDF.
        Skor judge dibaca bersama audit sumber dan rumus.</p>"""
    rows = baseline["results"]
    screened = rows + (json.loads(args.bonus.read_text()) if args.bonus and args.bonus.exists() else [])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    screens = (output / "screenshots").resolve()
    screens.mkdir(exist_ok=True)
    manifest = corpus_manifest()
    (output / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    frontend = (ROOT / "web" / "index.html").read_text()
    frontend = re.sub(r"fetch\('/api/corpus'\).*?\n\}\);", "", frontend, flags=re.S)
    with ThreadPoolExecutor(max_workers=2) as pool:
        images = list(pool.map(screenshot, [
            (i, row, frontend, args.browser, screens) for i, row in enumerate(screened, 1)
        ]))
    appendix = "".join(
        f"""<section class="appendix">
        <p class="eyebrow">{i:02d} · {escape(GROUP_NAMES[row['group']])}</p>
        <h2>{escape(row['question'])}</h2>
        <p>{escape(notes['audit'].get(row['question'], ''))}</p>
        <figure><img src="{image.relative_to(output).as_posix()}"><figcaption>
        Tangkapan layar aplikasi untuk keluaran eksperimen yang disimpan.</figcaption></figure>
        </section>"""
        for i, (row, image) in enumerate(zip(screened, images, strict=True), 1)
    )
    analysis = "".join(
        f"<h3>{escape(section['title'])}</h3><p>{escape(section['text'])}</p>"
        for section in notes["analysis"]
    )
    failures = table(
        ["Kegagalan teramati", "Penyebab", "Usulan perbaikan"],
        [(row["failure"], row["cause"], row["improvement"]) for row in notes["failures"]],
    )
    documents = table(
        ["Dokumen", "Halaman PDF", "SHA-256 (16 digit awal)"],
        [(doc["document"] + ".pdf", doc["pages"], doc["sha256"][:16]) for doc in manifest],
    )
    linked_sources = []
    for document in manifest:
        urls = document["sources"]
        if isinstance(urls, str):
            urls = [urls]
        links = ", ".join(
            f'<a href="{escape(url, quote=True)}">Bagian {i}</a>' for i, url in enumerate(urls, 1)
        )
        linked_sources.append(f"<p>{document['document']} · {links}</p>")
    judge = baseline["ragas"]["judge_model"]
    html = f"""<!doctype html><html lang="id"><meta charset="utf-8"><title>{TITLE}</title>
    <style>
    @page {{ size: A4; margin: 16mm 16mm 18mm; @bottom-right {{ content: counter(page); color:#466357 }} }}
    body {{ margin:0; color:#1d2a23; font: 10pt/1.48 'DejaVu Sans', sans-serif }}
    h1,h2,h3 {{ color:#254c3c; line-height:1.17; break-after:avoid }}
    h1 {{ font-size:32pt; margin:.13em 0 .25em }} h2 {{ font-size:19pt; margin:1.05em 0 .45em }}
    h3 {{ font-size:12pt }} p {{ margin:.45em 0 .8em }} .eyebrow {{ color:#476e5c; font-size:8pt; font-weight:700 }}
    table {{ width:100%; border-collapse:collapse; font-size:8pt; margin:.8em 0 1em }}
    th,td {{ text-align:left; border-bottom:1px solid #d5ddd5; vertical-align:top; padding:5px 4px }}
    th {{ background:#e3ede5 }} tr {{ break-inside:avoid }} a {{ color:#285642 }}
    figure {{ margin:12px 0; break-inside:avoid }} img {{ width:100%; max-height:172mm; object-fit:contain; border:1px solid #d5ddd5 }}
    figcaption {{ font-size:8pt; color:#466357 }} .appendix {{ break-before:page }}
    </style><body>
    <p class="eyebrow">BIG DATA STORAGE · CHALLENGE RAG · SAINS DATA</p>
    <h1>{TITLE}</h1><p>{NIM} · {STUDENT}</p>
    <h2>Tujuan dan metode</h2>
    <p>Sistem menelusuri {len(manifest)} laporan tahunan perbankan periode 2022–2024. Poppler mengekstrak teks per
    halaman. Konfigurasi B mempertahankan baris dan kolom yang terbaca, menggabungkan cosine similarity E5
    dengan BM25 melalui reciprocal rank fusion, lalu memfilter bank dan tahun. Konfigurasi A memakai
    potongan karakter, dense retrieval, tanpa filter, dan Top-K 5. Empat variasi tambahan mengganti satu
    faktor dari B untuk melihat pengaruhnya. Pertanyaan identik pada kelompok multi-hop dan cross-document
    dihitung satu kali. Totalnya 15 pertanyaan unik × 6 konfigurasi atau 90 pengujian.</p>
    <p>Parser tabel membaca nilai bila kolom tahun dan satuannya terbaca. Generator Qwen3 4B memilih angka dan kutipan untuk konteks lain. Python memeriksa kecocokan angka dengan
    kutipan dan menghitung selisih, pertumbuhan, atau CAGR. Aplikasi membuka halaman PDF yang dikutip.
    Nomor halaman merujuk ke posisi halaman PDF, termasuk pada laporan yang disusun dari lampiran BEI.</p>
    <h2>Hasil eksperimen</h2>
    {configuration_tables(runs)}
    <p>Angka latency adalah rata-rata per pertanyaan. Waktu indeks adalah jumlah waktu pembacaan dan embedding
    setiap dokumen, termasuk pemuatan model saat dibutuhkan. Waktu ini tidak mencakup pengunduhan dan penulisan arsip akhir.
    Skor RAGAS menggunakan {escape(judge)} untuk semua konfigurasi dan embedding E5 untuk Answer Relevancy.
    Skor dilaporkan bersama jumlah jawaban yang dapat dinilai. Penolakan dan kegagalan generasi dikeluarkan
    dari rata-rata RAGAS dan tetap tercatat di data hasil.</p>
    <p>Faithfulness membandingkan klaim dengan konteks retrieval. Answer Relevancy menilai relevansi
    jawaban terhadap pertanyaan. Kecocokan kutipan dihitung dengan membaca kembali halaman lokal.
    Interpretasi tahun, cakupan bank, dan satuan diperiksa manual pada konfigurasi B dalam lampiran.
    Evaluasi RAGAS tidak memakai qrels atau gold answer. Pada varian yang menolak semua pertanyaan berbasis
    dokumen, skor RAGAS dan kecocokan kutipan ditampilkan sebagai tanda pisah.</p>
    <p>Pada konfigurasi B, enam jawaban single-hop dan tabel mendapat Faithfulness 1,00.
    Skor turun pada beberapa jawaban turunan. Contohnya, judge memberi 0,00 pada CAGR Mandiri
    meskipun nilai aset di kedua ujung periode cocok dengan tabel PDF dan hasilnya dapat
    dihitung ulang. Karena itu, skor judge dibaca bersama audit sumber dan rumus.</p>
    {followup}
    <h2>Analisis</h2>{analysis}
    <h3>Kegagalan dan perbaikan</h3>{failures}
    <h2>Provenans korpus</h2>{documents}
    {''.join(linked_sources)}
    {appendix}</body></html>"""
    source = output / "report.html"
    source.write_text(html)
    subprocess.run(["weasyprint", str(source), str(output / PDF)], check=True)
    return output / PDF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/experiments_audited.json"))
    parser.add_argument("--baseline-update", type=Path, help="Add a rerun of configuration B and replay its answers")
    parser.add_argument("--analysis", type=Path, default=Path("report_analysis.json"))
    parser.add_argument("--bonus", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/submission"))
    parser.add_argument("--browser", default=local_chromium())
    args = parser.parse_args()
    print(produce(args))


if __name__ == "__main__":
    main()
