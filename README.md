# Financial Intelligence RAG

Proyek Challenge RAG Big Data Storage untuk mencari dan membandingkan angka dari laporan tahunan BBCA, BBRI, BMRI, BBNI, dan BBTN tahun 2022–2024.

## Menjalankan aplikasi

Siapkan Python 3.11–3.14, Poppler (`pdftotext` dan `pdfinfo`), serta Ollama. Model embedding adalah `intfloat/multilingual-e5-small`. Model generasi bawaan aplikasi adalah `qwen3:4b-instruct`.

```bash
uv sync
ollama pull qwen3:4b-instruct
uv run python corpus.py download
uv run python corpus.py index --strategy layout
uv run python corpus.py index --strategy fixed
uv run uvicorn app:app --host 127.0.0.1 --port 8765
```

Buka [aplikasi lokal](http://127.0.0.1:8765). Gunakan `OLLAMA_MODEL` untuk memilih model lain dari daftar `ollama list`. Indeks dibangun di CPU secara bawaan. Atur `EMBEDDING_DEVICE=cuda` jika lingkungan PyTorch mendukung CUDA. `EMBEDDING_MODEL` bisa menunjuk ke direktori snapshot lokal dari model yang sama.

Daftar URL resmi ada di [sources.json](sources.json). Bila server sumber gagal merespons, tempatkan laporan yang diunduh manual di `data/reports/` dengan nama seperti `BBCA_2024.pdf`. Untuk uji awal dengan subset, tambahkan `--reports BBCA_2024` pada perintah unduh dan indeks. Gunakan daftar 15 laporan untuk eksperimen yang akan dimasukkan ke laporan akhir.

## Cara kerja

- Ingest menyimpan metadata kode bank, tahun laporan, dan posisi halaman PDF mulai dari 1. Chunking berbasis tata letak mempertahankan spasi kolom dan baris yang diekstrak oleh Poppler.
- Dense retrieval menggunakan cosine similarity atas vektor E5. Hybrid menggabungkan peringkat dense dan BM25 dengan reciprocal rank fusion. Filter metadata dan Top-K dapat diubah di aplikasi.
- Model memilih bukti dengan nomor chunk, kutipan, angka, tahun, dan satuan. Aplikasi memeriksa kecocokan kutipan, menghitung selisih, persentase pertumbuhan, atau CAGR dengan Python, lalu menampilkan tautan ke PDF lokal.
- Pemeriksaan kutipan memastikan angka muncul pada chunk yang dikutip. Ketepatan interpretasi kolom, tahun, satuan, dan cakupan konsolidasi perlu diperiksa pada halaman aslinya. PDF hasil scan memerlukan OCR sebelum ingest.

## Evaluasi

```bash
uv run python evaluate.py
uv run python evaluate.py --config baseline_layout_hybrid --group hallucination --output results/refusal.json
```

Runner mencatat jawaban, bukti, latency, dan waktu indexing. Setiap varian mengubah satu faktor terhadap konfigurasi referensi. Pertanyaan multi-hop yang diulang di bagian cross-document PDF dijalankan satu kali per konfigurasi.

```bash
uv sync --group evaluation
ollama pull qwen2.5:7b-instruct-q4_K_M
uv run --group evaluation python score_ragas.py
```

RAGAS menerima pertanyaan dan jawaban untuk Answer Relevancy. Faithfulness juga menerima chunk yang benar-benar dikembalikan oleh retrieval. Kedua metrik berjalan tanpa qrels atau gold answer. Judge bawaan adalah `qwen2.5:7b-instruct-q4_K_M` melalui Ollama dan relevansi memakai embedding E5. Gunakan `--judge` atau `RAGAS_JUDGE_MODEL` untuk mengganti model, lalu pertahankan pilihan yang sama untuk semua konfigurasi yang dibandingkan. Skor per pertanyaan, rata-rata, dan jumlah pertanyaan yang berhasil diberi skor disimpan di `results/experiments_ragas.json`.

Pertanyaan yang ditolak dicatat melalui status penolakan dan dikeluarkan dari rata-rata RAGAS. Citation validity dan akurasi angka tetap diperiksa langsung pada halaman PDF yang dikutip.

Laporan pengumpulan perlu memuat screenshot jawaban, tabel hasil eksperimen, serta jawaban lima pertanyaan analisis. Pertanyaan bonus pemeringkatan lintas lima bank memerlukan alur iteratif tambahan.
