# Financial Intelligence RAG

Proyek Challenge RAG Big Data Storage untuk mencari dan membandingkan angka dari laporan tahunan BBCA, BBRI, BMRI, BBNI, dan BBTN tahun 2022–2024.

[Unduh laporan akhir (PDF)](docs/L0224040_AdrianFarrelAzizYatyoga_ChallengeRAG.pdf)

## Menjalankan aplikasi

### 1. Siapkan aplikasi pendukung

- Instal Git dan [uv](https://docs.astral.sh/uv/getting-started/installation/). Perintah di bawah memakai Python 3.12 yang dapat disiapkan otomatis oleh uv.
- Instal Poppler agar perintah `pdftotext` dan `pdfinfo` tersedia di terminal. Di Ubuntu atau Debian, jalankan `sudo apt install poppler-utils`. Di macOS dengan Homebrew, jalankan `brew install poppler`. Di Windows, gunakan Poppler melalui terminal WSL Ubuntu dan jalankan langkah proyek di terminal tersebut.
- Untuk mengaktifkan model generasi, instal dan buka [Ollama](https://ollama.com/download). Jika `ollama list` gagal terhubung, jalankan `ollama serve` di terminal terpisah dan biarkan aktif. Untuk pemasangan proyek melalui WSL, jalankan Ollama di lingkungan WSL yang sama.

### 2. Ambil proyek, PDF, dan indeks

Jalankan perintah ini berurutan dari terminal. Siapkan koneksi internet dan ruang penyimpanan untuk dependensi, 15 PDF, dan model embedding.

```bash
git clone https://github.com/iaanne/financial-intelligence-rag.git
cd financial-intelligence-rag
uv sync --locked --python 3.12
uv run --locked --python 3.12 python corpus.py download
uv run --locked --python 3.12 python corpus.py index --strategy layout
```

Model embedding `intfloat/multilingual-e5-small` diunduh otomatis saat indeks pertama kali dibuat. Tunggu hingga terminal menampilkan ringkasan indeks untuk 15 PDF. Jika unduhan PDF gagal, coba ulangi perintah `download`. Jika masih gagal, ambil dokumen yang disebut terminal dari [sources.json](sources.json), simpan di `data/reports/` dengan nama yang sesuai, misalnya `BBCA_2024.pdf`, lalu lanjutkan ke pengindeksan.

### 3. Jalankan dan coba satu pertanyaan

Jika memakai Ollama, unduh model jawaban sekali dengan `ollama pull qwen3:4b-instruct`. Parser tabel dapat menjawab pertanyaan yang angkanya terbaca langsung dari dokumen. Ollama digunakan ketika parser belum menemukan bukti yang memadai. Model penilai RAGAS hanya diperlukan untuk evaluasi di bagian bawah.

```bash
uv run --locked --python 3.12 uvicorn app:app --host 127.0.0.1 --port 8765
```

Buka [aplikasi lokal](http://127.0.0.1:8765), gunakan pengaturan bawaan, lalu coba **“Berapa total aset konsolidasian BBCA tahun 2024?”**. Jawaban seharusnya menampilkan **1.449.301 miliar rupiah** dengan tautan ke halaman PDF. Kueri pertama dapat lebih lama karena aplikasi memuat indeks dan model embedding.

Untuk menghentikan aplikasi, tekan `Ctrl+C`. Untuk membuka kembali dari folder proyek, ulangi perintah Uvicorn. File PDF dan indeks yang sudah ada akan dipakai kembali.

### Pengaturan tambahan

- Sebelum memilih strategi potongan ukuran tetap di aplikasi atau menjalankan seluruh konfigurasi evaluasi, buat indeks pembanding dengan `uv run python corpus.py index --strategy fixed`.
- Gunakan `OLLAMA_MODEL` untuk memilih model generasi lain yang terpasang. `EMBEDDING_MODEL` bisa menunjuk ke direktori snapshot lokal dari model embedding yang sama.
- Pengindeksan memakai CPU secara bawaan. Jika PyTorch mendukung CUDA, gunakan `EMBEDDING_DEVICE=cuda` dan tambahkan `EMBEDDING_FP16=1` bila perlu. Cache per PDF dipakai kembali selama isi PDF, model, perangkat, dan strategi chunking cocok.

## Cara kerja

- Ingest menyimpan metadata kode bank, tahun laporan, dan posisi halaman PDF mulai dari 1. Chunking berbasis tata letak mempertahankan spasi kolom dan baris yang diekstrak oleh Poppler.
- Dense retrieval menggunakan cosine similarity atas vektor E5. Hybrid menggabungkan peringkat dense dan BM25 dengan reciprocal rank fusion. Filter metadata dan Top-K dapat diubah di aplikasi.
- Parser tabel membaca angka dari baris berlabel dengan tahun dan satuan yang eksplisit. Untuk bukti lain, model memilih bukti dengan nomor chunk, kutipan, angka, tahun, dan satuan. Aplikasi memeriksa kecocokan kutipan, menghitung selisih, persentase pertumbuhan, atau CAGR dengan Python, lalu menampilkan tautan ke PDF lokal.
- Pemeriksaan kutipan memastikan angka muncul pada chunk yang dikutip. Ketepatan interpretasi kolom, tahun, satuan, dan cakupan konsolidasi perlu diperiksa pada halaman aslinya. PDF hasil scan memerlukan OCR sebelum ingest.

## Evaluasi

```bash
uv run python evaluate.py
uv run python evaluate.py --config baseline_layout_hybrid --group hallucination --output results/refusal.json
```

Runner mencatat jawaban, bukti, latency, dan waktu indexing. Empat varian mengubah satu faktor dari konfigurasi B. Konfigurasi A menggabungkan keempat pengaturan pembanding sesuai rubrik. Pertanyaan multi-hop yang diulang di bagian cross-document PDF dijalankan satu kali per konfigurasi.

```bash
uv sync --group evaluation
ollama pull qwen3:1.7b
uv run --group evaluation python score_ragas.py
```

RAGAS menerima pertanyaan dan jawaban untuk Answer Relevancy. Faithfulness juga menerima chunk yang benar-benar dikembalikan oleh retrieval. Kedua metrik berjalan tanpa qrels atau gold answer. Judge bawaan adalah `qwen3:1.7b` melalui Ollama dan relevansi memakai embedding E5. Gunakan `--judge` atau `RAGAS_JUDGE_MODEL` untuk mengganti model, lalu pertahankan pilihan yang sama untuk semua konfigurasi yang dibandingkan. Skor per pertanyaan, rata-rata, dan jumlah pertanyaan yang berhasil diberi skor disimpan di `results/experiments_ragas.json`.

Pertanyaan yang ditolak dicatat melalui status penolakan dan dikeluarkan dari rata-rata RAGAS. Citation validity dan akurasi angka tetap diperiksa langsung pada halaman PDF yang dikutip.

Untuk melanjutkan evaluasi yang sempat berhenti, jalankan perintah evaluasi dengan `--resume` dan file output sebelumnya. Pemeringkatan bonus memerlukan bukti untuk dua periode laba bagi kelima bank sebelum sistem menghitung pertumbuhan aset pemenang.

```bash
uv run python audit_citations.py
uv run python report.py --browser /path/to/chromium
```

Pembuatan laporan memerlukan Chromium dan WeasyPrint. Tangkapan layar merender ulang jawaban eksperimen yang tersimpan melalui komponen antarmuka aplikasi.
