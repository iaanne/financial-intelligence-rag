"""Download annual reports and store page-linked text and embeddings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "data" / "reports"
INDICES = ROOT / "data" / "indices"
BANKS = ("BBCA", "BBRI", "BMRI", "BBNI", "BBTN")
YEARS = (2022, 2023, 2024)
REPORT_IDS = {f"{bank}_{year}" for bank in BANKS for year in YEARS}
MODEL = "intfloat/multilingual-e5-small"


def embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", MODEL), device=os.getenv("EMBEDDING_DEVICE", "cpu"))
    if os.getenv("EMBEDDING_FP16") == "1" and model.device.type == "cuda":
        model.half()
    return model


def download_one(item):
    name, url = item
    target = REPORTS / f"{name}.pdf"
    if target.is_file():
        return name
    if isinstance(url, str):
        return download_pdf(target, url)

    part_directory = REPORTS / ".parts"
    part_directory.mkdir(parents=True, exist_ok=True)
    parts = [part_directory / f"{name}_{i}.pdf" for i in range(1, len(url) + 1)]
    for part, source in zip(parts, url, strict=True):
        if not part.is_file():
            result = download_pdf(part, source)
            if result != part.stem:
                return result

    temporary = target.with_suffix(".merge.tmp")
    try:
        import pymupdf

        with pymupdf.open() as merged:
            for part in parts:
                with pymupdf.open(part) as section:
                    merged.insert_pdf(section)
            merged.save(temporary, garbage=2, deflate=True)
        subprocess.run(["pdfinfo", str(temporary)], check=True, capture_output=True)
        temporary.replace(target)
        return name
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        return f"{name}: {error}"
    finally:
        temporary.unlink(missing_ok=True)


def download_pdf(target, url):
    name = target.stem
    temporary = target.with_suffix(".part")
    headers = {"User-Agent": "Mozilla/5.0"}
    offset = temporary.stat().st_size if temporary.exists() else 0
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        request = Request(url, headers=headers)
        with urlopen(request, timeout=30) as response:
            resumed = response.status == 206
            if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("rentang unduhan tidak sesuai")
            with temporary.open("ab" if resumed else "wb") as output:
                received = 0
                try:
                    while block := response.read(128 * 1024):
                        output.write(block)
                        received += len(block)
                except IncompleteRead as error:
                    output.write(error.partial)
                    raise OSError("koneksi putus sebelum unduhan lengkap") from error
            expected = response.headers.get("Content-Length")
            if expected is not None and received != int(expected):
                raise OSError("unduhan belum lengkap")
    except HTTPError as error:
        if error.code != 416 or not offset:
            return f"{name}: {error}"
    except (OSError, ValueError) as error:
        return f"{name}: {error}"
    try:
        with temporary.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                raise ValueError("respons bukan PDF")
            handle.seek(max(0, temporary.stat().st_size - 4096))
            if b"%%EOF" not in handle.read():
                raise OSError("penanda akhir PDF belum tersedia")
        subprocess.run(["pdfinfo", str(temporary)], check=True, capture_output=True)
        temporary.replace(target)
        return name
    except (ValueError, subprocess.CalledProcessError) as error:
        temporary.unlink(missing_ok=True)
        return f"{name}: {error}"
    except OSError as error:
        return f"{name}: {error}"


def chunks_for_page(page, strategy):
    if strategy == "fixed":
        flat = " ".join(page.split())
        for offset in range(0, len(flat), 620):
            yield flat[offset : offset + 740]
        return

    # Keep aligned PDF rows intact and include adjacent rows for column context.
    rows = [row.rstrip() for row in page.splitlines() if row.strip()]
    for offset in range(0, len(rows), 8):
        group = rows[offset : offset + 11]
        if offset and len(group) <= 3:
            break
        yield "\n".join(group)


def save_index(path, records, vectors, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(
                handle, vectors=vectors, metadata=json.dumps(dict(records=records, **metadata)),
            )
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def build(strategy, selected, batch_size):
    started = perf_counter()
    records, parts = [], []
    report_ids = sorted(selected)
    elapsed_build = 0
    model = None
    destination = INDICES / strategy
    for name in report_ids:
        path = REPORTS / f"{name}.pdf"
        if not path.exists():
            raise SystemExit(f"PDF belum tersedia: {path}")
    for name in report_ids:
        path = REPORTS / f"{name}.pdf"
        report_started = perf_counter()
        with path.open("rb") as handle:
            checksum = file_digest(handle, "sha256").hexdigest()
        fingerprint = [
            1, checksum, os.getenv("EMBEDDING_MODEL", MODEL),
            os.getenv("EMBEDDING_DEVICE", "cpu"), os.getenv("EMBEDDING_FP16", "0"),
        ]
        cached = destination / "reports" / f"{name}.npz"
        if cached.is_file():
            with np.load(cached, allow_pickle=False) as file:
                meta = json.loads(str(file["metadata"]))
                if meta.get("fingerprint") == fingerprint:
                    records.extend(meta["records"])
                    parts.append(file["vectors"])
                    elapsed_build += meta["seconds"]
                    print(f"{strategy}: {name} dari cache", flush=True)
                    continue

        document = subprocess.check_output(["pdftotext", "-q", "-layout", str(path), "-"], text=True)
        bank, year = name.split("_")
        rows = [
            dict(bank=bank, year=int(year), page=number, text=chunk)
            for number, page in enumerate(document.split("\f"), 1)
            for chunk in chunks_for_page(page, strategy)
            if len(chunk.strip()) >= 40
        ]
        if not rows:
            raise SystemExit(f"Teks tidak dapat diekstrak dari {path.name}. Periksa apakah PDF memerlukan OCR.")
        if model is None:
            model = embedder()
        vectors = model.encode(
            ["passage: " + re.sub(r" {2,}", " | ", row["text"].strip()) for row in rows],
            batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
        )
        elapsed = perf_counter() - report_started
        save_index(cached, rows, vectors, fingerprint=fingerprint, seconds=elapsed)
        elapsed_build += elapsed
        records.extend(rows)
        parts.append(vectors)
        print(f"{strategy}: {name} · {len(rows)} chunk · {elapsed:.1f} detik", flush=True)

    save_index(destination / "index.npz", records, np.concatenate(parts), reports=report_ids, seconds=elapsed_build)
    print(f"{strategy}: {len(report_ids)} PDF, {len(records)} chunk, {perf_counter() - started:.1f} detik")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("download", "index"))
    parser.add_argument("--strategy", choices=("fixed", "layout"), default="layout")
    parser.add_argument("--reports", nargs="+", choices=sorted(REPORT_IDS), default=sorted(REPORT_IDS))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.command == "download":
        REPORTS.mkdir(parents=True, exist_ok=True)
        sources = json.loads((ROOT / "sources.json").read_text())
        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(download_one, [(name, sources[name]) for name in args.reports if name in sources]))
        outcomes.extend(f"{name}: URL belum tersedia" for name in args.reports if name not in sources)
        print("\n".join(outcomes))
        raise SystemExit(int(any(":" in result for result in outcomes)))
    build(args.strategy, args.reports, args.batch_size)


if __name__ == "__main__":
    main()
