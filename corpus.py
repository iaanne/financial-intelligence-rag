"""Download annual reports and store page-linked text and embeddings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
import subprocess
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

    return SentenceTransformer(os.getenv("EMBEDDING_MODEL", MODEL), device=os.getenv("EMBEDDING_DEVICE", "cpu"))


def download_one(item):
    name, url = item
    target = REPORTS / f"{name}.pdf"
    if target.exists():
        return name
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


def build(strategy, selected, batch_size):
    started = perf_counter()
    records = []
    report_ids = []
    for name in sorted(selected):
        path = REPORTS / f"{name}.pdf"
        if not path.exists():
            raise SystemExit(f"PDF belum tersedia: {path}")
        document = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
        before = len(records)
        bank, year = name.split("_")
        for number, page in enumerate(document.split("\f"), 1):
            for chunk in chunks_for_page(page, strategy):
                if len(chunk.strip()) >= 40:
                    records.append(dict(bank=bank, year=int(year), page=number, text=chunk))
        if len(records) == before:
            raise SystemExit(f"Teks tidak dapat diekstrak dari {path.name}. Periksa apakah PDF memerlukan OCR.")
        report_ids.append(name)
    if not records:
        raise SystemExit("PDF tidak menghasilkan teks yang dapat diindeks.")
    model = embedder()
    vectors = model.encode(
        ["passage: " + re.sub(r" {2,}", " | ", item["text"].strip()) for item in records],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    destination = INDICES / strategy
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "index.tmp").open("wb") as handle:
        np.savez_compressed(
            handle, vectors=vectors,
            metadata=json.dumps(dict(records=records, reports=report_ids, seconds=perf_counter() - started)),
        )
    (destination / "index.tmp").replace(destination / "index.npz")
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
