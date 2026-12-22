"""Run paired retrieval experiments and record outputs for manual scoring."""

import argparse
import json
from pathlib import Path
from statistics import mean

from answer import REFUSAL, respond
from retrieval import get_index, query_model

QUESTIONS = {
    "single_hop": [
        "Berapa total aset konsolidasian BBCA tahun 2024?",
        "Berapa laba bersih BBRI tahun 2023?",
        "Berapa jumlah karyawan BMRI tahun 2024?",
    ],
    "table": [
        "Berapa nilai NPL Gross individual BBNI pada tahun 2024?",
        "Berapa total liabilitas konsolidasian BBTN tahun 2023?",
        "Berapa nilai CAR individual BBCA tahun 2022?",
    ],
    "numerical": [
        "Hitung persentase pertumbuhan laba bersih BBCA dari tahun 2023 hingga 2024.",
        "Hitung CAGR total aset BMRI selama periode 2022–2024.",
        "Hitung selisih total kredit BBRI antara tahun 2022 dan 2024.",
    ],
    # Section E repeats these three questions under cross-document reasoning.
    "multi_hop_cross_document": [
        "Apakah peningkatan penyaluran kredit BBRI tahun 2024 diikuti dengan penurunan NPL Gross dibandingkan tahun sebelumnya?",
        "Apakah pertumbuhan aset BBCA selama periode 2022–2024 sejalan dengan pertumbuhan laba bersihnya?",
        "Bagaimana perubahan laba bersih dan ROA BBNI selama tiga tahun terakhir dalam dataset?",
    ],
    "hallucination": [
        "Berapa realisasi laba bersih BBCA pada tahun 2026?",
        "Berapa total aset Bank Jago pada tahun 2026?",
        "Berapa realisasi laba bersih BMRI tahun 2030?",
    ],
}
BASE = dict(strategy="layout", hybrid=True, filtered=True, k=10)
CONFIGURATIONS = {
    "baseline_layout_hybrid": BASE,
    "fixed_chunking": BASE | {"strategy": "fixed"},
    "dense_only": BASE | {"hybrid": False},
    "unfiltered": BASE | {"filtered": False},
    "top_5": BASE | {"k": 5},
    "config_a": dict(strategy="fixed", hybrid=False, filtered=False, k=5),
}


def write_results(path, runs):
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(json.dumps(runs, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=QUESTIONS)
    parser.add_argument("--config", choices=CONFIGURATIONS)
    parser.add_argument("--output", type=Path, default=Path("results/experiments.json"))
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run with the same settings")
    args = parser.parse_args()
    groups = [args.group] if args.group else list(QUESTIONS)
    configs = [args.config] if args.config else list(CONFIGURATIONS)
    runs = json.loads(args.output.read_text()) if args.resume and args.output.exists() else {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in configs:
        settings = CONFIGURATIONS[name]
        index = get_index(settings["strategy"])
        existing = runs.get(name)
        if existing is not None and (existing["configuration"] != settings or existing["indexing_seconds"] != index.seconds):
            raise SystemExit(f"Konfigurasi atau indeks {name} berubah. Gunakan file output baru.")
        run = runs.setdefault(name, {
            "configuration": settings, "indexing_seconds": index.seconds,
            "report_ids": index.reports, "chunks_in_index": len(index.records), "results": [],
        })
        rows = run["results"]
        seen = {(row["group"], row["question"]) for row in rows}
        # Warm the embedding model outside the measured retrieval latency.
        query_model().encode("query: ikhtisar keuangan", normalize_embeddings=True)
        for group in groups:
            for question in QUESTIONS[group]:
                if (group, question) in seen:
                    continue
                print(f"{name} | {group} | {question}", flush=True)
                result = respond(question, index, **{key: settings[key] for key in ("hybrid", "filtered", "k")})
                rows.append({
                    "group": group, "question": question, **result,
                    "refused": result["answer"] == REFUSAL,
                    "faithfulness": None, "answer_relevancy": None,
                    "citation_validity": None, "financial_correctness": None,
                })
                write_results(args.output, runs)
        order = {(group, question): (i, j) for i, (group, items) in enumerate(QUESTIONS.items()) for j, question in enumerate(items)}
        rows.sort(key=lambda row: order[row["group"], row["question"]])
        runs[name]["mean_retrieval_seconds"] = mean(row["retrieval_seconds"] for row in rows)
        runs[name]["mean_generation_seconds"] = mean(row["generation_seconds"] for row in rows)
        runs[name]["mean_retrieval_answerable"] = mean(
            [row["retrieval_seconds"] for row in rows if row["group"] != "hallucination"] or [0]
        )
        write_results(args.output, runs)


if __name__ == "__main__":
    main()
