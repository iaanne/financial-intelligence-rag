"""Run paired retrieval experiments and record outputs for manual scoring."""

import argparse
import json
from pathlib import Path
from statistics import mean

from answer import REFUSAL, respond
from retrieval import get_index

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
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=QUESTIONS)
    parser.add_argument("--config", choices=CONFIGURATIONS)
    parser.add_argument("--output", type=Path, default=Path("results/experiments.json"))
    args = parser.parse_args()
    groups = [args.group] if args.group else list(QUESTIONS)
    configs = [args.config] if args.config else list(CONFIGURATIONS)
    runs = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in configs:
        settings = CONFIGURATIONS[name]
        index = get_index(settings["strategy"])
        rows = []
        runs[name] = {"configuration": settings, "indexing_seconds": index.seconds, "results": rows}
        for group in groups:
            for question in QUESTIONS[group]:
                print(f"{name} | {group} | {question}", flush=True)
                result = respond(question, index, **{key: settings[key] for key in ("hybrid", "filtered", "k")})
                rows.append({
                    "group": group, "question": question, **result,
                    "refused": result["answer"] == REFUSAL,
                    "faithfulness": None, "answer_relevancy": None,
                    "citation_validity": None, "financial_correctness": None,
                })
                args.output.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n")
        runs[name]["mean_retrieval_seconds"] = mean(row["retrieval_seconds"] for row in rows)
        runs[name]["mean_generation_seconds"] = mean(row["generation_seconds"] for row in rows)
        args.output.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
