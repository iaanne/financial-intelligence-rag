"""Score saved RAG runs using an Ollama judge and reference-free RAGAS metrics."""

import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
from statistics import mean

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from answer import REFUSAL, ollama_generate
from corpus import MODEL
from retrieval import query_model

METRICS = ("faithfulness", "answer_relevancy")
DEFAULT_JUDGE = "qwen3:1.7b"


class OllamaJudge(InstructorBaseRagasLLM):
    def __init__(self, model):
        self.model = model

    def generate(self, prompt, response_model):
        data = ollama_generate(self.model, prompt, response_model.model_json_schema())
        return response_model.model_validate(data)

    async def agenerate(self, prompt, response_model):
        return await asyncio.to_thread(self.generate, prompt, response_model)


class E5Embeddings(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return query_model().encode("query: " + text, normalize_embeddings=True).tolist()

    async def aembed_text(self, text, **kwargs):
        return await asyncio.to_thread(self.embed_text, text)

    async def aembed_texts(self, texts, **kwargs):
        vectors = await asyncio.to_thread(
            query_model().encode, ["query: " + text for text in texts], normalize_embeddings=True
        )
        return vectors.tolist()


async def score_row(row, metrics):
    row.update(dict.fromkeys(METRICS))
    row.pop("ragas_errors", None)
    if row.get("error"):
        row["ragas_status"] = "generation_error"
        return
    if row.get("refused") or row["answer"] == REFUSAL:
        row["ragas_status"] = "refused"
        return

    inputs = {"user_input": row["question"], "response": row["answer"]}
    contexts = [
        f"{chunk['bank']} laporan {chunk['year']}, halaman PDF {chunk['page']}\n{chunk['text']}"
        for chunk in row["chunks"]
    ]
    errors = {}
    for name, metric in metrics.items():
        try:
            if name == "faithfulness":
                if not contexts:
                    errors[name] = "Konteks retrieval kosong"
                    continue
                score = (await metric.ascore(**inputs, retrieved_contexts=contexts)).value
            else:
                score = (await metric.ascore(**inputs)).value
            if math.isfinite(score):
                row[name] = float(score)
            else:
                errors[name] = "RAGAS tidak mengembalikan skor numerik"
        except (OSError, ValueError, KeyError) as error:
            errors[name] = str(error)
    row["ragas_status"] = "partial_or_failed" if errors else "scored"
    if errors:
        row["ragas_errors"] = errors


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


async def run(args):
    runs = json.loads(args.input.read_text())
    previous = json.loads(args.output.read_text()) if args.resume and args.output.exists() else {}
    judge = OllamaJudge(args.judge)
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=E5Embeddings()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        run["ragas"] = {
            "judge_model": args.judge, "embedding_model": os.getenv("EMBEDDING_MODEL", MODEL),
            "summary": {},
        }
        rows = run["results"]
        earlier = previous.get(name, {})
        same_judge = earlier.get("ragas", {}).get("judge_model") == args.judge
        saved = {
            (row.get("group"), row["question"], row["answer"]): row
            for row in earlier.get("results", [])
            if row.get("ragas_status") in {"scored", "refused", "generation_error"}
        } if same_judge else {}
        for i, row in enumerate(rows, 1):
            cached = saved.get((row.get("group"), row["question"], row["answer"]))
            if cached is not None and cached["chunks"] == row["chunks"]:
                row.update({key: cached[key] for key in (*METRICS, "ragas_status")})
            else:
                await score_row(row, metrics)
            print(f"{name} {i}/{len(rows)} · {row['ragas_status']}", flush=True)
            write_json(args.output, runs)
        run["ragas"]["statuses"] = dict(Counter(row["ragas_status"] for row in rows))
        for metric in METRICS:
            scores = [row[metric] for row in rows if row[metric] is not None]
            run["ragas"]["summary"][metric] = {
                "mean": mean(scores) if scores else None, "scored": len(scores), "total": len(rows),
            }
        write_json(args.output, runs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/experiments.json"))
    parser.add_argument("--output", type=Path, default=Path("results/experiments_ragas.json"))
    parser.add_argument("--judge", default=os.getenv("RAGAS_JUDGE_MODEL", DEFAULT_JUDGE))
    parser.add_argument("--resume", action="store_true", help="Reuse scores for unchanged examples and judge")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
