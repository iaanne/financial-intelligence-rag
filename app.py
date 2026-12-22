from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal

from answer import respond
from corpus import INDICES, REPORT_IDS, REPORTS, ROOT
from retrieval import get_index

app = FastAPI(title="Financial Intelligence RAG")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=600)
    strategy: Literal["layout", "fixed"] = "layout"
    hybrid: bool = True
    filtered: bool = True
    k: Literal[5, 10] = 10


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/corpus")
def corpus_status():
    return {
        "available": sorted(name for name in REPORT_IDS if (REPORTS / f"{name}.pdf").is_file()),
        "indices": [name for name in ("layout", "fixed") if (INDICES / name / "index.npz").is_file()],
        "total": len(REPORT_IDS),
    }


@app.post("/api/query")
def query(request: Query):
    try:
        index = get_index(request.strategy)
    except FileNotFoundError as error:
        raise HTTPException(409, "Indeks belum tersedia. Jalankan corpus.py index sesuai strategi.") from error
    return respond(request.question, index, hybrid=request.hybrid, filtered=request.filtered, k=request.k)


@app.get("/reports/{report}.pdf")
def report_pdf(report: str):
    if report not in REPORT_IDS:
        raise HTTPException(404)
    path = REPORTS / f"{report}.pdf"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/pdf")
