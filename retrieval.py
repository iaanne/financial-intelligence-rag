"""Dense cosine retrieval with optional BM25 fusion and report filters."""

from collections import Counter
from functools import lru_cache
from math import log
import json
import re

import numpy as np

from corpus import BANKS, INDICES, YEARS, embedder

ALIASES = {
    "bca": "BBCA", "bank central asia": "BBCA",
    "bri": "BBRI", "bank rakyat indonesia": "BBRI",
    "mandiri": "BMRI", "bank mandiri": "BMRI",
    "bni": "BBNI", "bank negara indonesia": "BBNI",
    "btn": "BBTN", "bank tabungan negara": "BBTN",
    **{bank.lower(): bank for bank in BANKS},
}

SEARCH_TERMS = {
    "karyawan": "pegawai employees workforce",
    "laba bersih": "net income net profit laba tahun berjalan",
    "total aset": "jumlah aset total assets",
    "total liabilitas": "jumlah liabilitas total liabilities",
    "kredit": "loans pinjaman",
    "individual": "bank only bank saja",
    "konsolidasian": "konsolidasi consolidated",
}


def tokenize(text):
    return re.findall(r"[^\W_]+", text.lower())


def query_scope(question):
    lowered = question.lower()
    banks = sorted({bank for alias, bank in ALIASES.items() if re.search(rf"\b{alias}\b", lowered)})
    years = sorted({int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question)})
    if len(years) == 2 and re.search(r"\b(?:selama|periode|sampai|hingga)\b|\d\s*[–—-]\s*\d", lowered):
        years = list(range(years[0], years[1] + 1))
    if len(years) == 1 and "tahun sebelumnya" in lowered:
        years.insert(0, years[0] - 1)
    if not years and re.search(r"\btiga tahun terakhir\b", lowered):
        years = list(YEARS)
    return banks, years


@lru_cache(maxsize=1)
def query_model():
    return embedder()


class Index:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as file:
            meta = json.loads(str(file["metadata"]))
            self.vectors = file["vectors"]
        self.records = meta["records"]
        self.reports = meta["reports"]
        self.seconds = meta["seconds"]
        self.term_counts = [Counter(tokenize(item["text"])) for item in self.records]
        self.frequencies = Counter(term for row in self.term_counts for term in row)
        self.lengths = np.array([row.total() for row in self.term_counts])
        self.average_length = self.lengths.mean()

    def search(self, question, *, hybrid=True, filtered=True, k=10):
        banks, years = query_scope(question)
        candidates = np.array([
            i for i, row in enumerate(self.records)
            if not filtered or ((not banks or row["bank"] in banks) and (not years or row["year"] in years))
        ], dtype=np.intp)
        if not candidates.size:
            return []
        vector = query_model().encode("query: " + question, normalize_embeddings=True)
        dense = self.vectors[candidates] @ vector
        order = np.argsort(-dense, kind="stable")
        if hybrid:
            count = len(self.records)
            lexical = np.zeros(candidates.size)
            norm = 1.5 * (0.25 + 0.75 * self.lengths[candidates] / self.average_length)
            synonyms = " ".join(value for key, value in SEARCH_TERMS.items() if key in question.lower())
            terms = set(tokenize(question))
            for term in (terms | set(tokenize(synonyms))) & self.frequencies.keys():
                frequency = self.frequencies[term]
                weight = log(1 + (count - frequency + 0.5) / (frequency + 0.5))
                tf = np.array([self.term_counts[i][term] for i in candidates])
                lexical += (1 if term in terms else 0.4) * weight * tf * 2.5 / (tf + norm)
            fused = np.zeros(candidates.size)
            fused[order] = 1 / (60 + np.arange(1, candidates.size + 1))
            lexical_order = np.argsort(-lexical, kind="stable")
            lexical_order = lexical_order[lexical[lexical_order] > 0]
            fused[lexical_order] += 1 / (60 + np.arange(1, lexical_order.size + 1))
            order = np.argsort(-fused, kind="stable")
        selected = order[:k]
        if filtered and (len(years) > 1 or len(banks) > 1):
            # Reserve one slot per matching report before filling the remaining ranks.
            seen = set()
            prioritized = []
            for position in order:
                row = self.records[candidates[position]]
                key = (row["bank"], row["year"])
                if key not in seen:
                    seen.add(key)
                    prioritized.append(position)
            included = set(prioritized[:k])
            selected = (prioritized + [position for position in order if position not in included])[:k]
        return [self.records[int(candidates[position])] for position in selected]


@lru_cache(maxsize=2)
def load_index(strategy, revision):
    return Index(INDICES / strategy / "index.npz")


def get_index(strategy):
    path = INDICES / strategy / "index.npz"
    return load_index(strategy, path.stat().st_mtime_ns)
