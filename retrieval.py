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

GENERIC_BANK_WORDS = frozenset({
    "sentral", "umum", "indonesia", "digital", "syariah", "konvensional",
    "buku", "bumn", "swasta", "asing", "daerah", "pembangunan", "nasional",
    "only", "saja", "induk", "anak", "ini", "tersebut", "lain", "lainnya",
    "lain-lain", "yang", "dan", "atau", "dalam", "dari", "pada", "di", "ke",
    "dengan", "secara", "individual", "individu", "konsolidasian", "konsolidasi",
    "terbesar", "terbaik", "besar", "kecil", "pertama", "kedua", "ketiga",
    "keempat", "kelima", "negara", "publik", "terbuka", "tbk", "persero",
    "lokal", "global", "utama", "kecil", "menengah", "rakyat", "tabungan",
    "central", "bank", "group", "holding", "milik", "pemerintah", "swasta",
    "sebagai", "untuk", "tahun", "selama", "antara", "sebesar", "mana",
})

SEARCH_TERMS = {
    "karyawan": "pegawai employees workforce staff",
    "laba bersih": "net income net profit profit for the year income for the year laba tahun berjalan laba setelah pajak",
    "total aset": "jumlah aset total assets",
    "total liabilitas": "jumlah liabilitas total liabilities",
    "kredit": "loans pinjaman pembiayaan financing",
    "individual": "bank only bank saja",
    "konsolidasian": "konsolidasi consolidated",
}

METRIC_PHRASES = {
    "karyawan": r"jumlah (?:pegawai|karyawan)|total (?:employees|workforce)|number of employees|[\d.,]+ orang",
    "laba bersih": r"laba bersih|laba tahun berjalan|net profit|net income|income for the year|profit for the year",
    "aset": r"total assets|total aset|jumlah aset",
    "liabilitas": r"total liabilities|total liabilitas|jumlah liabilitas",
    "kredit": r"total (?:loans|kredit|pinjaman)|loans, sharia receivables, and financing|loans disbursed|kredit yang diberikan|pinjaman yang diberikan|penyaluran kredit",
    "npl gross": r"(?:npl|non[ -]performing loans?)[ ()-]+(?:rasio )?gross|gross[ ()-]+(?:npl|non[ -]performing loans?)|npl bruto",
    "car": r"capital adequacy ratio|kewajiban penyediaan modal minimum|\bcar\b",
    "roa": r"return on (?:total )?assets?(?: \(roa\))?|\broa\b",
}

PAGE_GUIDES = re.compile(
    r"bank only|tidak konsolidasi|\bindividual\b|\bsecara individu\b|"
    r"dalam (?:jutaan?|miliar|triliun) rupiah|in (?:idr )?(?:millions?|billions?|trillions?)"
    r"|laporan (?:posisi|neraca|laba rugi).*konsolidasian|consolidated statements? of"
    r"|\b(?:posisi keuangan|financial position)\b",
    re.I,
)


def metric_patterns(question):
    query = question.lower()
    return [pattern for word, pattern in METRIC_PHRASES.items() if re.search(rf"\b{word}(?:nya)?\b", query)]


def numeric_phrase_score(text, patterns):
    normalized = " ".join(text.casefold().split())
    score = 0
    for pattern in patterns:
        row_pattern = rf"(?im)^\s*(?:{pattern})(?:\d|\*+|\s*\(%\))?\s{{2,}}(?:-?\d|\()"
        if re.search(row_pattern, text):
            score += 4
            continue
        for match in re.finditer(pattern, normalized):
            nearby = normalized[max(0, match.start() - 22):match.end() + 100]
            if re.search(r"\d+[,.]\d+|\d+\s*(?:%|orang)|\b(?:rp|idr)\s*\d", nearby):
                score += 1
                break
    return score


def subqueries(question):
    lower = question.casefold()
    fields = [field for field in METRIC_PHRASES if re.search(rf"\b{field}(?:nya)?\b", lower)]
    banks, years = query_scope(question)
    if not fields or not banks or not years:
        return [question]
    qualifiers = " ".join(word for word in ("konsolidasian", "individual") if word in lower)
    year_text = str(years[0]) if len(years) == 1 else f"{years[0]} sampai {years[-1]}"
    names = {
        "aset": "total aset", "karyawan": "jumlah karyawan", "liabilitas": "total liabilitas",
        "kredit": "total kredit dan pembiayaan",
    }
    return [f"{names.get(field, field)} {qualifiers} {' '.join(banks)} {year_text}".strip() for field in fields]


def tokenize(text):
    return re.findall(r"[^\W_]+", text.lower())


def unknown_banks(question):
    """Return bank names mentioned in the question that are not in the corpus."""
    lowered = question.lower()
    # Mask known multi-word bank aliases so words inside them aren't re-flagged.
    masked = lowered
    for alias in sorted(ALIASES, key=len, reverse=True):
        if "bank" in alias:
            masked = re.sub(rf"\b{re.escape(alias)}\b", " ", masked)
    found = []
    for match in re.finditer(r"\bbank\s+([a-z][a-z0-9&.-]*(?:\s+[a-z][a-z0-9&.-]*)?)", masked):
        tokens = match.group(1).split()
        first = tokens[0].strip(".,;:")
        if first in GENERIC_BANK_WORDS or first in ALIASES:
            continue
        name = first
        if len(tokens) > 1:
            second = tokens[1].strip(".,;:")
            if second not in GENERIC_BANK_WORDS and second not in ALIASES and not re.match(r"^(?:19|20)\d{2}$", second):
                name = f"{first} {second}"
        found.append(f"Bank {name.title()}")
    return found


def query_scope(question):
    lowered = question.lower()
    banks = sorted({bank for alias, bank in ALIASES.items() if re.search(rf"\b{alias}\b", lowered)})
    years = sorted({int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question)})
    if len(years) == 2 and re.search(r"\b(?:selama|periode|sampai|hingga|antara)\b|\d\s*[–—-]\s*\d", lowered):
        if years[1] - years[0] <= 10:
            if not re.search(r"\bantara\b", lowered):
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
        count = len(self.records)
        postings = {}
        lengths = np.empty(count, dtype=np.float32)
        for doc_id, item in enumerate(self.records):
            counts = Counter(tokenize(item["text"]))
            lengths[doc_id] = counts.total()
            for term, freq in counts.items():
                bucket = postings.get(term)
                if bucket is None:
                    postings[term] = ([doc_id], [freq])
                else:
                    bucket[0].append(doc_id)
                    bucket[1].append(freq)
        self.postings = {
            term: (np.asarray(docs, dtype=np.int32), np.asarray(freqs, dtype=np.float32))
            for term, (docs, freqs) in postings.items()
        }
        self.idf = {
            term: log(1 + (count - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, (docs, _) in self.postings.items()
        }
        self.lengths = lengths
        self.average_length = float(lengths.mean()) if count else 1.0
        self.layout = path.parent.name == "layout"
        self.page_counts = Counter()
        page = None
        preceding = []
        first = ""
        for row in self.records:
            report = row["bank"], row["year"]
            self.page_counts[report] = max(self.page_counts[report], row["page"])
            if not self.layout:
                continue
            key = (*report, row["page"])
            if key != page:
                page = key
                first = row["text"]
                preceding = []
            if first != row["text"]:
                heading = first.splitlines()[:11]
                hints = [line for line in preceding[-9:] if line not in heading]
                row["layout_context"] = "\n".join([*heading, *hints])
            for line in row["text"].splitlines():
                if PAGE_GUIDES.search(line) and line not in preceding:
                    preceding.append(line)

    def search(self, question, *, hybrid=True, filtered=True, k=10):
        queries = subqueries(question)
        if len(queries) == 1:
            return self._search_one(queries[0], hybrid=hybrid, filtered=filtered, k=k)

        pools = [self._search_one(query, hybrid=hybrid, filtered=filtered, k=k) for query in queries]
        result = []
        selected = set()
        for rank in range(max(map(len, pools), default=0)):
            for pool in pools:
                if rank >= len(pool):
                    continue
                row = pool[rank]
                key = row["bank"], row["year"], row["page"], row["text"]
                if key not in selected:
                    selected.add(key)
                    result.append(row)
                    if len(result) == k:
                        return result
        return result

    def _search_one(self, question, *, hybrid, filtered, k):
        banks, years = query_scope(question)
        candidates = np.array([
            i for i, row in enumerate(self.records)
            if not filtered or ((not banks or row["bank"] in banks) and (not years or row["year"] in years))
        ], dtype=np.intp)
        if not candidates.size:
            return []
        synonyms = " ".join(value for key, value in SEARCH_TERMS.items() if key in question.lower())
        vector = query_model().encode("query: " + " ".join((question, synonyms)).strip(), normalize_embeddings=True)
        dense = self.vectors[candidates] @ vector
        order = np.argsort(-dense, kind="stable")
        if hybrid:
            lexical = np.zeros(candidates.size, dtype=np.float64)
            doc_to_pos = np.full(len(self.records), -1, dtype=np.int32)
            doc_to_pos[candidates] = np.arange(candidates.size, dtype=np.int32)
            norm = 1.5 * (0.25 + 0.75 * self.lengths[candidates] / self.average_length)
            terms = set(tokenize(question))
            for term in (*ALIASES, "berapa", "apakah", "tahun", *map(str, YEARS)):
                terms.discard(term)
            for term in (terms | set(tokenize(synonyms))) & self.postings.keys():
                docs, freqs = self.postings[term]
                positions = doc_to_pos[docs]
                mask = positions >= 0
                if not np.any(mask):
                    continue
                pos = positions[mask]
                tf = freqs[mask]
                lexical[pos] += (1.0 if term in terms else 0.4) * self.idf[term] * tf * 2.5 / (tf + norm[pos])
            fused = np.zeros(candidates.size)
            fused[order] = 1 / (60 + np.arange(1, candidates.size + 1))
            lexical_order = np.argsort(-lexical, kind="stable")
            lexical_order = lexical_order[lexical[lexical_order] > 0]
            fused[lexical_order] += 1 / (60 + np.arange(1, lexical_order.size + 1))
            patterns = metric_patterns(question)
            if patterns:
                high_rank = np.argsort(-fused, kind="stable")[:max(k * 30, 200)]
                early_tables = (
                    position for position in lexical_order[:max(k * 200, 1000)]
                    if self._is_front_section(self.records[candidates[position]])
                )
                shortlist = set(high_rank) | set(early_tables)
                if filtered:
                    shortlist.update(
                        position for position, i in enumerate(candidates)
                        if self._is_front_section(self.records[i])
                    )
                for position in shortlist:
                    record = self.records[candidates[position]]
                    phrase = numeric_phrase_score(record["text"], patterns)
                    front_bonus = 0.025 if phrase >= 4 and self._is_front_section(record) else 0
                    scope = record["text"] + "\n" + record.get("layout_context", "")
                    scope_bonus = 0.015 if phrase >= 4 and "individual" in question and re.search(
                        r"bank only|tidak konsolidasi|\bindividual\b", scope, re.I,
                    ) else 0
                    fused[position] += 0.004 * phrase + front_bonus + scope_bonus
            order = np.argsort(-fused, kind="stable")
        ranked = [self.records[int(candidates[position])] for position in order]
        selected = []
        pages = set()
        reports = set()
        spread_reports = filtered and (len(years) > 1 or len(banks) > 1)
        if spread_reports:
            for row in ranked:
                report = row["bank"], row["year"]
                if report not in reports:
                    reports.add(report)
                    pages.add((*report, row["page"]))
                    selected.append(row)
                    if len(selected) == k:
                        return [self._with_header(item) for item in selected]
        for row in ranked:
            page = row["bank"], row["year"], row["page"]
            if page not in pages:
                pages.add(page)
                selected.append(row)
                if len(selected) == k:
                    break
        return [self._with_header(item) for item in selected]

    def _is_front_section(self, row):
        total = self.page_counts[row["bank"], row["year"]]
        if total <= 0:
            return False
        upper = min(48, max(20, int(total * 0.09)))
        start = 5 if total > 20 else 1
        return start <= row["page"] <= upper

    def _with_header(self, row):
        if "layout_context" not in row:
            return row
        return {
            "bank": row["bank"], "year": row["year"], "page": row["page"],
            "text": row["layout_context"] + "\n\n" + row["text"],
        }


@lru_cache(maxsize=2)
def load_index(strategy, revision):
    return Index(INDICES / strategy / "index.npz")


def get_index(strategy):
    path = INDICES / strategy / "index.npz"
    return load_index(strategy, path.stat().st_mtime_ns)
