"""Extract operands from a financial table when its heading and year columns survive."""

import re

from retrieval import query_scope

FIELDS = {
    "aset": ("Total aset", r"(?:total|jumlah) (?:aset|assets)"),
    "laba bersih": ("Laba bersih", r"laba bersih|laba tahun berjalan|net income|net profit|(?:income|profit) for the year"),
    "liabilitas": ("Total liabilitas", r"(?:total|jumlah) (?:liabilitas|liabilities)"),
    "kredit": ("Total kredit dan pembiayaan", r"total (?:kredit|pinjaman|loans(?: and financing(?: provided)?)?)|loans, sharia receivables, and financing"),
    "npl gross": ("NPL Gross", r"npl (?:bruto|gross)|(?:non[ -]performing loans?)(?: \(npl\))? gross"),
    "car": ("CAR", r"rasio kecukupan modal(?: \([^)]*\))?(?: tidak konsolidasi)?|capital adequacy ratio(?: \([^)]*\))?|car"),
    "roa": ("ROA", r"return on assets?(?: \(roa\))?|roa"),
    "karyawan": ("Jumlah karyawan", r"jumlah (?:pegawai|karyawan)|total (?:employees|workforce)|number of employees"),
}
PERCENT_FIELDS = {"npl gross", "car", "roa"}
MONEY_UNITS = {
    "juta rupiah": r"juta(?:an)? rupiah|idr million(?:s)?|million(?:s)? (?:of )?rupiah|rp[ -]juta|rp[ -]million",
    "miliar rupiah": r"miliar(?:an)? rupiah|idr billion|billion(?:s)? (?:of )?rupiah|rp[ -]miliar|rp[ -]billion",
    "triliun rupiah": r"triliun rupiah|idr trillion|trillion(?:s)? (?:of )?rupiah|rp[ -]triliun",
}
VALUE = r"(?<![\w.,])-?\d+(?:[.,]\d+)*(?![\w.,])"


ID_CONTEXT_RE = re.compile(
    r"\bdalam\s+(?:juta(?:an)?|miliar(?:an)?|triliun)\s+rupiah\b|\bjumlah\s+(?:aset|liabilitas|kredit|pegawai|karyawan)\b|\blaporan\s+keuangan\b|\bikhtisar\s+(?:data\s+)?keuangan\b",
    re.I,
)
EN_CONTEXT_RE = re.compile(
    r"\bin\s+(?:idr\s+)?(?:millions?|billions?|trillions?)\b|\bidr\s+(?:millions?|billions?|trillions?)\b|\bmull?ions?\s+of\s+rupiah\b|\bfinancial\s+highlights\b|\bfinancial\s+statements?\b",
    re.I,
)


def detect_decimal_separator(value, local_text, chunk_text):
    """Infer decimal separator from number syntax first, then local language cues."""
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3}){2,}", value) or re.search(r"\.\d{3},\d{1,4}$", value):
        return ","
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3}){2,}", value) or re.search(r",\d{3}\.\d{1,4}$", value):
        return "."
    if "," in value and "." not in value:
        # e.g. "2,5" is likely Indonesian decimal; "60,425" without second group uses context
        if re.search(r",\d{1,2}$", value):
            return ","
    if "." in value and "," not in value:
        if re.search(r"\.\d{1,2}$", value):
            return "."
    for scope in (local_text, chunk_text):
        id_hits = len(ID_CONTEXT_RE.findall(scope))
        en_hits = len(EN_CONTEXT_RE.findall(scope))
        if id_hits > en_hits:
            return ","
        if en_hits > id_hits:
            return "."
    return "."


def _extract_candidate(chunk, bank, field, year, question):
    if chunk["bank"] != bank:
        return None
    text = chunk["text"]
    lower = text.casefold()
    label, pattern = FIELDS[field]
    if re.search(
        r"operational performance of subsidiary|performance of subsidiaries|kinerja operasional (?:entitas|perusahaan) anak|ikhtisar (?:entitas|perusahaan) anak",
        lower,
    ):
        return None
    if "individual" in question or "individu" in question or "bank only" in question:
        if not re.search(r"\bindividua?l?\b|\bbank saja\b|\bbank only\b|tidak konsolidasi|bank secara individual", lower):
            return None
    elif "konsolidas" in question and not re.search(r"konsolid|consolidat|dan entitas anak|and subsidiar", lower):
        if re.search(r"laporan posisi keuangan|statement of financial position", lower):
            label = f"{label} laporan posisi keuangan"
        else:
            return None
    rows = text.splitlines()
    year_columns = []
    for line in rows:
        candidates = list(re.finditer(r"(?<![\d.,–—-])20\d{2}(?![\d.,–—-])", line))
        years = [int(item[0]) for item in candidates]
        for i in range(len(years) - 1):
            if years[i] != chunk["year"] or years[i] <= years[i + 1]:
                continue
            stop = years[i + 1:].index(years[i]) + i + 1 if years[i] in years[i + 1:] else len(years)
            year_columns.extend(
                (candidates[i].end(), item.end())
                for item in candidates[i:stop] if int(item[0]) == year
            )
    if not year_columns:
        return None
    unit = "%" if field in PERCENT_FIELDS else "orang" if field == "karyawan" else None
    if unit is None:
        units = [name for name, regex in MONEY_UNITS.items() if re.search(regex, lower)]
        if len(units) != 1:
            return None
        unit = units[0]
    if field == "roa" and chunk["page"] > 48 and not re.search(
        r"bank only|bank secara individual|rasio[- ]rasio keuangan|financial ratios|analisis rasio keuangan",
        lower,
    ):
        return None
    for idx, original in enumerate(rows):
        line = original
        if field == "kredit":
            line = re.sub(r"^(\s*Total Kredit)\d(?=\s{2,})", r"\1", line, flags=re.I)
        match = re.match(rf"\s*(?:{pattern})(?:\s*\(%\))?(?:\d|\*+)?\s{{2,}}(.+)", line, re.I)
        if match is None or not re.match(r"\(?-?\d", match.group(1)):
            continue
        values = list(re.compile(VALUE).finditer(line, match.start(1)))
        if len(values) < 2:
            continue
        first_column, target_column = min(year_columns, key=lambda ends: abs(values[0].end() - ends[0]))
        if abs(values[0].end() - first_column) > 14:
            continue
        nearest = min(values, key=lambda item: abs(item.end() - target_column))
        if abs(nearest.end() - target_column) > 12:
            continue
        value = nearest[0]
        if unit == "%" and not ("%" in line or re.search(r"rasio|ratio|\(%\)", lower)):
            continue
        if unit == "%":
            decimal_separator = "," if "," in value else "."
        else:
            local_text = "\n".join(rows[max(0, idx - 6):idx + 2])
            decimal_separator = detect_decimal_separator(value, local_text, text)
        return dict(label=label, year=year, number=value, unit=unit, quote=original.strip(),
                    decimal_separator=decimal_separator)
    return None


HEADCOUNT_PATTERNS = (
    lambda year: rf"\b(?:pegawai|karyawan)\b.{{0,32}}(?:per|akhir|di|pada)\s+(?:bulan\s+)?(?:desember|december)?\s*{year}(?P<quote>\s+(?:sebanyak|berjumlah|mencapai|tercatat)\s+(?P<number>\d[\d.,]*)\s+orang)\b",
    lambda year: rf"\b(?:jumlah|total)\s+(?:pegawai|karyawan|employees?|workforce)\b.{{0,32}}{year}(?P<quote>.{{0,24}}?(?P<number>\d[\d.,]*)\s+(?:orang|employees?))\b",
)


def headcount(banks, years, chunks):
    if len(years) != 1:
        return []
    bank, year = banks[0], years[0]
    for slot, row in enumerate(chunks, 1):
        if row["bank"] != bank or row["year"] != year:
            continue
        text = " ".join(row["text"].split())
        for builder in HEADCOUNT_PATTERNS:
            match = re.search(builder(year), text, re.I)
            if match:
                number = match["number"]
                sep = detect_decimal_separator(number, match.group(0), text)
                return [dict(
                    chunk=slot, label="Jumlah karyawan", year=year, number=number, unit="orang",
                    quote=match["quote"].strip(), decimal_separator=sep,
                )]
    return []


def read_tables(question, chunks, operation):
    banks, years = query_scope(question)
    if len(banks) != 1 or not years:
        return []
    lower = question.casefold()
    fields = [field for field in FIELDS if re.search(rf"\b{field}(?:nya)?\b", lower)]
    if not fields:
        return []
    if fields == ["karyawan"] and (fact := headcount(banks, years, chunks)):
        return fact
    if operation in {"growth", "cagr", "difference"} and len(fields) != 1:
        return []
    if operation in {"growth", "cagr", "difference"}:
        years = sorted({min(years), max(years)})
    facts = []
    for field in fields:
        for year in years:
            ordered = sorted(enumerate(chunks, 1), key=lambda item: (
                not (6 <= item[1]["page"] <= 48),
                item[1]["year"] != year,
            ))
            for slot, chunk in ordered:
                candidate = _extract_candidate(chunk, banks[0], field, year, lower)
                if candidate is not None:
                    facts.append(candidate | {"chunk": slot})
                    break
            else:
                return []
    return facts


def earnings_summary_chunks(index, question, k):
    """Find the annual financial performance table for a single bank and year."""
    banks, years = query_scope(question)
    if not index.layout or len(banks) != 1 or len(years) != 1:
        return []
    bank, year = banks[0], years[0]
    summary = re.compile(r"financial highlight|ikhtisar (?:data )?keuangan|financial ratios", re.I)
    row_label = FIELDS["laba bersih"][1]
    facts = []
    heading = ""
    heading_page = 0
    seen = set()
    for row in index.records:
        if row["bank"] != bank or row["year"] != year or not 6 <= row["page"] <= 48:
            continue
        raw = row["text"]
        page = row["page"]
        if summary.search(raw):
            units = [
                line for line in raw.splitlines()
                if any(re.search(regex, line, re.I) for regex in MONEY_UNITS.values())
            ]
            if units:
                heading, heading_page = "\n".join(units[:2]), page
        if page in seen or not re.search(rf"(?im)^\s*(?:{row_label})\s{{2,}}\d", raw):
            continue
        lead = row.get("layout_context", "")
        prior = heading if 0 <= page - heading_page <= 5 else ""
        candidate = dict(
            bank=bank, year=year, page=page,
            text="\n\n".join(part for part in (lead, prior, raw) if part),
        )
        if _extract_candidate(candidate, bank, "laba bersih", year, question.casefold()):
            facts.append(candidate)
            seen.add(page)
            if len(facts) == k:
                break
    return facts
