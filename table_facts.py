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
    if "individual" in question or "individu" in question:
        if not re.search(r"\bindividua?l?\b|\bbank saja\b|\bbank only\b|tidak konsolidasi|bank secara individual", lower):
            return None
    elif "konsolidas" in question and not re.search(r"konsolid|consolidat|dan entitas anak|and subsidiar", lower):
        if field == "liabilitas" and re.search(r"laporan posisi keuangan|statement of financial position", lower):
            label = "Total liabilitas laporan posisi keuangan"
        else:
            return None
    rows = text.splitlines()
    year_columns = []
    decimal_separator = None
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
    if re.search(r"rupiah|\bjumlah\b|\bkeuangan\b", lower):
        decimal_separator = "," if re.search(r"\bdalam\b|\bjumlah\b|\bkeuangan\b", lower) else "."
    if re.search(r"financial highlights|idr million|of rupiah|\bfinancial statements\b", lower):
        decimal_separator = "."
    if field == "roa" and chunk["page"] > 48 and not re.search(
        r"bank only|bank secara individual|rasio[- ]rasio keuangan|financial ratios|analisis rasio keuangan",
        lower,
    ):
        return None
    for original in rows:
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
        elif decimal_separator is None:
            decimal_separator = "," if value.count(".") > 1 or re.search(r",\d{1,2}$", value) else "."
        return dict(label=label, year=year, number=value, unit=unit, quote=original.strip(),
                    decimal_separator=decimal_separator)
    return None


def headcount(banks, years, chunks):
    if len(years) != 1:
        return []
    bank, year = banks[0], years[0]
    for slot, row in enumerate(chunks, 1):
        if row["bank"] != bank or row["year"] != year:
            continue
        text = " ".join(row["text"].split())
        match = re.search(
            rf"\b(?:pegawai|karyawan)\b.{{0,28}}(?:per|akhir)\s+(?:bulan\s+)?desember {year}"
            r"(?P<quote>\s+sebanyak (?P<number>\d[\d.,]*) orang)\b",
            text, re.I,
        )
        if match:
            number = match["number"]
            return [dict(
                chunk=slot, label="Jumlah karyawan", year=year, number=number, unit="orang",
                quote=match["quote"].strip(), decimal_separator="," if "." in number else ".",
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
