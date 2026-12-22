"""Check that reported citations open and contain the quoted text."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from subprocess import CalledProcessError, check_output

from corpus import REPORT_IDS, REPORTS


@lru_cache(maxsize=None)
def get_page(report, page):
    if report not in REPORT_IDS or not isinstance(page, int) or page < 1:
        return ""
    path = REPORTS / f"{report}.pdf"
    try:
        contents = check_output(
            ["pdftotext", "-q", "-layout", "-f", str(page), "-l", str(page), str(path), "-"],
            text=True,
        )
    except CalledProcessError:
        return ""
    return " ".join(contents.split())


def audit(runs):
    for run in runs.values():
        checked = passed = 0
        for row in run["results"]:
            facts = row["facts"]
            for fact in facts:
                page = get_page(fact["report"], fact["page"])
                quote = " ".join(fact["quote"].split())
                fact["quote_on_pdf_page"] = bool(quote and quote in page)
            count = sum(fact["quote_on_pdf_page"] for fact in facts)
            checked += len(facts)
            passed += count
            row["citation_validity"] = count / len(facts) if facts else None
        run["citation_audit"] = {"passed": passed, "checked": checked, "method": "quote_on_pdf_page"}
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/experiments_ragas.json"))
    parser.add_argument("--output", type=Path, default=Path("results/experiments_audited.json"))
    args = parser.parse_args()
    results = audit(json.loads(args.input.read_text()))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
