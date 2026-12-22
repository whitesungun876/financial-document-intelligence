"""Export promoted human overrides as sanitized regression fixtures.

The files in evals/feedback_cases/ are replayed by evals/run_evals.py on every CI run. They still
contain company names and addresses, so read them before you commit them.

Usage: python evals/sync_overrides.py [--database-url sqlite:///kyb.db] [--output-dir DIR]
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import make_url

from backend.core.case_manager import DEFAULT_DATABASE_URL, CaseManager
from backend.core.feedback import DEFAULT_FEEDBACK_DIR, export_overrides
from backend.domains.registry import PACKS


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export overrides to the eval suite.")
    parser.add_argument(
        "--database-url", default=os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FEEDBACK_DIR)
    args = parser.parse_args(argv)

    url = make_url(args.database_url)
    if url.get_backend_name() == "sqlite" and not Path(url.database or "").is_file():
        raise SystemExit(f"There is no case database at {url.database}.")
    candidates = CaseManager(args.database_url, PACKS).eval_candidates()
    report = export_overrides(candidates, PACKS, args.output_dir)
    print(f"Exported {len(report.exported)} override(s) to {args.output_dir}")
    for item in report.skipped:
        print(f"Skipped {item.case_id} {item.rule_id}: {item.reason}")


if __name__ == "__main__":
    main()
