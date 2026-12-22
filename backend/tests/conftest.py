import json
from pathlib import Path

import pytest

from evals.generate_synthetic_kyb import generate_dataset


@pytest.fixture(scope="session")
def dataset(tmp_path_factory) -> Path:
    """The synthetic KYB cases, generated once per test run."""
    output_dir = tmp_path_factory.mktemp("dataset")
    generate_dataset(output_dir)
    return output_dir


@pytest.fixture(scope="session")
def load_golden(dataset):
    def load(case_id: str) -> dict:
        return json.loads((dataset / case_id / "golden.json").read_text(encoding="utf-8"))

    return load
