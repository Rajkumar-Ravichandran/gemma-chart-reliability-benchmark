from pathlib import Path

import pytest

from chartscope.dataset import generate_dataset


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("chartscope") / "data"
    generate_dataset(path)
    return path

