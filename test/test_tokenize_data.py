from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import tokenize_data


@pytest.mark.parametrize("count,limit,train_ids", [
    (5, None, [2, 3, 4]),
    (5, 4, [2, 3]),
    (2, None, []),
])
def test_prefetched_rows_survive_eval_split(tmp_path, count, limit, train_ids):
    # A worker can read the entire input chunk before the writer closes eval.bin.
    def prefetch(fn, rows, chunksize):
        return iter([{"tokens": np.array([i])} for i, _, _ in rows])

    with patch.object(tokenize_data.mp, "Pool") as pool:
        pool.return_value.__enter__.return_value.imap.side_effect = prefetch
        tokenize_data.process_dataset(
            str(tmp_path), iter(range(count)), SimpleNamespace(vocab_size=32),
            "text", "train", max_tokens=limit, model_name="unused", first_is_eval=2,
        )

    def read_tokens(name):
        return np.fromfile(tmp_path / name, dtype=np.int32, offset=1024).tolist()

    assert read_tokens("eval.bin") == [0, 1]
    if train_ids:
        assert read_tokens("train-000.bin") == train_ids
    else:
        assert not (tmp_path / "train-000.bin").exists()
