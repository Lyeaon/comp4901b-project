"""Length-stratified sampling tests (no tokenizer, no GPU)."""
import pandas as pd
import pytest

from vrag.data.sft_prep import stratified_sample


def test_stratified_sample_balances_buckets():
    df = pd.DataFrame({"n_tokens": [500] * 10 + [3000] * 10 + [5000] * 10 + [7000] * 10})
    out = stratified_sample(df, per_bucket=3, edges=(2048, 4096, 6144, 8192), seed=1)
    assert len(out) == 12
    assert out.groupby("n_tokens").size().tolist() == [3, 3, 3, 3]


def test_stratified_sample_caps_at_bucket_size():
    df = pd.DataFrame({"n_tokens": [500] * 2 + [3000] * 10})
    out = stratified_sample(df, per_bucket=3, edges=(2048, 4096), seed=1)
    assert len(out) == 5
    assert int((out["n_tokens"] == 500).sum()) == 2


def test_stratified_sample_is_deterministic():
    df = pd.DataFrame({"n_tokens": [500] * 100 + [3000] * 100, "x": range(200)})
    a = stratified_sample(df, per_bucket=10, edges=(2048, 4096), seed=7)
    b = stratified_sample(df, per_bucket=10, edges=(2048, 4096), seed=7)
    assert a.equals(b)


def test_stratified_sample_requires_n_tokens():
    with pytest.raises(ValueError):
        stratified_sample(pd.DataFrame({"x": [1]}), per_bucket=1)
