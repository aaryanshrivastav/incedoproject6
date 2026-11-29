"""Unit tests for OCR (CER/WER) and ingestion/latency metric utilities."""

import pytest

from kb.evaluation.metrics.ingestion import compute_chunk_token_stats, compute_latency_stats
from kb.evaluation.metrics.ocr import character_error_rate, evaluate_ocr_samples, word_error_rate


def test_cer_and_wer_calculations() -> None:
    """CER and WER return 0.0 on exact match and expected ratios on substitutions."""
    assert character_error_rate("hello world", "hello world") == pytest.approx(0.0)
    assert word_error_rate("hello world", "hello world") == pytest.approx(0.0)

    # "cat" -> "cut" (1 char sub out of 3 = 1/3; 1 word sub out of 1 = 1.0)
    assert character_error_rate("cat", "cut") == pytest.approx(1 / 3)
    assert word_error_rate("cat", "cut") == pytest.approx(1.0)

    report = evaluate_ocr_samples([("scan.pdf", "alpha beta", "alpha gamma")])
    assert report.sample_count == 1
    assert report.mean_wer == pytest.approx(0.5)


def test_chunk_token_and_latency_stats() -> None:
    """compute_chunk_token_stats and compute_latency_stats compute min/p50/p95/max."""
    empty_tok = compute_chunk_token_stats([])
    assert empty_tok.chunk_count == 0

    stats = compute_chunk_token_stats([100, 200, 300, 400, 500])
    assert stats.chunk_count == 5
    assert stats.min_tokens == 100
    assert stats.p50_tokens == pytest.approx(300.0)
    assert stats.max_tokens == 500

    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert lat.count == 5
    assert lat.p50_ms == pytest.approx(30.0)
    assert lat.mean_ms == pytest.approx(30.0)
