"""OCR quality metrics (Character Error Rate and Word Error Rate)."""

from collections.abc import Sequence

from pydantic import BaseModel

from kb.ingestion.normalize import normalize_text


def _levenshtein(seq1: Sequence[str], seq2: Sequence[str]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    len1, len2 = len(seq1), len(seq2)
    if len1 == 0:
        return len2
    if len2 == 0:
        return len1

    prev = list(range(len2 + 1))
    for i, tok1 in enumerate(seq1, start=1):
        curr = [i]
        for j, tok2 in enumerate(seq2, start=1):
            cost = 0 if tok1 == tok2 else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute normalized Character Error Rate (CER) after text normalization."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(list(ref), list(hyp)) / len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute normalized Word Error Rate (WER) after text normalization."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


class OcrSampleResult(BaseModel):
    """OCR error metrics for a single scanned document."""

    source_uri: str
    cer: float
    wer: float


class OcrBenchmarkReport(BaseModel):
    """Aggregate OCR benchmark metrics across scanned documents."""

    sample_count: int
    mean_cer: float
    mean_wer: float
    samples: list[OcrSampleResult]


def evaluate_ocr_samples(samples: list[tuple[str, str, str]]) -> OcrBenchmarkReport:
    """Evaluate (source_uri, reference_text, ocr_text) tuples and aggregate CER/WER."""
    results = [
        OcrSampleResult(
            source_uri=uri,
            cer=character_error_rate(ref, hyp),
            wer=word_error_rate(ref, hyp),
        )
        for uri, ref, hyp in samples
    ]
    n = len(results)
    return OcrBenchmarkReport(
        sample_count=n,
        mean_cer=(sum(r.cer for r in results) / n) if n else 0.0,
        mean_wer=(sum(r.wer for r in results) / n) if n else 0.0,
        samples=results,
    )
