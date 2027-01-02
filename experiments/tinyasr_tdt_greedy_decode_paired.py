#!/usr/bin/env python3
"""Native TDT decoder wrapper that retains per-clip error counts only."""
from __future__ import annotations
import sys
import tinyasr_tdt_greedy_decode_smoke as native

_ORIGINAL_METRICS = native._metrics


def _metrics_with_clip_counts(rows):
    summary = _ORIGINAL_METRICS(rows)
    per_clip = []
    next_index = {}
    for language, reference, hypothesis, emitted_tokens in rows:
        ref = native._normalize(reference)
        hyp = native._normalize(hypothesis)
        ref_words, hyp_words = ref.split(), hyp.split()
        ref_chars = [c for c in ref if not c.isspace()]
        hyp_chars = [c for c in hyp if not c.isspace()]
        clip_index = next_index.get(language, 0)
        next_index[language] = clip_index + 1
        per_clip.append({
            "language": language,
            "clip_index": clip_index,
            "word_errors": native._edit_distance(ref_words, hyp_words),
            "reference_words": len(ref_words),
            "hypothesis_words": len(hyp_words),
            "char_errors": native._edit_distance(ref_chars, hyp_chars),
            "reference_characters": len(ref_chars),
            "hypothesis_characters": len(hyp_chars),
            "emitted_tokens": int(emitted_tokens),
            "blank_output": not bool(hyp),
        })
    summary["per_clip_error_counts"] = per_clip
    summary["per_clip_error_counts_only"] = True
    return summary


native._metrics = _metrics_with_clip_counts


def self_test():
    rows = [
        ("as", "hello world", "hello there", 2),
        ("bn", "one two", "one two", 2),
        ("or", "ଓଡ଼ିଆ", "ଓଡ଼ିଆ", 1),
    ]
    result = _metrics_with_clip_counts(rows)
    assert result["examples"] == 3
    assert result["per_clip_error_counts_only"] is True
    assert len(result["per_clip_error_counts"]) == 3
    assert result["per_clip_error_counts"][0]["word_errors"] == 1
    assert "reference" not in result["per_clip_error_counts"][0]
    assert "hypothesis" not in result["per_clip_error_counts"][0]
    print({"status": "passed", "checks": ["original-metrics-delegation", "per-clip-error-counts", "no-raw-text-fields"]})


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        native.main()
