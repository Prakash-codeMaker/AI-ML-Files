#!/usr/bin/env python3
"""DEV-only, same-audio four-language competitive ASR benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from sovereign_fast.transcribe import (
    SRAVAANI_LANGUAGES, PRAVEGA_REV, SRAVAANI_REV,
    normalize_language, read_audio, transcribe_one,
    load_pravega, load_sravaani,
)

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
OMNIASR_MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
OMNIASR_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
MODELS = ("pravega_beam", "pravega_greedy", "sravaani_int8", "omniasr_ctc_300m_v2")
REVISIONS = {
    "pravega_beam": PRAVEGA_REV,
    "pravega_greedy": PRAVEGA_REV,
    "sravaani_int8": SRAVAANI_REV,
    "omniasr_ctc_300m_v2": OMNIASR_REVISION,
}
REQUIRED = (
    "audio_sha256", "language", "audio_path", "speaker_hmac", "transcript",
    "license", "license_source", "dataset_id", "dataset_revision", "split",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hex64(value: Any, field: str, row_no: int) -> str:
    value = str(value or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"row {row_no}: {field} must be a 64-character hex digest")
    return value


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).casefold()
    chars = []
    for char in text:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: list[str] | str, right: list[str] | str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score_pair(reference: str, hypothesis: str) -> dict[str, int]:
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    words = ref.split()
    return {
        "wer_errors": edit_distance(words, hyp.split()),
        "wer_units": len(words),
        "cer_errors": edit_distance(ref, hyp),
        "cer_units": len(ref),
    }


def validate_manifest(rows: list[dict[str, Any]], audio_root: Path,
                      train_speakers: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not rows:
        raise ValueError("DEV manifest is empty")
    if not train_speakers:
        raise ValueError("TRAIN speaker manifest is empty; cannot verify speaker-disjoint DEV")
    root = audio_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)

    prepared = []
    seen_audio, speakers = set(), defaultdict(set)
    dataset_ids, dataset_revisions = set(), set()
    licenses, license_sources = set(), set()
    counts = defaultdict(int)
    for i, raw in enumerate(rows, 1):
        missing = [key for key in REQUIRED if not str(raw.get(key) or "").strip()]
        if missing:
            raise ValueError(f"row {i}: missing required fields {missing}")
        split = str(raw["split"]).strip().lower()
        if split == "test":
            raise ValueError("TEST rows are forbidden in this initial sweep")
        if split != "dev":
            raise ValueError(f"row {i}: only split='dev' is accepted")
        language = normalize_language(str(raw["language"]))
        if language not in LANGUAGES:
            raise ValueError(f"row {i}: {language} is outside the four-language sweep")
        audio_hash = hex64(raw["audio_sha256"], "audio_sha256", i)
        speaker = hex64(raw["speaker_hmac"], "speaker_hmac", i)
        if audio_hash in seen_audio:
            raise ValueError(f"duplicate audio SHA-256: {audio_hash}")
        seen_audio.add(audio_hash)
        if not normalize_text(str(raw["transcript"])):
            raise ValueError(f"row {i}: reference is empty after normalization")
        relative = Path(str(raw["audio_path"]))
        path = (relative if relative.is_absolute() else root / relative).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"row {i}: audio_path escapes --audio-root")
        if not path.is_file():
            raise FileNotFoundError(f"row {i}: audio file not found")
        if sha256_file(path) != audio_hash:
            raise ValueError(f"row {i}: audio SHA-256 mismatch")
        dataset_ids.add(str(raw["dataset_id"]).strip())
        dataset_revisions.add(str(raw["dataset_revision"]).strip())
        licenses.add(str(raw["license"]).strip())
        license_sources.add(str(raw["license_source"]).strip())
        speakers[language].add(speaker)
        counts[language] += 1
        prepared.append({
            "audio_sha256": audio_hash, "language": language,
            "audio_path": str(path), "speaker_hmac": speaker,
            "transcript": str(raw["transcript"]).strip(),
        })

    dev_speakers = {speaker for items in speakers.values() for speaker in items}
    overlap = dev_speakers & train_speakers
    if overlap:
        raise ValueError(f"TRAIN/DEV speaker HMAC overlap: {len(overlap)}")
    if len(dataset_revisions) != 1:
        raise ValueError("all DEV clips must use one dataset revision; per-language release IDs may differ")
    revision = next(iter(dataset_revisions))
    if revision.lower() in {"main", "master", "latest", "stable", "unknown", "tbd"}:
        raise ValueError("dataset_revision must be immutable, not a moving branch/tag")
    missing_languages = sorted(set(LANGUAGES) - set(counts))
    if missing_languages:
        raise ValueError(f"missing required languages: {missing_languages}")
    small = {lang: len(speakers[lang]) for lang in LANGUAGES if len(speakers[lang]) < 2}
    if small:
        raise ValueError(f"each language needs at least two held-out speakers: {small}")
    return prepared, {
        "dataset_id": next(iter(dataset_ids)) if len(dataset_ids) == 1 else None,
        "dataset_ids": sorted(dataset_ids), "dataset_revision": revision,
        "licenses": sorted(licenses), "license_sources": sorted(license_sources),
        "split": "dev", "languages": list(LANGUAGES), "rows": len(prepared),
        "per_language_rows": dict(sorted(counts.items())),
        "per_language_speakers": {lang: len(speakers[lang]) for lang in LANGUAGES},
        "train_speaker_clusters_checked": len(train_speakers),
        "speaker_disjoint_from_train": True, "test_accessed": False,
    }


def load_benchmark_model(name: str, language: str, threads: int, offline: bool):
    if name == "pravega_beam":
        model, _ = load_pravega(language, "beam", threads, offline)
        return model, {"backend": "pravega", "decoder": "beam", "language": language}, PRAVEGA_REV
    if name == "pravega_greedy":
        model, _ = load_pravega(language, "greedy", threads, offline)
        return model, {"backend": "pravega", "decoder": "greedy", "language": language}, PRAVEGA_REV
    if name == "sravaani_int8":
        if language not in SRAVAANI_LANGUAGES:
            raise ValueError(f"SraVaani INT8 does not declare support for {language}")
        model, _ = load_sravaani(threads, offline)
        return model, {"backend": "sravaani_int8", "decoder": "greedy", "language": language}, SRAVAANI_REV
    if name == "omniasr_ctc_300m_v2":
        try:
            import torch
            from transformers import AutoModelForCTC, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "OmniASR requires CPU PyTorch and Transformers. Install the pinned "
                "benchmark extras from experiments/requirements-competitive-asr.txt"
            ) from exc
        processor = AutoProcessor.from_pretrained(
            OMNIASR_MODEL_ID, revision=OMNIASR_REVISION,
            local_files_only=offline,
        )
        model = AutoModelForCTC.from_pretrained(
            OMNIASR_MODEL_ID, revision=OMNIASR_REVISION,
            dtype=torch.float32, low_cpu_mem_usage=True,
            local_files_only=offline,
        ).to("cpu")
        model.eval()
        return (model, processor), {
            "backend": "omniasr_ctc", "decoder": "greedy", "language": "multilingual",
        }, OMNIASR_REVISION
    raise ValueError(f"unknown model: {name}")


def transcribe_candidate(model, route, audio, duration):
    if route["backend"] != "omniasr_ctc":
        return transcribe_one(model, route, audio, duration)
    import torch
    recognizer, processor = model
    inputs = processor(audio, sampling_rate=16_000, return_tensors="pt")
    started = time.perf_counter()
    with torch.inference_mode():
        logits = recognizer(**inputs).logits
        token_ids = torch.argmax(logits, dim=-1)
        hypothesis = processor.batch_decode(token_ids, skip_special_tokens=True)[0]
    return str(hypothesis), time.perf_counter() - started, None


def aggregate(scored: list[dict[str, Any]]) -> dict[str, Any]:
    by_language = defaultdict(list)
    for row in scored:
        by_language[row["language"]].append(row)
    per_language = {}
    for lang in LANGUAGES:
        rows = by_language.get(lang, [])
        if not rows:
            continue
        we, wu = sum(x["wer_errors"] for x in rows), sum(x["wer_units"] for x in rows)
        ce, cu = sum(x["cer_errors"] for x in rows), sum(x["cer_units"] for x in rows)
        per_language[lang] = {
            "clips": len(rows), "speakers": len({x["speaker_hmac"] for x in rows}),
            "WER": we / wu if wu else None, "CER": ce / cu if cu else None,
            "wer_errors": we, "wer_units": wu, "cer_errors": ce, "cer_units": cu,
        }
    covered = [v for v in per_language.values() if v["WER"] is not None]
    full = set(per_language) == set(LANGUAGES)
    latency = sorted(x["latency_seconds"] for x in scored)
    rtf = sorted(x["latency_seconds"] / x["audio_seconds"] for x in scored if x["audio_seconds"] > 0)

    def pct(values, q):
        if not values:
            return None
        pos = (len(values) - 1) * q
        lo, hi = int(pos), min(len(values) - 1, int(pos) + 1)
        return values[lo] * (hi - pos) + values[hi] * (pos - lo)

    mw = statistics.mean(x["WER"] for x in covered) if covered else None
    mc = statistics.mean(x["CER"] for x in covered) if covered else None
    return {
        "per_language": per_language,
        "micro_WER": sum(x["wer_errors"] for x in covered) / sum(x["wer_units"] for x in covered),
        "micro_CER": sum(x["cer_errors"] for x in covered) / sum(x["cer_units"] for x in covered),
        "macro_WER": mw if full else None, "macro_CER": mc if full else None,
        "macro_WER_on_covered_languages": mw, "macro_CER_on_covered_languages": mc,
        "coverage_complete": full, "coverage_languages": sorted(per_language),
        "latency_seconds": {"mean": statistics.mean(latency) if latency else None,
                            "p50": pct(latency, .5), "p90": pct(latency, .9)},
        "real_time_factor": {"mean": statistics.mean(rtf) if rtf else None,
                             "p50": pct(rtf, .5), "p90": pct(rtf, .9)},
    }


def _speaker_groups(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["language"]][row["speaker_hmac"]].append(row)
    return grouped


def bootstrap_ci(scored_by_model: dict[str, list[dict[str, Any]]],
                 baseline: str, replicates: int, seed: int) -> dict[str, Any]:
    grouped = {name: _speaker_groups(rows) for name, rows in scored_by_model.items()}
    if baseline not in grouped:
        return {"note": "include pravega_beam for paired bootstrap intervals"}
    baseline_hashes = {row["audio_sha256"] for row in scored_by_model[baseline]}
    baseline_speaker_languages = defaultdict(set)
    for row in scored_by_model[baseline]:
        baseline_speaker_languages[row["speaker_hmac"]].add(row["language"])
    # Resample globally by contributor-HMAC membership signature. This keeps a
    # speaker who appears in multiple languages as one cluster, while preserving
    # each language's cluster count in every replicate.
    strata = defaultdict(list)
    for speaker, languages in baseline_speaker_languages.items():
        strata[tuple(sorted(languages))].append(speaker)

    rng = random.Random(seed)
    values = {name: [] for name in grouped}
    paired = {name: [] for name in grouped if name != baseline}
    for _ in range(replicates):
        multiplicity = defaultdict(int)
        for speakers in strata.values():
            for _slot in speakers:
                multiplicity[rng.choice(speakers)] += 1

        draw = {}
        for name, groups in grouped.items():
            model_hashes = {row["audio_sha256"] for row in scored_by_model[name]}
            if (model_hashes != baseline_hashes
                    or not set(LANGUAGES) <= set(groups)):
                draw[name] = float("nan")
                continue
            rates = []
            valid = True
            for lang in LANGUAGES:
                errors = units = 0
                for speaker, count in multiplicity.items():
                    for row in groups[lang].get(speaker, []):
                        errors += row["wer_errors"] * count
                        units += row["wer_units"] * count
                if units == 0:
                    valid = False
                    break
                rates.append(errors / units)
            draw[name] = statistics.mean(rates) if valid else float("nan")
            if valid:
                values[name].append(draw[name])
        for name in paired:
            if draw[baseline] == draw[baseline] and draw[name] == draw[name]:
                paired[name].append((draw[baseline] - draw[name]) * 100.0)

    def interval(items):
        if not items:
            return None
        items = sorted(items)
        return {"lower_95": items[int(.025 * (len(items) - 1))],
                "upper_95": items[int(.975 * (len(items) - 1))]}

    return {
        "replicates": replicates, "seed": seed,
        "macro_WER_CI": {name: interval(items) for name, items in values.items()},
        "paired_improvement_vs_pravega_beam_pp_CI": {name: interval(items) for name, items in paired.items()},
        "method": "paired contributor-cluster percentile bootstrap, stratified by cross-language membership signature; identical draws across full-coverage models",
    }

def run_benchmark(rows, audio_root, train_speakers, out_dir, models,
                  threads=4, offline=False, limit_per_language=None,
                  bootstrap_replicates=1000, bootstrap_seed=20261229):
    if not models or len(set(models)) != len(models) or set(models) - set(MODELS):
        raise ValueError("models must be a non-empty, unique subset of the pinned model registry")
    if not 1 <= threads <= 64:
        raise ValueError("threads must be between 1 and 64")
    if limit_per_language is not None and limit_per_language < 1:
        raise ValueError("limit_per_language must be positive")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    prepared, dataset = validate_manifest(rows, audio_root, train_speakers)
    selected = prepared
    if limit_per_language is not None:
        selected = []
        for lang in LANGUAGES:
            clips = sorted((x for x in prepared if x["language"] == lang),
                           key=lambda x: x["audio_sha256"])
            selected.extend(clips[:limit_per_language])
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    scored = {name: [] for name in models}
    coverage = {name: {} for name in models}
    tmp, hyp_path = out_dir / "hypotheses.jsonl.tmp", out_dir / "hypotheses.jsonl"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for name in models:
                if name == "omniasr_ctc_300m_v2":
                    model, route, revision = load_benchmark_model(name, "hindi", threads, offline)
                    try:
                        for row in selected:
                            audio, duration, _ = read_audio(row["audio_path"])
                            hypothesis, latency, _ = transcribe_candidate(model, route, audio, duration)
                            handle.write(json.dumps({
                                "audio_sha256": row["audio_sha256"], "language": row["language"],
                                "model": name, "model_revision": revision,
                                "decoder": route["decoder"], "hypothesis": hypothesis,
                                "latency_seconds": latency, "audio_seconds": duration,
                            }, ensure_ascii=False, sort_keys=True) + "\n")
                            scored[name].append({
                                **score_pair(row["transcript"], hypothesis),
                                "audio_sha256": row["audio_sha256"], "language": row["language"],
                                "speaker_hmac": row["speaker_hmac"],
                                "latency_seconds": latency, "audio_seconds": duration,
                            })
                            coverage[name][row["language"]] = "evaluated"
                    finally:
                        del model
                    continue
                for lang in LANGUAGES:
                    if name == "sravaani_int8" and lang not in SRAVAANI_LANGUAGES:
                        coverage[name][lang] = "unsupported"
                        continue
                    model, route, revision = load_benchmark_model(name, lang, threads, offline)
                    try:
                        for row in selected:
                            if row["language"] != lang:
                                continue
                            audio, duration, _ = read_audio(row["audio_path"])
                            hypothesis, latency, _ = transcribe_candidate(model, route, audio, duration)
                            handle.write(json.dumps({
                                "audio_sha256": row["audio_sha256"], "language": lang,
                                "model": name, "model_revision": revision,
                                "decoder": route["decoder"], "hypothesis": hypothesis,
                                "latency_seconds": latency, "audio_seconds": duration,
                            }, ensure_ascii=False, sort_keys=True) + "\n")
                            scored[name].append({
                                **score_pair(row["transcript"], hypothesis),
                                "audio_sha256": row["audio_sha256"], "language": lang,
                                "speaker_hmac": row["speaker_hmac"],
                                "latency_seconds": latency, "audio_seconds": duration,
                            })
                        coverage[name][lang] = "evaluated"
                    finally:
                        del model
        tmp.replace(hyp_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    metrics = {name: aggregate(items) for name, items in scored.items()}
    intervals = bootstrap_ci(scored, "pravega_beam", bootstrap_replicates, bootstrap_seed) \
        if "pravega_beam" in scored else {"note": "paired intervals require pravega_beam"}
    paired = {}
    baseline_rows = scored.get("pravega_beam", [])
    if baseline_rows:
        baseline_by_hash = {row["audio_sha256"]: row for row in baseline_rows}
        for name, candidate_rows in scored.items():
            if name == "pravega_beam":
                continue
            candidate_by_hash = {row["audio_sha256"]: row for row in candidate_rows}
            common_hashes = set(baseline_by_hash) & set(candidate_by_hash)
            per_language = {}
            deltas = []
            for lang in LANGUAGES:
                common = [
                    digest for digest in common_hashes
                    if baseline_by_hash[digest]["language"] == lang
                ]
                if not common:
                    continue
                base_errors = sum(baseline_by_hash[h]["wer_errors"] for h in common)
                base_units = sum(baseline_by_hash[h]["wer_units"] for h in common)
                cand_errors = sum(candidate_by_hash[h]["wer_errors"] for h in common)
                cand_units = sum(candidate_by_hash[h]["wer_units"] for h in common)
                base_wer = base_errors / base_units
                cand_wer = cand_errors / cand_units
                delta_pp = 100.0 * (base_wer - cand_wer)
                deltas.append(delta_pp)
                per_language[lang] = {
                    "paired_clips": len(common),
                    "pravega_beam_WER": base_wer,
                    "candidate_WER": cand_wer,
                    "improvement_percentage_points": delta_pp,
                }
            item = {
                "coverage_languages": sorted(per_language),
                "per_language": per_language,
                "paired_clips": len(common_hashes),
                "shared_language_macro_WER_improvement_percentage_points": (
                    statistics.mean(deltas) if deltas else None
                ),
            }
            if set(per_language) == set(LANGUAGES) and len(common_hashes) == len(baseline_by_hash) == len(candidate_by_hash):
                baseline_macro = metrics["pravega_beam"]["macro_WER"]
                candidate_macro = metrics[name]["macro_WER"]
                delta = baseline_macro - candidate_macro
                item["four_language_macro_WER_improvement_percentage_points"] = 100.0 * delta
                item["four_language_relative_improvement_percent"] = (
                    None if baseline_macro == 0 else 100.0 * delta / baseline_macro
                )
            paired[name] = item

    summary = {
        "status": "completed", "protocol": "SOVEREIGN four-language competitive baseline sweep v1",
        "dataset": dataset, "evaluated_clips": len(selected),
        "smoke_limited": limit_per_language is not None,
        "limit_per_language": limit_per_language, "models": models,
        "model_revisions": {name: REVISIONS[name] for name in models},
        "coverage": coverage, "metrics": metrics,
        "paired_deltas_vs_pravega_beam": paired, "bootstrap": intervals,
        "metric_contract": {
            "normalization": "NFC, casefold, Unicode punctuation/symbol to spaces, collapsed whitespace; no transliteration/stemming",
            "WER": "whitespace-token edit distance divided by reference word count",
            "CER": "Unicode-codepoint edit distance divided by normalized reference codepoints, including spaces",
            "macro": "unweighted mean of four language rates; null unless all four are covered",
            "OIWER": "not computed; requires a verified multi-reference protocol",
        },
        "test_accessed": False, "references_exported": False,
        "speaker_ids_exported": False, "audio_exported": False,
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# SOVEREIGN Four-Language ASR Baseline Sweep", "",
        "**Boundary:** labelled DEV only. TEST is rejected and is not accessed.",
        "**Interpretation:** baseline selection only; this is not a claim of superiority.", "",
        f"- Dataset releases: {', '.join(dataset['dataset_ids'])} revision {dataset['dataset_revision']}",
        f"- Clips scored: {len(selected)}; smoke-limited: {limit_per_language is not None}",
        f"- Languages: {', '.join(LANGUAGES)}", "",
        "| Model | Languages | Macro WER %* | Micro WER % | Macro CER %* | Micro CER % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, result in metrics.items():
        macro_wer = result["macro_WER"] if result["coverage_complete"] else result["macro_WER_on_covered_languages"]
        macro_cer = result["macro_CER"] if result["coverage_complete"] else result["macro_CER_on_covered_languages"]
        pct = lambda x: "n/a" if x is None else f"{x * 100:.3f}"
        lines.append(f"| {name} | {', '.join(result['coverage_languages'])} | {pct(macro_wer)} | {pct(result['micro_WER'])} | {pct(macro_cer)} | {pct(result['micro_CER'])} |")
    lines += ["", "*Partial-coverage model macros are over supported languages only and are not comparable to a four-language macro.*",
              "", "## Paired 95% bootstrap intervals (WER percentage points)", "",
              "| Candidate vs Pravega beam | Lower 95% | Upper 95% |", "|---|---:|---:|"]
    for name, ci in intervals.get("paired_improvement_vs_pravega_beam_pp_CI", {}).items():
        if ci:
            lines.append(f"| {name} | {ci['lower_95']:.3f} | {ci['upper_95']:.3f} |")
    lines += ["", "## Per-language results", "", "| Model | Language | Clips | Speakers | WER % | CER % |",
              "|---|---|---:|---:|---:|---:|"]
    for name, result in metrics.items():
        for lang, score in result["per_language"].items():
            lines.append(f"| {name} | {lang} | {score['clips']} | {score['speakers']} | {score['WER'] * 100:.3f} | {score['CER'] * 100:.3f} |")
    lines += ["", "## Latency", "", "| Model | Mean latency (s) | P50 (s) | P90 (s) | Mean RTF |",
              "|---|---:|---:|---:|---:|"]
    for name, result in metrics.items():
        lat, rtf = result["latency_seconds"], result["real_time_factor"]
        fmt = lambda x: "n/a" if x is None else f"{x:.4f}"
        lines.append(f"| {name} | {fmt(lat['mean'])} | {fmt(lat['p50'])} | {fmt(lat['p90'])} | {fmt(rtf['mean'])} |")
    lines += ["", "## Safeguards", "",
              "- SraVaani INT8 is scored only for Bengali and Hindi; unsupported languages are not imputed.",
              "- OmniASR CTC 300M v2 is pinned to its immutable Apache-2.0 checkpoint revision and runs without a language hint.",
              "- OIWER is not reported because this benchmark has one reference per clip.",
              "- Bootstrap intervals describe DEV uncertainty, not locked-TEST confirmation.",
              "- Smoke-limited runs are pipeline checks only and must not support quality claims.",
              "- hypotheses.jsonl omits references, speaker HMACs and audio paths.", ""]
    (out_dir / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SOVEREIGN's four-language DEV-only ASR baseline sweep.")
    parser.add_argument("--manifest", type=Path, required=True, help="Labelled DEV-only JSONL manifest.")
    parser.add_argument("--train-speaker-manifest", type=Path, required=True,
                        help="JSONL with speaker_hmac and split='train'; raw speaker IDs are forbidden.")
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit-per-language", type=int, default=None,
                        help="Deterministic smoke cap; output is marked smoke_limited.")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261229)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        raise SystemExit("--models must not contain duplicates")
    train_rows = read_jsonl(args.train_speaker_manifest)
    train_speakers = set()
    for i, row in enumerate(train_rows, 1):
        if str(row.get("split") or "").lower() != "train":
            raise SystemExit(f"TRAIN-speaker row {i} must have split='train'")
        train_speakers.add(hex64(row.get("speaker_hmac"), "speaker_hmac", i))
    result = run_benchmark(
        read_jsonl(args.manifest), args.audio_root, train_speakers, args.out_dir, args.models,
        args.threads, args.offline, args.limit_per_language,
        args.bootstrap_replicates, args.bootstrap_seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
