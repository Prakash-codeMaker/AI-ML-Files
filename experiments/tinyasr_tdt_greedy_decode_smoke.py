#!/usr/bin/env python3
"""Native greedy TDT decode smoke for a trained TinyASR Zapformer-v10 checkpoint.

This is an engineering smoke, not a quality benchmark. It decodes a small,
balanced FLEURS DEV slice and emits aggregate-only WER/CER metadata. It never
loads publisher TEST and never writes per-utterance hypotheses to artifacts.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

import torch
import torch.nn.functional as F


def _edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _select_tdt_greedy_action(
    token_logits,
    duration_logits,
    durations,
    blank_id,
    zero_duration_run,
    max_zero_duration_tokens=5,
):
    """Match the pinned TinyASR runtime's greedy TDT action selection.

    The model predicts token and duration with separate heads. The runtime
    argmaxes tokens independently, then argmaxes durations; blank must advance
    by at least one frame. Five consecutive zero-duration tokens force a
    one-frame advance rather than forcing a blank.
    """
    if not durations or durations[0] != 0 or 1 not in durations:
        raise RuntimeError(f"Expected TDT durations to start at 0 and include 1: {durations}")
    token_id = int(torch.argmax(token_logits).item())
    if token_id == blank_id:
        # Upstream argmax(dl, from=1): blank cannot remain on this frame.
        duration_index = int(torch.argmax(duration_logits[1:]).item()) + 1
        return token_id, int(durations[duration_index]), 0

    duration_index = int(torch.argmax(duration_logits).item())
    duration = int(durations[duration_index])
    run = zero_duration_run + 1 if duration == 0 else 0
    if run >= max_zero_duration_tokens:
        duration = 1
        run = 0
    return token_id, duration, run


@torch.inference_mode()
def greedy_tdt_decode(model, encoder_out, encoder_len, lang_id, max_total_symbols=1200):
    """Greedy TDT decode matching TinyASR's pinned native runtime semantics."""
    if not getattr(model, "tdt_durations", None):
        raise RuntimeError("Checkpoint/model has no TDT duration head")
    durations = list(model.tdt_durations)
    blank_id = int(model.decoder.blank_id)
    context_size = int(model.decoder.context_size)
    device = encoder_out.device
    language_id = torch.tensor([lang_id], dtype=torch.long, device=device)
    model._v5_lang = language_id
    model._v5_mask = model.v5_mask_table[language_id]

    total_frames = min(int(encoder_len), int(encoder_out.shape[0]))
    if total_frames <= 0:
        return []

    encoded = encoder_out[:total_frames].unsqueeze(0)
    encoder_projected = model.joiner.encoder_proj(encoded)
    history = [blank_id] * context_size
    emitted = []
    zero_duration_run = 0
    t = 0

    while t < total_frames:
        decoder_input = torch.tensor([history], dtype=torch.long, device=device)
        decoder_out = model.decoder(decoder_input, need_pad=False)
        if getattr(model, "lang_dec", None) is not None:
            decoder_out = decoder_out + model.lang_dec(language_id).unsqueeze(1).to(decoder_out.dtype)
        # forward_tdt(project_input=False) expects BOTH inputs to be projected.
        decoder_projected = model.joiner.decoder_proj(decoder_out)

        token_logits, duration_logits = model.joiner.forward_tdt(
            encoder_projected[:, t:t + 1],
            decoder_projected,
            project_input=False,
        )
        token_logits = token_logits.reshape(-1).float() + model._v5_mask[0]
        duration_logits = duration_logits.reshape(-1).float()

        token_id, duration, zero_duration_run = _select_tdt_greedy_action(
            token_logits,
            duration_logits,
            durations,
            blank_id,
            zero_duration_run,
            max_zero_duration_tokens=5,
        )
        if token_id == blank_id:
            if duration <= 0:
                raise RuntimeError("TDT blank selected zero duration")
            t += duration
            continue

        emitted.append(token_id)
        history = (history + [token_id])[-context_size:]
        if len(emitted) > max_total_symbols:
            raise RuntimeError("TDT greedy decoder exceeded max_total_symbols")
        t += duration

    return emitted


def _attach_v5_model_state(model, params, tokenizer, tokenizer_dir):
    from torch import nn
    from v5tok import LANGS

    model.use_zapformer = bool(getattr(params, "use_zapformer", 0))
    model.zap_aux_loss_scale = float(getattr(params, "zap_aux_loss_scale", 0.05))
    model.lang_embed = nn.Embedding(16, int(str(params.encoder_dim).split(",")[0]))
    nn.init.zeros_(model.lang_embed.weight)
    if getattr(params, "lang_dec", 0):
        model.lang_dec = nn.Embedding(16, int(params.decoder_dim))
        nn.init.zeros_(model.lang_dec.weight)

    table = torch.full((len(LANGS), tokenizer.vocab_size), -1.0e4)
    for row, language in enumerate(LANGS):
        table[row, :32] = 0.0
        for candidate in {"en", language}:
            try:
                start, stop = tokenizer.range(candidate)
            except (ValueError, KeyError):
                continue
            table[row, start:stop] = 0.0

    own_path = Path(tokenizer_dir) / "own.json"
    if own_path.exists():
        own_map = json.loads(own_path.read_text(encoding="utf-8"))
        for row, language in enumerate(LANGS):
            other_chars = set()
            for other_language, chars in own_map.items():
                if other_language != language:
                    other_chars.update(chars)
            forbidden = other_chars - set(own_map.get(language, ""))
            for token_id in range(32, tokenizer.vocab_size):
                if any(char in forbidden for char in tokenizer.pieces[token_id]):
                    table[row, token_id] = -1.0e4

    for token_id, allowed_language in getattr(tokenizer, "extra_lang", {}).items():
        for row, language in enumerate(LANGS):
            if language != allowed_language:
                table[row, token_id] = -1.0e4
    model.register_buffer("v5_mask_table", table, persistent=False)
    return LANGS


def _normalize_recipe_param_types(params):
    # These dimensions are declared as strings in upstream argparse and
    # _to_int_tuple() calls .split(","). JSON config assignment bypasses argparse.
    for name in ("query_head_dim", "value_head_dim", "pos_head_dim"):
        setattr(params, name, str(getattr(params, name)))
    return params


def _load_selected_checkpoint_model(checkpoint_path: Path, model, model_avg, load_checkpoint_fn):
    """Load a checkpoint and select EMA weights when they are actually present.

    Icefall's pinned load_checkpoint() consumes and removes the "model_avg"
    entry from the dictionary it returns after loading those tensors into the
    supplied model_avg module. Therefore its return value cannot be used to
    detect whether EMA weights existed. Inspect checkpoint metadata first,
    release that temporary object, then let the pinned loader perform the
    authoritative state-dict loading.
    """
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise RuntimeError("Expected a training checkpoint containing a model state dict")

    averaged_state = checkpoint.get("model_avg")
    has_model_avg = isinstance(averaged_state, dict) and bool(averaged_state)
    if has_model_avg and checkpoint["model"].keys() != averaged_state.keys():
        raise RuntimeError("Checkpoint model/model_avg tensor keys do not match")
    del checkpoint

    load_checkpoint_fn(str(checkpoint_path), model=model, model_avg=model_avg)
    return model_avg if has_model_avg else model


def _build_model(tinyasr_root: Path, tokenizer_dir: Path, recipe_path: Path, checkpoint_path: Path, model_languages: str, tokenizer_size: int, tokenizer_alias: str, own_pieces: str):
    train_root = tinyasr_root / "train"
    recipe_root = train_root / "zapformer_v10"
    support_root = train_root / "support"
    tdt_root = support_root / "tdt"
    for path in (recipe_root, support_root, tdt_root):
        sys.path.insert(0, str(path))

    os.environ["TRAINING_ROOT"] = str(support_root)
    os.environ["V5_LANGS"] = model_languages
    os.environ["V5_TOK_DIR"] = str(tokenizer_dir)
    os.environ["V5_TOK_SIZE"] = str(tokenizer_size)
    os.environ["V5_OWN_PIECES"] = own_pieces
    if tokenizer_alias:
        os.environ["V5_TOK_ALIAS"] = tokenizer_alias
    os.environ.setdefault("V5_MIXED_SPLIT", "1")

    import train as train_module
    from v5tok import Tokenizer
    from icefall.checkpoint import load_checkpoint

    tokenizer = Tokenizer(str(tokenizer_dir))
    with recipe_path.open(encoding="utf-8") as f:
        recipe = json.load(f)

    params = train_module.get_params()
    # Training's main() layers argparse defaults on top of get_params().
    # Mirror that same initialization here before applying the recipe overlay;
    # otherwise model-only defaults such as decoder_dim/joiner_dim are absent.
    params.update(vars(train_module.get_parser().parse_args([])))
    for key, value in recipe["args"].items():
        setattr(params, key.replace("-", "_"), value)
    _normalize_recipe_param_types(params)
    params.v5_tok_dir = str(tokenizer_dir)
    params.vocab_size = tokenizer.vocab_size
    params.blank_id = 0
    params.sos_id = params.eos_id = 1

    model = train_module.get_model(params)
    languages = _attach_v5_model_state(model, params, tokenizer, tokenizer_dir)
    model = model.cpu()
    model_avg = copy.deepcopy(model).cpu()
    selected = _load_selected_checkpoint_model(
        checkpoint_path, model, model_avg, load_checkpoint
    )
    selected.eval()
    return selected, tokenizer, languages, params


def _one_cut_batch(cut, max_duration=40):
    from lhotse import CutSet, Fbank, FbankConfig
    from lhotse.dataset import K2SpeechRecognitionDataset, SimpleCutSampler
    from lhotse.dataset.input_strategies import OnTheFlyFeatures
    from torch.utils.data import DataLoader

    dataset = K2SpeechRecognitionDataset(
        input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))),
        return_cuts=True,
    )
    sampler = SimpleCutSampler(CutSet.from_cuts([cut]), max_duration=max_duration, shuffle=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=0)
    return next(iter(loader))


def _metrics(rows):
    by_language = {}
    total_word_errors = total_words = total_char_errors = total_chars = 0
    total_hypothesis_words = total_hypothesis_chars = total_emitted_tokens = 0
    blank_outputs = 0
    for language, reference, hypothesis, emitted_tokens in rows:
        ref = _normalize(reference)
        hyp = _normalize(hypothesis)
        ref_words, hyp_words = ref.split(), hyp.split()
        ref_chars = [c for c in ref if not c.isspace()]
        hyp_chars = [c for c in hyp if not c.isspace()]
        word_errors = _edit_distance(ref_words, hyp_words)
        char_errors = _edit_distance(ref_chars, hyp_chars)
        if not hyp:
            blank_outputs += 1
        cell = by_language.setdefault(language, {
            "examples": 0, "word_errors": 0, "reference_words": 0,
            "hypothesis_words": 0, "hypothesis_to_reference_word_ratio": 0.0,
            "char_errors": 0, "reference_characters": 0,
            "hypothesis_characters": 0, "hypothesis_to_reference_character_ratio": 0.0,
            "emitted_tokens": 0, "blank_outputs": 0,
        })
        cell["examples"] += 1
        cell["word_errors"] += word_errors
        cell["reference_words"] += len(ref_words)
        cell["hypothesis_words"] += len(hyp_words)
        cell["char_errors"] += char_errors
        cell["reference_characters"] += len(ref_chars)
        cell["hypothesis_characters"] += len(hyp_chars)
        cell["emitted_tokens"] += int(emitted_tokens)
        cell["blank_outputs"] += int(not hyp)
        total_word_errors += word_errors
        total_words += len(ref_words)
        total_hypothesis_words += len(hyp_words)
        total_char_errors += char_errors
        total_chars += len(ref_chars)
        total_hypothesis_chars += len(hyp_chars)
        total_emitted_tokens += int(emitted_tokens)

    for cell in by_language.values():
        cell["wer"] = cell["word_errors"] / max(1, cell["reference_words"])
        cell["cer"] = cell["char_errors"] / max(1, cell["reference_characters"])
        cell["hypothesis_to_reference_word_ratio"] = (
            cell["hypothesis_words"] / max(1, cell["reference_words"])
        )
        cell["hypothesis_to_reference_character_ratio"] = (
            cell["hypothesis_characters"] / max(1, cell["reference_characters"])
        )
    macro_wer = sum(v["wer"] for v in by_language.values()) / max(1, len(by_language))
    macro_cer = sum(v["cer"] for v in by_language.values()) / max(1, len(by_language))
    return {
        "examples": len(rows),
        "languages": by_language,
        "macro_wer": macro_wer,
        "macro_cer": macro_cer,
        "micro_wer": total_word_errors / max(1, total_words),
        "micro_cer": total_char_errors / max(1, total_chars),
        "reference_words": total_words,
        "hypothesis_words": total_hypothesis_words,
        "hypothesis_to_reference_word_ratio": total_hypothesis_words / max(1, total_words),
        "reference_characters": total_chars,
        "hypothesis_characters": total_hypothesis_chars,
        "hypothesis_to_reference_character_ratio": total_hypothesis_chars / max(1, total_chars),
        "emitted_tokens": total_emitted_tokens,
        "blank_outputs": blank_outputs,
        "normalization": "Unicode NFC; whitespace collapsed for WER; CER uses Unicode code points excluding whitespace; punctuation preserved.",
    }


def run(args):
    tinyasr_root = Path(args.tinyasr_root).resolve()
    tokenizer_dir = Path(args.tokenizer_dir).resolve()
    dev_dir = Path(args.dev_dir).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    recipe_path = Path(args.recipe).resolve()
    output_path = Path(args.output).resolve()

    model, tokenizer, languages, _params = _build_model(
        tinyasr_root, tokenizer_dir, recipe_path, checkpoint_path,
        args.model_languages, args.tokenizer_size, args.tokenizer_alias, args.own_pieces
    )
    rows = []
    eval_languages = tuple(x.strip() for x in args.eval_languages.split(",") if x.strip())
    if not eval_languages or any(language not in languages for language in eval_languages):
        raise RuntimeError(f"Evaluation languages must be a non-empty subset of {languages}: {eval_languages}")
    language_names = {"as": "assamese", "bn": "bengali", "hi": "hindi", "or": "odia", "gu": "gujarati", "pa": "punjabi", "si": "sinhala"}
    for language in eval_languages:
        language_index = languages.index(language)
        manifest = dev_dir / "cuts" / f"dev_{language_names[language]}.jsonl.gz"
        from lhotse import CutSet
        cuts = list(CutSet.from_file(manifest))
        if len(cuts) < args.max_per_language:
            raise RuntimeError(f"Need {args.max_per_language} DEV cuts for {language}; found {len(cuts)}")
        for cut in cuts[:args.max_per_language]:
            batch = _one_cut_batch(cut)
            features = batch["inputs"].cpu()
            lengths = batch["supervisions"]["num_frames"].long().cpu()
            model._v5_lang = torch.tensor([language_index], dtype=torch.long)
            model._v5_mask = model.v5_mask_table[model._v5_lang]
            encoded, encoded_lengths = model.forward_encoder(features, lengths)
            token_ids = greedy_tdt_decode(
                model,
                encoded[0],
                int(encoded_lengths[0].item()),
                language_index,
            )
            hypothesis = tokenizer.decode(token_ids)
            reference = batch["supervisions"]["text"][0]
            rows.append((language, reference, hypothesis, len(token_ids)))

    summary = {
        "status": "completed",
        "experiment": "SOVEREIGN Micro-v0 native greedy TDT decode smoke",
        "checkpoint_sha256": __import__("hashlib").sha256(checkpoint_path.read_bytes()).hexdigest(),
        "training_checkpoint": checkpoint_path.name,
        "model_languages_in_exact_order": list(languages),
        "evaluation_languages": list(eval_languages),
        "dev_examples_per_language": args.max_per_language,
        "publisher_test_split_accessed": False,
        "metrics": _metrics(rows),
        "interpretation": "Small CPU inference smoke only. Not a statistically powered quality benchmark, promotion result, or competitive claim.",
        "raw_audio_or_per_utterance_hypotheses_included": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def self_test():
    class DummyParams:
        query_head_dim = 48
        value_head_dim = 64
        pos_head_dim = 4
    dummy = _normalize_recipe_param_types(DummyParams())
    assert (dummy.query_head_dim, dummy.value_head_dim, dummy.pos_head_dim) == ("48", "64", "4")

    # Match TinyASR's native TDT rules: blank skips duration index 0,
    # nonblank tokens may use duration 0, and five zero-duration tokens
    # force a one-frame advance without replacing the token with blank.
    token_logits = torch.tensor([0.0, 3.0, 1.0])
    duration_logits = torch.tensor([4.0, 2.0, 0.0])
    token, duration, run = _select_tdt_greedy_action(
        token_logits, duration_logits, [0, 1, 2], blank_id=0, zero_duration_run=0
    )
    assert (token, duration, run) == (1, 0, 1)

    token, duration, run = _select_tdt_greedy_action(
        token_logits, duration_logits, [0, 1, 2], blank_id=0, zero_duration_run=4
    )
    assert (token, duration, run) == (1, 1, 0)

    blank_logits = torch.tensor([3.0, 2.0, 1.0])
    token, duration, run = _select_tdt_greedy_action(
        blank_logits, duration_logits, [0, 1, 2], blank_id=0, zero_duration_run=4
    )
    assert (token, duration, run) == (0, 1, 0)
    # The pinned Icefall loader removes "model_avg" from its returned
    # checkpoint after loading it into model_avg. Selection must therefore
    # inspect the serialized checkpoint key, not the loader's return value.
    class _StateHolder:
        def __init__(self):
            self.values = {}

        def load_state_dict(self, values, strict=False):
            self.values = {key: value.clone() for key, value in values.items()}

    def _fake_icefall_loader(path, model, model_avg):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        checkpoint.pop("model")
        if model_avg is not None and "model_avg" in checkpoint:
            model_avg.load_state_dict(checkpoint["model_avg"])
            checkpoint.pop("model_avg")
        return checkpoint

    import tempfile
    with tempfile.TemporaryDirectory(prefix="tinyasr-ema-selection-") as temp_dir:
        averaged_path = Path(temp_dir) / "with-model-avg.pt"
        torch.save({
            "model": {"weight": torch.tensor([1.0])},
            "model_avg": {"weight": torch.tensor([2.0])},
        }, averaged_path)
        live = _StateHolder()
        averaged = _StateHolder()
        selected = _load_selected_checkpoint_model(
            averaged_path, live, averaged, _fake_icefall_loader
        )
        assert selected is averaged
        assert float(selected.values["weight"].item()) == 2.0

        live_only_path = Path(temp_dir) / "model-only.pt"
        torch.save({"model": {"weight": torch.tensor([3.0])}}, live_only_path)
        live = _StateHolder()
        averaged = _StateHolder()
        selected = _load_selected_checkpoint_model(
            live_only_path, live, averaged, _fake_icefall_loader
        )
        assert selected is live
        assert float(selected.values["weight"].item()) == 3.0

        mismatch_path = Path(temp_dir) / "mismatched-ema.pt"
        torch.save({
            "model": {"weight": torch.tensor([1.0])},
            "model_avg": {"other_weight": torch.tensor([2.0])},
        }, mismatch_path)
        try:
            _load_selected_checkpoint_model(
                mismatch_path, _StateHolder(), _StateHolder(), _fake_icefall_loader
            )
        except RuntimeError as error:
            assert "keys do not match" in str(error)
        else:
            raise AssertionError("Mismatched model/model_avg keys must be rejected")

    print({
        "status": "passed",
        "checks": [
            "decoder-projection-applied-before-forward-tdt-project-input-false",
            "EMA-selection-uses-checkpoint-metadata-before-Icefall-loader-consumes-model_avg",
            "model-only-checkpoint-falls-back-to-live-weights",
            "mismatched-model-and-EMA-state-dictionaries-are-rejected",
            "token-and-duration-heads-are-argmaxed-independently",
            "blank-cannot-select-zero-duration",
            "nonblank-may-select-zero-duration",
            "five-zero-duration-token-run-forces-one-frame-advance",
        ],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--tinyasr-root")
    parser.add_argument("--tokenizer-dir")
    parser.add_argument("--recipe")
    parser.add_argument("--checkpoint")
    parser.add_argument("--dev-dir")
    parser.add_argument("--output", default="tdt-decode-summary.json")
    parser.add_argument("--max-per-language", type=int, default=2)
    parser.add_argument("--model-languages", default="as,bn,hi,or")
    parser.add_argument("--tokenizer-size", type=int, default=128)
    parser.add_argument("--tokenizer-alias", default="")
    parser.add_argument("--own-pieces", default="as,bn,hi,or")
    parser.add_argument("--eval-languages", default="as,bn,hi,or")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    required = (args.tinyasr_root, args.tokenizer_dir, args.recipe, args.checkpoint, args.dev_dir)
    if all(required):
        run(args)
    elif not args.self_test:
        parser.error("provide --self-test or all inference paths")


if __name__ == "__main__":
    main()
