#!/usr/bin/env python3
"""Sensitivity analysis for square-bracketed Latin glosses in Bhojpuri ASR references.

The strict score follows the project normalizer. The bracket-gloss-free score is
diagnostic only: public documentation does not define the bracket convention,
so it must not replace the primary score without a reviewed annotation policy.
"""
from __future__ import annotations
import argparse, csv, json, re, statistics, unicodedata
from pathlib import Path
from typing import Any
import regex

TAG_RE=re.compile(r"<[^<>]{1,80}>")
BRACKET_RE=re.compile(r"\[[^\]]*\]")
PUNCTUATION_CATEGORY="P"

def normalize(text:str, remove_bracketed_latin:bool=False)->str:
    value=unicodedata.normalize("NFC",str(text)).casefold()
    value=TAG_RE.sub(" ",value)
    if remove_bracketed_latin:
        value=BRACKET_RE.sub(" ",value)
    value="".join(" " if unicodedata.category(ch).startswith(PUNCTUATION_CATEGORY) else ch for ch in value)
    return re.sub(r"\s+"," ",value).strip()

def edit_distance(a:list[str],b:list[str])->int:
    if len(a)<len(b): a,b=b,a
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]

def score(rows:list[dict[str,str]], remove_bracketed_latin:bool=False)->dict[str,Any]:
    selected=[r for r in rows if str(r.get("reference_scorable","")).lower()=="true"]
    word_edits=reference_words=char_edits=reference_graphemes=0
    for row in selected:
        reference=normalize(row.get("reference_raw",""),remove_bracketed_latin).split()
        hypothesis=normalize(row.get("hypothesis",""),remove_bracketed_latin).split()
        ref_chars=regex.findall(r"\X",normalize(row.get("reference_raw",""),remove_bracketed_latin))
        hyp_chars=regex.findall(r"\X",normalize(row.get("hypothesis",""),remove_bracketed_latin))
        if not reference or not ref_chars:
            continue
        word_edits+=edit_distance(reference,hypothesis)
        reference_words+=len(reference)
        char_edits+=edit_distance(ref_chars,hyp_chars)
        reference_graphemes+=len(ref_chars)
    return {
        "utterances":len(selected),
        "word_edits":word_edits,
        "reference_words":reference_words,
        "micro_wer":word_edits/reference_words if reference_words else None,
        "char_edits":char_edits,
        "reference_graphemes":reference_graphemes,
        "micro_cer":char_edits/reference_graphemes if reference_graphemes else None,
    }

def has_bracketed_latin(text:str)->bool:
    without_tags=TAG_RE.sub(" ",str(text))
    return any(re.search(r"[A-Za-z]",term) for term in re.findall(r"\[([^\]]*)\]",without_tags))

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    with args.predictions.open("r",encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    if not rows: raise SystemExit("prediction CSV is empty")
    if not {"reference_raw","hypothesis","reference_scorable"}.issubset(rows[0]):
        raise SystemExit("predictions CSV lacks required columns")
    scorable=[r for r in rows if str(r.get("reference_scorable","")).lower()=="true"]
    with_gloss=[r for r in scorable if has_bracketed_latin(r["reference_raw"])]
    without_gloss=[r for r in scorable if not has_bracketed_latin(r["reference_raw"])]
    strict=score(rows,False)
    gloss_free=score(rows,True)
    result={
        "status":"COMPLETED_BRACKET_GLOSS_SCORING_SENSITIVITY",
        "primary_score_policy":"strict corpus normalizer; bracketed terms retained",
        "diagnostic_policy":"remove all square-bracketed spans from both reference and hypothesis; diagnostic only",
        "scorable_utterances":len(scorable),
        "utterances_with_bracketed_latin_reference":len(with_gloss),
        "utterances_without_bracketed_latin_reference":len(without_gloss),
        "strict_all":strict,
        "bracket_gloss_free_all":gloss_free,
        "strict_bracketed_subset":score(with_gloss,False),
        "strict_non_bracketed_subset":score(without_gloss,False),
        "diagnostic_delta_gloss_free_minus_strict":{
            "micro_wer":gloss_free["micro_wer"]-strict["micro_wer"],
            "micro_cer":gloss_free["micro_cer"]-strict["micro_cer"],
        },
        "limitations":[
            "Square-bracket annotation semantics are not defined in the public dataset card or paper.",
            "The diagnostic is not a replacement for the published/primary strict score.",
            "No automatic transcript correction or data approval is performed.",
        ],
    }
    output=args.output_dir.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    (output/"bracket_gloss_sensitivity.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
    )
    lines=[
        "# Bhojpuri bracket-gloss scoring sensitivity",
        "",
        "The strict score remains primary. The bracket-gloss-free score is diagnostic only.",
        "",
        f"- Scorable utterances: {len(scorable)}",
        f"- References with bracketed Latin: {len(with_gloss)}",
        f"- References without bracketed Latin: {len(without_gloss)}",
        "",
        "| Subset / policy | Utterances | Micro WER | Micro CER |",
        "|---|---:|---:|---:|",
        f"| All, strict | {strict['utterances']} | {strict['micro_wer']:.4%} | {strict['micro_cer']:.4%} |",
        f"| All, bracket-gloss-free diagnostic | {gloss_free['utterances']} | {gloss_free['micro_wer']:.4%} | {gloss_free['micro_cer']:.4%} |",
        f"| Bracketed-reference subset, strict | {result['strict_bracketed_subset']['utterances']} | {result['strict_bracketed_subset']['micro_wer']:.4%} | {result['strict_bracketed_subset']['micro_cer']:.4%} |",
        f"| No bracketed-reference subset, strict | {result['strict_non_bracketed_subset']['utterances']} | {result['strict_non_bracketed_subset']['micro_wer']:.4%} | {result['strict_non_bracketed_subset']['micro_cer']:.4%} |",
        "",
        "Do not use this diagnostic as the official score unless a reviewer-approved annotation policy establishes that square-bracketed spans should be excluded.",
    ]
    (output/"bracket_gloss_sensitivity.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
