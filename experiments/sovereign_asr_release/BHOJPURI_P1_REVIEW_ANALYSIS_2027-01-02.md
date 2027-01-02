# P1 Bhojpuri bracketed-term review analysis

**Date:** 2 January 2027  
**Source:** `review_queue_prioritized.csv` from the completed refined transcript-QA workflow (run 53298030485).  
**Scope:** P1 train/dev rows only; the test partition is excluded.

## P1 population

| Measure | Result |
|---|---:|
| P1 rows | 1,025 |
| Train rows | 943 |
| Dev rows | 82 |
| Unique speakers | 263 |
| Audio duration | 2.92 hours |
| Extempore rows | 612 |
| Read rows | 413 |
| Rows with multiple bracketed terms | 619 |
| Distinct bracketed term strings | 540 |

District distribution:

| District | P1 rows |
|---|---:|
| Bhojpur | 281 |
| Buxar | 225 |
| Jaunpur | 215 |
| Bhadohi | 160 |
| Mirzapur | 144 |

## Frequent bracketed forms

The following counts are **term occurrences**, not distinct clips; repeated appearances within one utterance count more than once.

| Bracketed term | Occurrences |
|---|---:|
| Zero | 462 |
| I | 163 |
| C | 101 |
| Bank | 90 |
| D | 73 |
| P | 55 |
| S | 55 |
| V | 55 |
| Number | 51 |
| M | 48 |
| H | 41 |
| Doctor | 40 |
| F | 39 |
| School | 39 |
| Card | 38 |
| Mobile | 37 |
| T | 37 |
| R | 37 |
| A | 33 |
| Time | 33 |
| N | 28 |
| B | 25 |
| Hospital | 25 |
| U | 24 |
| L | 19 |

## Exploratory review buckets

A simple deterministic term-list heuristic assigns each P1 row to one primary bucket. This is for sample selection only; the category is **not** a linguistic adjudication and does not tell us whether an English form was spoken.

| Bucket | Rows |
|---|---:|
| General loanword/gloss | 498 |
| Letter or acronym spelling | 213 |
| Finance/digital service | 121 |
| Number gloss | 97 |
| Domain vocabulary | 96 |

Examples in the queue include Devanagari lexical text followed by bracketed English forms (for example, bank/card, doctor, school, Zero, and isolated letters). This pattern is consistent with an orthographic gloss or spelling aid, but audio must confirm whether and how each term was spoken.

## First audio-review batch

The workflow now builds a 30-clip P1 audio batch with:
- six examples per district where available;
- one clip per speaker;
- a target balance of four extempore and two read clips per district;
- greedy coverage of distinct bracketed terms and the five exploratory buckets;
- only exact-P1 rows, where the only flag is `bracketed_latin_gloss`.

The batch includes the corresponding WAVs, a review CSV, and a blank decisions template. It does not include the rest of the corpus and does not open or package any test audio.

## Decision rule

Use the 30 recordings to decide a written-output policy, then apply it only where the reviewer confirms the same convention. Do not turn a general policy guess into automatic approvals for all 1,025 rows. Where the bracketed term is a spoken English word, acronym or named entity that the project's transcription style requires, preserve it in the approved target in the chosen canonical form. Where it is solely a redundant editorial gloss, remove the gloss but preserve the audible lexical target in the agreed script. Record the approved transcript explicitly in the decision CSV.

Dataset: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2  
License: CC-BY-4.0; retain attribution and the dataset paper citation.
