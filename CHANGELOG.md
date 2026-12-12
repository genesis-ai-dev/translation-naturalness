# Changelog

All notable changes to `@frontierrnd/translation-naturalness` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-11

### Added

- `createOrderProfile` — Review adjacent swaps with corpus-specific boundary weights, held-out ranks and exact replacement spans. The WASM engine stays at 1.0.0.

## [1.0.1] - 2026-12-05

### Changed
- Updated `repository` and `homepage` metadata to `https://github.com/frontierrnd/translation-naturalness` and committed the `@frontierrnd/fastnat` → `@frontierrnd/translation-naturalness` package rename.

## [1.0.0] - 2026-12-03

### Added
- **Initial Rust + WebAssembly release of `@frontierrnd/translation-naturalness` (`FastNat v1.0`)** — zero-pretraining, script-blind, sub-millisecond monolingual naturalness scorer designed to pair with `@frontierrnd/translation-consistency` (`FastIso`):
  - **Multi-Lens Naturalness Scoring (`score`, `scoreBatch`)**:
    - Interpolated Witten-Bell character 5-gram LM (`charWbLl`) + unigram-cancelled **SLOR** (`charSlor`) + two-sided **Typical-Set & UID** surprisal-contour scoring (`charTypicality`).
    - **Bayesian-shrunk C-score (`sPMI`) Skelegrams** over ordered word skip-grams (`d = 1..3`), including dispersion-weighted `sPMI` and **tail-risk `sPMI`** (prevents localized syntax/calque craters from being averaged away).
    - **Unsupervised Delexicalized Skeleton (`skelegramDelex`)**: discovers high-dispersion function words and high-continuation-count productive prefixes/suffixes directly from raw monolingual text for topic-invariant syntactic scoring.
    - **Space-Optional Gapped Character Skip-Grams (`skelegramCharSkip`)**: captures non-concatenative roots, vowel harmony, and continuous phonetic streams.
    - **Length-Confidence Shrinkage** ($\sqrt{L/(L+3)}$) + **Contiguous-Only Loop Guard** (eliminates false positives on short utterances like `"Amen."` and biblical parallelism while rejecting degenerate repeat loops).
    - **Internal Held-Out Conformal Calibration** emitting `conformalP` in `(0, 1]`.
  - **Trust-Calibrated, Zero-Cascade Sub-Span Localizer (`localizeSpans`)**:
    - Flags deterministic `script_alien` leaks and `repeat_loop` stutters, counterfactual prefix/suffix-safe interior `typo_repair` (with `suggestedFix`), counterfactual adjacent-swap `swap_calque` (with `suggestedFix`), and conformal `char_spike`.
  - **Best-of-N Reranking (`pickBest`)**: supports `"mbr_gated"` (default), `"mbr_blend"`, and `"naturalness_only"` modes.
  - **Chapter / Passage Naturalness Profiling (`scorePassage`)** for register & translationese auditing.
  - **Phonetic / Audio Corpus Bridge (`toScaStream`, `learnCalibratedG2P`, `applyG2P`, `mode: "phonetic_sca" | "phonetic_g2p"`)**: bridges written translation hypotheses against noisy universal phone-ASR audio corpora (e.g., POWSM / Allosaurus).
  - **Version-Stamped Binary Serialization (`serialize`, `deserializeScorer`, `peekSerializedVersion`)** via `postcard`.
