# `@frontierrnd/translation-naturalness`

Sub-millisecond, zero-pretraining, script-blind **monolingual naturalness scorer, C-score skelegram engine, trust-calibrated span localizer, and phonetic audio bridge** compiled to WebAssembly.

`@frontierrnd/translation-naturalness` is the target-language counterpart to [`@frontierrnd/translation-consistency`](https://www.npmjs.com/package/@frontierrnd/translation-consistency) (`FastIso`):
- **`FastIso`** measures *vertical consistency* (source + project expert standard → draft).
- **`FastNat`** measures *horizontal naturalness* (wild target-language monolingual text or phonetically transcribed audio → draft).

Works across all 7,000+ languages and scripts with zero pretrained neural weights, zero GPU, and zero runtime dependencies.

## Install

```bash
npm install @frontierrnd/translation-naturalness
```

## Quick Start

```ts
import { createScorer, deserializeScorer } from "@frontierrnd/translation-naturalness";

// Fit on any target-language monolingual corpus (no source text needed)
const scorer = await createScorer(monolingualLines);

// 1. Score a candidate translation
const bd = scorer.score("And Jesus said to his disciples, Do not be afraid.");
console.log(bd.total, bd.conformalP, bd.skelegramTailSpmi, bd.diagnostics);

// 2. Localize zero-cascade naturalness defects (with suggested fixes!)
const report = scorer.localizeSpans("And Jesus said to his disicples, Do not be afraid.");
// -> [{ kind: "typo_repair", token: "disicples", suggestedFix: "disciples", ... }]

// 3. Rerank Best-of-N candidates (MBR-gated FastNat by default)
const best = scorer.pickBest(drafts, { mode: "mbr_gated", mbrMargin: 2.0 });

// 4. Profile an entire chapter / passage for register & translationese drift
const passage = scorer.scorePassage(chapterLines);

// 5. Cache fitted scorer as a compact binary blob
const bytes = scorer.serialize();
const restored = await deserializeScorer(bytes);
```

## Scoring Against Raw Audio Corpora (Phonetic Bridge)

If your target-language monolingual corpus is raw audio transcribed with a universal phone recognizer (e.g., POWSM or Allosaurus):

```ts
import { createScorer, learnCalibratedG2P } from "@frontierrnd/translation-naturalness";

// Option A: Zero-audio-alignment Articulatory Sound Classes (SCA)
const scaScorer = await createScorer(audioIpaLines, { mode: "phonetic_sca" });

// Option B: 2-Minute Self-Calibrating G2P (~20-50 read-aloud lines aligned to recognizer IPA)
const g2pMap = await learnCalibratedG2P(readAloudWrittenLines, readAloudAsrIpaLines);
const audioScorer = await createScorer(rawAudioIpaLines, {
  mode: "phonetic_g2p",
  g2pMap,
});
const score = audioScorer.score(writtenDraft);
```

## Cloudflare Workers / Custom Runtimes

```ts
import wasm from "@frontierrnd/translation-naturalness/wasm";
import { initWasm, createScorer } from "@frontierrnd/translation-naturalness";

await initWasm(wasm);
const scorer = await createScorer(monolingualLines);
```

## Architecture & Verified Benchmarks

- **Interpolated Witten-Bell char 5-gram + SLOR + Typical-Set/UID:** catches orthography/phonotactics, typos, and clichés (`0.990` cliché-loop AUC vs `0.096` for raw char perplexity across 37 languages).
- **Bayesian-Shrunk C-score (`sPMI`) Skelegrams (`d = 1..3`) + Tail-Risk `sPMI` + Delexicalized Function/Affix Skeletons:** catches word-order calques (`0.714` Swap AUC across 37 languages; `0.680` cross-genre Gospels+Acts → Epistles+Rev) without penalizing rare proper nouns.
- **Real LLM Best-of-N Reranking (`ebible-benchmark-factory`):**
  - 8-language `oracle-best-of-n` (`usa, gaq, wbi, kgk, mpj, tzo, lif, aii`): standalone `FastNat` **`+2.29 chrF++`** (vs. `MBR +1.21`, `84.7%` Gold > LLM accuracy).
  - `all-34-trios` (`usa, gaq`): `MBR-gated FastNat` **`+1.60 chrF++`** (vs. `MBR +1.23`).
  - `low-resource-traces-v1` (`aii, gun, sus`, 120×4): `MBR-gated FastNat` **`+2.77 chrF++`**, `ΔTER -0.56` (vs. `MBR +2.65`, `ΔTER +0.62`).
- **Compiled WASM Span-Trust Verification (`0.20–0.36 ms/cand`, `~200 ms` fit on 2,000 lines):**
  - `Sermon (grc→en, N=66)`: **`0.0%` Clean FPR**, **`0.0%` Deletion Cascade**, **`100.0%` Span Precision**, `75.0%` Exact Hit, `90.0%` PairDrop.
  - `Anglish (grc→ang, N=64)`: **`0.0%` Clean FPR**, **`0.0%` Deletion Cascade**, **`98.2%` Span Precision**, `76.1%` Exact Hit, `90.1%` PairDrop.
  - 8-Typology Macro Avg (`ukr, hin, ckb, aii, qve, esk, tgl, vid` at `N=2000`): **`0.6%` Clean FPR** (7/8 languages at `0.0%`), **`0.0%` Deletion Cascade** across all 8 languages, **`96.7%` Span Precision**, **`64.3%` Exact Hit**, **`94.9%` PairDrop**.

## License

MIT
