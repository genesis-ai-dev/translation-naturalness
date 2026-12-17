# `@frontierrnd/translation-naturalness`

Sub-millisecond, zero-pretraining, script-blind **monolingual naturalness scorer, C-score skelegram engine, trust-calibrated span localizer, and phonetic audio bridge** compiled to WebAssembly.

`@frontierrnd/translation-naturalness` is the target-language counterpart to [`@frontierrnd/translation-consistency`](https://www.npmjs.com/package/@frontierrnd/translation-consistency) (`FastIso`):
- **`FastIso`** measures *vertical consistency* (source + project expert standard → draft).
- **`FastNat`** measures *horizontal naturalness* (wild target-language monolingual text or phonetically transcribed audio → draft).

Works across all 7,000+ languages and scripts with zero pretrained neural weights, zero GPU, and zero runtime dependencies.

## Review word order with a monolingual corpus

This optional JavaScript profile needs no source, translation reference or
WASM. Use comparable, mostly clean lines with spaces between words.

```js
import { createOrderProfile } from "@frontierrnd/translation-naturalness";

const profile = createOrderProfile(corpus, { seed: 42 });
const result = profile.review(draft);
if (result.status === "review" && result.proposal) {
  const { start, end, replacement } = result.proposal;
  console.log(draft.slice(start, end), replacement, result.tailP);
}
```

Fit once and reuse. Keep evaluated lines out of the corpus. The profile
deduplicates normalized lines and reserves disjoint random subsets.
It uses up to 128 lines to tune whole-word, word/fragment and fragment
weights against synthetic swaps. Inspect `profile.calibration` or use
`weighting: "fixed"` for weights of 1, 2 and 1.

The score compares observed boundary counts with chance co-occurrence.
Fragments span one to three characters at word edges. The profile tries
adjacent swaps across whitespace only. It skips tokens containing digits.
Offsets use JavaScript UTF-16 indices with an exclusive end. A proposal
preserves the original spelling and intervening whitespace.

- `tailP` ranks the best gain against the largest gain per intact calibration
  line. The rank includes the query and counts ties conservatively.
  It describes this corpus and assumes comparable lengths and style.
- `review` requires a proposal with `tailP <= 0.01`. You need at least
  99 usable calibration lines to reach this cutoff. Aim for 1,000 distinct
  corpus lines. Inspect suggestions before you edit.
- `uncertain` includes weak proposals and cases with no improvement.
  `insufficient_data` returns null scores for fewer than 19 calibration lines,
  fewer than 12 tuning trials, no useful signal or no informative legal swap.
- Compare `orderScore` only across versions of the same text. This API
  leaves FastNat totals and serialized WASM models unchanged. It cannot
  assess order in text without word boundaries.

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

## Releasing

Pushes to `main` trigger [`.github/workflows/release.yml`](.github/workflows/release.yml), which only publishes and tags when the version in `package.json` is incremented past npm and has no premature git tag:

1. Bump the version in `package.json`, `package-lock.json`, and `Cargo.toml` (when Rust crates change), and add a `## [X.Y.Z]` section to `CHANGELOG.md`.
2. Push to `main`. GitHub Actions runs `scripts/release-check.mjs`, executes `npm test` and `npm pack --dry-run`, publishes to npm via OIDC Trusted Publishing (`--provenance --access public`), and **only after `npm publish` succeeds** creates/pushes tag `vX.Y.Z` and the GitHub Release.
3. One-time setup on npmjs.com (**Package Settings -> Trusted Publisher -> GitHub Actions**): Organization/Owner `genesis-ai-dev`, Repository `translation-naturalness`, Workflow filename `release.yml`.
4. Local 2FA fallback (same publish-before-tag guarantee): run `npm run release -- --dry-run` or `npm run release`.

## License

MIT
