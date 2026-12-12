import { initWasm, type WasmInitInput } from "./wasm-loader.js";
import type { WasmFastNat } from "./wasm/fastnat_wasm.js";

export { initWasm, type WasmInitInput };
export {
  createOrderProfile,
  type OrderOptions,
  type OrderReview,
} from "./order.js";

/** Current default engine version resolved by `"latest"`. */
export const LATEST_VERSION = "1.0.0" as const;

/** All version selectors accepted by `createScorer` and `deserializeScorer`. */
export const SUPPORTED_VERSIONS = ["latest", "1.0", "1.0.0"] as const;

export type VersionSelector = (typeof SUPPORTED_VERSIONS)[number] | (string & {});

export type CorpusMode = "orthographic" | "phonetic_sca" | "phonetic_g2p";

export interface FitOptions {
  /** Engine version to use. Defaults to `"latest"` (`"1.0.0"`). */
  version?: VersionSelector;
  /** Corpus representation mode. Default: `"orthographic"`. */
  mode?: CorpusMode;
  /** Max evenly stratified lines used for fitting. Default: `4000`. Set `null` to disable cap. */
  indexCap?: number | null;
  /** Max held-out lines used for internal conformal calibration. Default: `200`. */
  maxCal?: number;
  /** Calibrated grapheme-to-IPA map (used when `mode === "phonetic_g2p"`). */
  g2pMap?: Record<string, string>;
  /** Deterministic RNG seed for internal calibration split. Default: `42`. */
  seed?: number;
}

export interface DeserializeOptions {
  /** Expected engine version. Defaults to `"latest"`. */
  version?: VersionSelector;
  /** If `false` (default), returns `null` on version mismatch so callers can rebuild cleanly. */
  strict?: boolean;
}

export interface NaturalnessBreakdown {
  engineVersion: string;
  mode: CorpusMode;
  /** Composite length-shrunk z-score naturalness (higher = more natural). */
  total: number;
  /** Conformal p-value in `(0, 1]` against held-out natural corpus lines. Lower = more anomalous. */
  conformalP: number;
  charWbLl: number;
  charSlor: number;
  charTypicality: number;
  skelegramSpmi: number;
  skelegramTailSpmi: number;
  skelegramDispSpmi: number;
  skelegramDelex: number;
  skelegramCharSkip: number;
  loopPenalty: number;
  /** Per-lens z-scores `[wb, slor, tailSpmi, delex, typ, spmi, charSkip]`. */
  lensZ: number[];
  diagnostics: string[];
}

export type PickBestMode = "mbr_gated" | "mbr_blend" | "naturalness_only";

export interface PickBestOptions {
  /** Reranking mode. Default: `"mbr_gated"`. */
  mode?: PickBestMode;
  /** Weight on FastNat z-score in `"mbr_blend"` mode (0..1). Default: `0.30`. */
  natWeight?: number;
  /** chrF++ margin below top MBR consensus for `"mbr_gated"` tie-breaking. Default: `2.0`. */
  mbrMargin?: number;
}

export interface CandidateNaturalnessRank {
  index: number;
  text: string;
  combinedScore: number;
  mbrScore: number;
  breakdown: NaturalnessBreakdown;
}

export interface PickBestResult {
  engineVersion: string;
  bestText: string;
  bestIndex: number;
  finalBreakdown: NaturalnessBreakdown;
  ranked: CandidateNaturalnessRank[];
}

export type NatSpanKind =
  | "script_alien"
  | "repeat_loop"
  | "typo_repair"
  | "swap_calque"
  | "char_spike";

export interface NatSpanFlag {
  kind: NatSpanKind;
  token: string;
  tokenIndex: number;
  byteStart: number;
  byteEnd: number;
  score: number;
  reason: string;
  suggestedFix?: string | null;
}

export interface NatSpanReport {
  engineVersion: string;
  baseScore: number;
  conformalP: number;
  flags: NatSpanFlag[];
}

export interface PassageNaturalnessReport {
  engineVersion: string;
  lineCount: number;
  meanTotal: number;
  medianTotal: number;
  p10Total: number;
  meanConformalP: number;
  flaggedIndices: number[];
  lineScores: number[];
}

export class FastNatScorer {
  private inner: WasmFastNat | null;

  /** @internal */
  constructor(inner: WasmFastNat) {
    this.inner = inner;
  }

  private get handle(): WasmFastNat {
    if (!this.inner) {
      throw new Error("FastNatScorer has been disposed.");
    }
    return this.inner;
  }

  get engineVersion(): string {
    return this.handle.engineVersion;
  }

  get corpusSize(): number {
    return this.handle.corpusSize;
  }

  /** Score a single hypothesis string against the fitted monolingual corpus. */
  score(text: string): NaturalnessBreakdown {
    return this.handle.score(text) as NaturalnessBreakdown;
  }

  /** Score multiple hypothesis strings in one WASM call. */
  scoreBatch(candidates: readonly string[]): NaturalnessBreakdown[] {
    return this.handle.scoreBatch(candidates) as NaturalnessBreakdown[];
  }

  /** Localize high-precision, zero-cascade naturalness defects (foreign script, repeat loops, interior typos with fixes, word-order calques, extreme char spikes). */
  localizeSpans(text: string): NatSpanReport {
    return this.handle.localizeSpans(text) as NatSpanReport;
  }

  /** Rerank candidate translations using MBR-gated FastNat, MBR blend, or pure FastNat. */
  pickBest(candidates: readonly string[], options?: PickBestOptions): PickBestResult {
    return this.handle.pickBest(candidates, options ?? {}) as PickBestResult;
  }

  /** Profile naturalness across a chapter or passage (recommended for cross-document register auditing). */
  scorePassage(lines: readonly string[]): PassageNaturalnessReport {
    return this.handle.scorePassage(lines) as PassageNaturalnessReport;
  }

  /** Serialize the fitted scorer to a version-stamped compact binary blob. */
  serialize(): Uint8Array {
    return this.handle.serialize();
  }

  /** Explicitly free underlying WebAssembly memory. */
  dispose(): void {
    if (this.inner) {
      this.inner.free();
      this.inner = null;
    }
  }
}

/** Fit a new FastNat monolingual naturalness scorer on target-language text or phonetic IPA lines. */
export async function createScorer(
  texts: readonly string[],
  options?: FitOptions,
): Promise<FastNatScorer> {
  const mod = await initWasm();
  const wasmOpts: Record<string, unknown> = {
    version: options?.version ?? "latest",
    mode: options?.mode ?? "orthographic",
    maxCal: options?.maxCal,
    g2pMap: options?.g2pMap,
    seed: options?.seed,
  };
  if (options?.indexCap === null) {
    wasmOpts.disableIndexCap = true;
  } else if (options?.indexCap !== undefined) {
    wasmOpts.indexCap = options.indexCap;
  }
  const inner = new mod.WasmFastNat(texts, wasmOpts);
  return new FastNatScorer(inner);
}

/** Restore a FastNat scorer from a serialized binary blob. Returns `null` on version mismatch unless `strict: true`. */
export async function deserializeScorer(
  bytes: Uint8Array,
  options?: DeserializeOptions,
): Promise<FastNatScorer | null> {
  const mod = await initWasm();
  const version = options?.version ?? "latest";
  try {
    const inner = mod.WasmFastNat.deserialize(bytes, version);
    return new FastNatScorer(inner);
  } catch (err) {
    if (options?.strict) throw err;
    const msg = String(err);
    if (msg.includes("mismatch") || msg.includes("Unsupported") || msg.includes("Invalid FastNat")) {
      return null;
    }
    throw err;
  }
}

/** Peek the engine version embedded in a serialized FastNat binary blob. */
export async function peekSerializedVersion(bytes: Uint8Array): Promise<string> {
  const mod = await initWasm();
  return mod.peekSerializedVersion(bytes);
}

/** Convert text in Latin, Cyrillic, Arabic, Syriac, Devanagari, Gujarati, Limbu, or IPA to coarse articulatory Sound Classes. */
export async function toScaStream(text: string, keepSpaces = false): Promise<string> {
  const mod = await initWasm();
  return mod.toScaStream(text, keepSpaces);
}

/** Learn a fast monotonic grapheme-to-IPA map from ~20-50 read-aloud lines aligned with phone-ASR IPA output. */
export async function learnCalibratedG2P(
  writtenLines: readonly string[],
  asrIpaLines: readonly string[],
): Promise<Record<string, string>> {
  const mod = await initWasm();
  const raw = mod.learnCalibratedG2P(writtenLines, asrIpaLines);
  if (raw instanceof Map) {
    return Object.fromEntries(raw.entries()) as Record<string, string>;
  }
  return raw as Record<string, string>;
}

/** Project written text into a phone recognizer's IPA dialect using a calibrated G2P map. */
export async function applyG2P(
  text: string,
  g2pMap: Record<string, string>,
): Promise<string> {
  const mod = await initWasm();
  return mod.applyG2P(text, g2pMap);
}

/** Compute sentence-level chrF++ (0..100). */
export async function chrfPP(hypothesis: string, reference: string): Promise<number> {
  const mod = await initWasm();
  return mod.chrfPP(hypothesis, reference);
}
