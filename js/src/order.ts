// Orthographic, target-only. All offsets below are JavaScript string offsets.
export interface OrderOptions {
  /** Deterministic split of distinct lines into fit, tuning and calibration. */
  seed?: number;
  /** Use fixed 1:2:1 weights instead of learning their relative utility. */
  weighting?: "adaptive" | "fixed";
}

export interface OrderReview {
  status: "insufficient_data" | "uncertain" | "review";
  /** Best adjacent swap under the model. Never an automatic edit. */
  proposal: {
    start: number;
    end: number;
    replacement: string;
    gain: number;
  } | null;
  /** Upper-tail rank of the maximum gain against intact lines. */
  tailP: number | null;
  opportunities: number;
  /** Mean boundary support for comparing variants of the same line. */
  orderScore: number | null;
}

interface Part {
  word: string;
  start: number;
  end: number;
  left: string[];
  right: string[];
}

function parts(text: string): Part[] {
  const seq: Part[] = [];
  for (const m of text.matchAll(/[\p{L}\p{M}\p{N}]+/gu)) {
    const word = m[0].normalize("NFC").toLowerCase();
    const chars = Array.from(word);
    const left = [":" + word],
      right = [":" + word];
    for (let i = 1; i <= Math.min(3, chars.length); i++) {
      left.push(chars.slice(-i).join(""));
      right.push(chars.slice(0, i).join(""));
    }
    seq.push({
      word,
      start: m.index!,
      end: m.index! + m[0].length,
      left,
      right,
    });
  }
  return seq;
}

const begin: Part = { word: "", start: 0, end: 0, left: ["^"], right: [] };
const end: Part = { word: "", start: 0, end: 0, left: [], right: ["$"] };
type Counts = Map<string, number>;
type Signals = [number, number, number];
function add(map: Counts, key: string) {
  map.set(key, (map.get(key) ?? 0) + 1);
}

function fit(lines: string[]) {
  const left: Counts = new Map(),
    right: Counts = new Map();
  const joint = new Map<string, Counts>();
  let n = 0;
  for (const text of lines) {
    let a = begin;
    for (const b of [...parts(text), end]) {
      n++;
      for (const y of b.right) add(right, y);
      for (const x of a.left) {
        add(left, x);
        let row = joint.get(x);
        if (!row) joint.set(x, (row = new Map()));
        for (const y of b.right) add(row, y);
      }
      a = b;
    }
  }

  // Separate whole-word, word/fragment and fragment/fragment evidence.
  // Unseen margins imply zero support, so novel words can still use endings.
  return (a: Part, b: Part): Signals => {
    const totals: Signals = [0, 0, 0],
      weights: Signals = [0, 0, 0];
    for (const [i, x] of a.left.entries()) {
      const c = joint.get(x),
        l = left.get(x) ?? 0;
      for (const [j, y] of b.right.entries()) {
        const expected = (l * (right.get(y) ?? 0)) / Math.max(n, 1);
        const k = Number(i > 0) + Number(j > 0);
        totals[k] += Math.log(((c?.get(y) ?? 0) + 0.25) / (expected + 0.25));
        weights[k]++;
      }
    }
    return totals.map((t, k) => t / Math.max(weights[k], 1)) as Signals;
  };
}

function dot(x: Signals, w: Signals) {
  return x[0] * w[0] + x[1] * w[1] + x[2] * w[2];
}

export function createOrderProfile(
  lines: readonly string[],
  options: OrderOptions = {},
) {
  let state = (options.seed ?? 42) >>> 0;
  const random = () =>
    (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296;
  const data = [
    ...new Set(
      lines
        .map((t) =>
          t.trim().normalize("NFC").toLowerCase().replace(/\s+/gu, " "),
        )
        .filter((t) => /\p{L}/u.test(t)),
    ),
  ];
  for (let i = data.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [data[i], data[j]] = [data[j], data[i]];
  }
  const hold = Math.min(199, Math.floor(data.length / 5));
  const tune = Math.min(128, Math.floor(data.length / 6));
  const boundary = fit(data.slice(hold + tune));
  function analyse(text: string) {
    const seq = [begin, ...parts(text), end];
    const scores = seq.slice(1).map((b, i) => boundary(seq[i], b));
    const edits: { a: Part; b: Part; gap: string; delta: Signals }[] = [];
    for (let i = 1; i + 2 < seq.length; i++) {
      const a = seq[i],
        b = seq[i + 1];
      const gap = text.slice(a.end, b.start);
      if (
        a.word === b.word ||
        /\p{N}/u.test(a.word + b.word) ||
        !/^\s+$/u.test(gap)
      )
        continue;
      const p = boundary(seq[i - 1], b),
        q = boundary(b, a),
        r = boundary(a, seq[i + 2]);
      const delta = p.map(
        (v, k) =>
          v +
          q[k] +
          r[k] -
          scores[i - 1][k] -
          scores[i][k] -
          scores[i + 1][k],
      ) as Signals;
      edits.push({ a, b, gap, delta });
    }
    return { scores, edits };
  }

  // Random intact examples vs one swap each. Shrink noisy rates toward 1/2.
  const wins: Signals = [0, 0, 0];
  let trials = 0;
  for (const text of data.slice(hold, hold + tune)) {
    const { edits } = analyse(text);
    if (!edits.length) continue;
    const { delta } = edits[Math.floor(random() * edits.length)];
    for (let k = 0; k < 3; k++)
      wins[k] += Math.abs(delta[k]) < 1e-10 ? 0.5 : Number(delta[k] < 0);
    trials++;
  }
  const skill = wins.map((v) =>
    Math.max(0, (2 * v - trials) / (trials + 16)),
  );
  const raw = skill.map(
    (v, k) =>
      (k === 1 ? 2 : 1) * (options.weighting === "fixed" ? 1 : v * v + 0.01),
  );
  const total = raw.reduce((a, b) => a + b, 0);
  const w = raw.map((x) => x / (total || 1)) as Signals;
  function best(text: string) {
    const { scores, edits } = analyse(text);
    let gain = 0,
      proposal: OrderReview["proposal"] = null;
    for (const { a, b, gap, delta } of edits) {
      const g = dot(delta, w);
      if (g <= gain + 1e-10) continue;
      gain = g;
      proposal = {
        start: a.start,
        end: b.end,
        gain,
        replacement:
          text.slice(b.start, b.end) + gap + text.slice(a.start, a.end),
      };
    }
    const evidence = edits.some((e) =>
      e.delta.some((x) => Math.abs(x) > 1e-10),
    );
    return {
      proposal,
      gain,
      evidence,
      opportunities: edits.length,
      orderScore: scores.reduce((s, x) => s + dot(x, w), 0) / scores.length,
    };
  }
  const maxima = data
    .slice(0, hold)
    .map(best)
    .filter((x) => x.opportunities > 0)
    .map((x) => x.gain);
  const supported =
    maxima.length >= 19 && trials >= 12 && skill.some((x) => x > 0);
  const calibration = {
    fitLines: data.length - hold - tune,
    tuningTrials: trials,
    calibrationLines: maxima.length,
    weights: { word: w[0], mixed: w[1], fragment: w[2] },
  };
  function review(text: string): OrderReview {
    const { proposal, gain, evidence, opportunities, orderScore } =
      best(text);
    if (!supported || !evidence)
      return {
        status: "insufficient_data",
        tailP: null,
        proposal: null,
        opportunities,
        orderScore: null,
      };
    const tailP =
      (1 + maxima.filter((x) => x >= gain - 1e-10).length) /
      (maxima.length + 1);
    return {
      status: proposal && tailP <= 0.01 ? "review" : "uncertain",
      proposal,
      tailP,
      opportunities,
      orderScore,
    };
  }
  return { review, calibration };
}
