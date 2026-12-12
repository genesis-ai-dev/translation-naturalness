import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import test from "node:test";
import {
  LATEST_VERSION,
  createOrderProfile,
  applyG2P,
  chrfPP,
  createScorer,
  deserializeScorer,
  learnCalibratedG2P,
  peekSerializedVersion,
  toScaStream,
} from "../../dist/index.js";

const CORPUS = [
  "In the beginning God created the heavens and the earth.",
  "The earth was without form and empty, and darkness was over the surface of the deep.",
  "And God said, Let there be light, and there was light.",
  "God saw that the light was good, and he separated the light from the darkness.",
  "And Jesus said to his disciples, Do not be afraid, for I am with you always.",
  "When Jesus saw the crowds, he went up on the mountain and sat down.",
  "His disciples came to him, and he began to teach them saying:",
  "Blessed are the poor in spirit, for theirs is the kingdom of heaven.",
  "Blessed are those who mourn, for they will be comforted.",
  "Blessed are the meek, for they will inherit the earth.",
  "Blessed are those who hunger and thirst for righteousness, for they will be filled.",
  "Blessed are the merciful, for they will be shown mercy.",
  "Blessed are the pure in heart, for they will see God.",
  "Blessed are the peacemakers, for they will be called children of God.",
  "You are the salt of the earth, and you are the light of the world.",
  "Let your light shine before others, that they may see your good deeds.",
  "And Jesus went into the house and sat at the table with his disciples.",
  "Then Peter answered him and said, Lord, to whom shall we go?",
  "You have the words of eternal life, and we have come to believe and know.",
  "Jesus said to them, I am the bread of life; whoever comes to me will not hunger.",
  "Whoever believes in me will never thirst, for I have come down from heaven.",
  "Not to do my own will, but the will of him who sent me.",
  "For God so loved the world that he gave his one and only Son.",
  "Whoever believes in him shall not perish but have eternal life.",
  "Then Jesus spoke to them again, saying, I am the light of the world.",
  "Whoever follows me will never walk in darkness, but will have the light of life.",
  "And the disciples listened to his words and followed him into the village.",
  "When evening came, the disciples went down to the sea and got into a boat.",
  "They started across the sea toward Capernaum, and it was already dark.",
  "Jesus had not yet come to them, and the sea became rough because a strong wind was blowing.",
  "They saw Jesus walking on the sea and coming near the boat, and they were frightened.",
  "But he said to them, It is I; do not be afraid.",
  "Then they were glad to take him into the boat, and immediately the boat reached the land.",
  "The next day the crowd that had stayed on the other side of the sea saw him.",
  "They asked him, Rabbi, when did you get here?",
  "Jesus answered them, Truly, truly, I say to you, you are seeking me.",
  "Do not work for the food that perishes, but for the food that endures to eternal life.",
  "Then they said to him, What must we do to be doing the works of God?",
  "Jesus answered them, This is the work of God, that you believe in him whom he has sent.",
  "And he taught them many things in parables as they sat beside the sea.",
];

test("FastNat WASM scoring, span localization, serialization, and latency", async () => {
  const t0 = performance.now();
  const scorer = await createScorer(CORPUS);
  const fitMs = performance.now() - t0;

  assert.equal(scorer.engineVersion, LATEST_VERSION);
  assert.equal(scorer.corpusSize, CORPUS.length);

  const candidates = [
    "And Jesus said to his disciples, Do not be afraid, for I am with you.",
    "And he said to them, and he said to them, and he said to them, and he said to them.",
    "the of and to in that he it for with is on as be at by",
    "And Jesus xqzptk to his disciples, Do not be flrghm.",
    "Jesus synergized the quarterly KPIs and deployed the microservice.",
  ];

  const t1 = performance.now();
  const scores = scorer.scoreBatch(candidates);
  const scoreMs = performance.now() - t1;
  console.log(
    `[FastNat WASM bench] fit(${CORPUS.length} lines)=${fitMs.toFixed(1)} ms, scoreBatch(${candidates.length})=${scoreMs.toFixed(2)} ms (${(scoreMs / candidates.length).toFixed(2)} ms/cand)`,
  );

  assert.ok(scores[0].total > scores[1].total, "natural must beat 4x loop");
  assert.ok(scores[0].total > scores[2].total, "natural must beat function-word salad");
  assert.ok(scores[0].total > scores[3].total, "natural must beat keyboard mash");
  assert.ok(scores[0].total > scores[4].total, "natural must beat corporate jargon");
  assert.ok(scores[0].conformalP > 0 && scores[0].conformalP <= 1);

  // Span localization: zero false flags on clean text, exact hits on typo/bleed/loop
  const cleanRep = scorer.localizeSpans("And Jesus said to his disciples, Do not be afraid.");
  assert.equal(cleanRep.flags.length, 0);

  const typoRep = scorer.localizeSpans("And Jesus said to his disicples, Do not be afraid.");
  assert.ok(
    typoRep.flags.some((f) => f.kind === "typo_repair" && f.suggestedFix === "disciples"),
    `expected typo_repair -> disciples, got ${JSON.stringify(typoRep.flags)}`,
  );

  const bleedRep = scorer.localizeSpans("And Jesus said to his μαθηταί, Do not be afraid.");
  assert.ok(bleedRep.flags.some((f) => f.kind === "script_alien"));

  const loopRep = scorer.localizeSpans("And he said to them, he said to them, he said to them.");
  assert.ok(loopRep.flags.some((f) => f.kind === "repeat_loop"));

  // Serialization round-trip
  const blob = scorer.serialize();
  assert.equal(await peekSerializedVersion(blob), LATEST_VERSION);
  const restored = await deserializeScorer(blob);
  assert.ok(restored);
  assert.ok(Math.abs(restored.score(candidates[0]).total - scores[0].total) < 1e-12);
  assert.equal(await deserializeScorer(new Uint8Array([1, 2, 3, 4])), null);

  // Best-of-N reranking
  const best = restored.pickBest([
    candidates[2],
    candidates[0],
    candidates[1],
  ]);
  assert.equal(best.bestIndex, 1);

  // Passage profile
  const passage = restored.scorePassage([candidates[0], candidates[1]]);
  assert.equal(passage.lineCount, 2);
  assert.ok(passage.flaggedIndices.includes(1));

  scorer.dispose();
  restored.dispose();
});

test("Phonetic SCA, 30-line calibrated G2P bridge, and chrF++", async () => {
  const sca = await toScaStream("Shalom / السلام / Πέτρος / Peter");
  assert.ok(sca.length > 5);

  const ipaCorpus = await Promise.all(CORPUS.map(async (s) => (await toScaStream(s, false)).toLowerCase()));
  const g2p = await learnCalibratedG2P(CORPUS.slice(0, 20), ipaCorpus.slice(0, 20));
  assert.ok(Object.keys(g2p).length >= 10);

  const projected = await applyG2P("Blessed are the meek.", g2p);
  assert.ok(projected.length >= 4);

  const g2pScorer = await createScorer(ipaCorpus, { mode: "phonetic_g2p", g2pMap: g2p });
  const good = g2pScorer.score("Blessed are the merciful, for they will see God.");
  const bad = g2pScorer.score("xqzp kvtg zzz qqq");
  assert.ok(good.total > bad.total);
  g2pScorer.dispose();

  const sim = await chrfPP("Jesus said to his disciples", "Jesus said to his disciples");
  assert.ok(sim > 99.9);
});

test("Rejects invalid version or too-small corpus cleanly", async () => {
  await assert.rejects(() => createScorer(CORPUS, { version: "9.9.9" }));
  await assert.rejects(() => createScorer(["only one line"]));
});

test("createOrderProfile returns insufficient_data for tiny samples", () => {
  const profile = createOrderProfile([
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs.",
    "How vexingly quick daft zebras jump!",
  ]);
  const review = profile.review(
    "The quick brown fox jumps over the lazy dog.",
  );
  assert.equal(review.status, "insufficient_data");
  assert.equal(review.proposal, null);
  assert.equal(review.tailP, null);
  assert.equal(review.orderScore, null);
});

test("order review uses held-out maxima and preserves Unicode offsets and gaps", () => {
  const corpus = Array.from(
    { length: 1000 },
    (_, i) => "ma ze do tu ra " + i,
  );
  const profile = createOrderProfile([...corpus, ...corpus]);
  const text = "🌧 ma ze tu  do ra";
  const review = profile.review(text);
  assert.equal(profile.calibration.fitLines, 673);
  assert.equal(profile.calibration.calibrationLines, 199);
  assert.equal(review.status, "review");
  assert.equal(review.tailP, 1 / 200);
  const { start, end, replacement } = review.proposal;
  assert.equal(
    text.slice(0, start) + replacement + text.slice(end),
    "🌧 ma ze do  tu ra",
  );
  assert.deepEqual(createOrderProfile(corpus).review(text), review);
  assert.equal(profile.review("ma ze do tu ra").proposal, null);
  for (const row of ["do, tu", "tu 3 do", "😀", "do do", "火水木"]) {
    assert.equal(profile.review(row).status, "insufficient_data");
  }
});
