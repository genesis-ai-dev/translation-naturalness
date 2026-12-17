import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  compareSemver,
  evaluateReleaseState,
  extractChangelogSection,
  parseSemver,
} from "../../scripts/release-check.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

test("parseSemver and compareSemver handle standard and prerelease versions", () => {
  assert.deepEqual(parseSemver("1.1.0"), { major: 1, minor: 1, patch: 0, pre: null });
  assert.deepEqual(parseSemver("1.2.0-rc.1"), {
    major: 1,
    minor: 2,
    patch: 0,
    pre: ["rc", "1"],
  });
  assert.equal(parseSemver("v1.1.0"), null);
  assert.equal(parseSemver("01.1.0"), null);
  assert.equal(parseSemver("bad"), null);

  assert.equal(compareSemver("1.2.0", "1.1.0"), 1);
  assert.equal(compareSemver("1.1.0", "1.2.0"), -1);
  assert.equal(compareSemver("1.1.0", "1.1.0"), 0);
  assert.equal(compareSemver("1.2.0", "1.2.0-rc.1"), 1);
  assert.equal(compareSemver("1.2.0-rc.2", "1.2.0-rc.10"), -1);
  assert.equal(compareSemver("1.10.0", "1.2.0"), 1);
});

test("extractChangelogSection extracts dated headings and real CHANGELOG 1.1.0 notes", () => {
  const sample = [
    "# Changelog",
    "",
    "## [1.2.0] - 2026-12-20",
    "",
    "### Added",
    "- New check",
    "",
    "## [1.1.0] - 2026-12-11",
    "",
    "- Prior release",
    "",
    "## [1.0.1]",
    "",
  ].join("\n");

  assert.equal(extractChangelogSection(sample, "1.2.0"), "### Added\n- New check");
  assert.equal(extractChangelogSection(sample, "1.1.0"), "- Prior release");
  assert.equal(extractChangelogSection(sample, "1.0.1"), null);
  assert.equal(extractChangelogSection(sample, "9.9.9"), null);

  const realChangelog = fs.readFileSync(path.join(REPO_ROOT, "CHANGELOG.md"), "utf8");
  const real110 = extractChangelogSection(realChangelog, "1.1.0");
  assert.ok(real110 && real110.includes("createOrderProfile"));
});

test("evaluateReleaseState enforces publish-then-tag guard rules", () => {
  assert.equal(
    evaluateReleaseState({
      version: "1.2.0",
      lockVersion: "1.2.0",
      latestPublished: "1.1.0",
      isPublished: false,
      tagExists: false,
      hasChangelog: true,
    }).action,
    "publish",
  );

  assert.equal(
    evaluateReleaseState({
      version: "1.1.0",
      lockVersion: "1.1.0",
      latestPublished: "1.1.0",
      isPublished: true,
      tagExists: true,
      hasChangelog: true,
    }).action,
    "skip",
  );

  assert.equal(
    evaluateReleaseState({
      version: "1.1.0",
      lockVersion: "1.1.0",
      latestPublished: "1.1.0",
      isPublished: true,
      tagExists: false,
      hasChangelog: true,
    }).action,
    "skip",
  );

  const premTag = evaluateReleaseState({
    version: "1.2.0",
    lockVersion: "1.2.0",
    latestPublished: "1.1.0",
    isPublished: false,
    tagExists: true,
    hasChangelog: true,
  });
  assert.equal(premTag.action, "error");
  assert.match(premTag.reason, /already exists on remote, but 1\.2\.0 is not published/);

  const downgrade = evaluateReleaseState({
    version: "1.0.1",
    lockVersion: "1.0.1",
    latestPublished: "1.1.0",
    isPublished: false,
    tagExists: false,
    hasChangelog: true,
  });
  assert.equal(downgrade.action, "error");
  assert.match(downgrade.reason, /must be incremented past latest published/);

  const lockMismatch = evaluateReleaseState({
    version: "1.2.0",
    lockVersion: "1.1.0",
    latestPublished: "1.1.0",
    isPublished: false,
    tagExists: false,
    hasChangelog: true,
  });
  assert.equal(lockMismatch.action, "error");
  assert.match(lockMismatch.reason, /package-lock\.json version/);

  const missingChangelog = evaluateReleaseState({
    version: "1.2.0",
    lockVersion: "1.2.0",
    latestPublished: "1.1.0",
    isPublished: false,
    tagExists: false,
    hasChangelog: false,
  });
  assert.equal(missingChangelog.action, "error");
  assert.match(missingChangelog.reason, /CHANGELOG\.md is missing/);

  const badVer = evaluateReleaseState({
    version: "v1.2.0",
    lockVersion: "v1.2.0",
    latestPublished: "1.1.0",
    isPublished: false,
    tagExists: false,
    hasChangelog: true,
  });
  assert.equal(badVer.action, "error");
});
