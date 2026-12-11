// Open an offline release and exercise dated visits, territory history and portable snapshots.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

async function verifyHistory(page) {
  const fixture = [
    ["late", "tree_sparrow", "2024-02-29", "18:00"],
    ["first", "tree_sparrow", "2024-02-29", "07:00"],
    ...Array.from({ length: 4 }, (_, i) => ["tit-" + i, "japanese_tit", "2024-03-01", "09:0" + i]),
    ["back", "tree_sparrow", "2024-03-10", "12:00"],
  ].map(([id, key, date, time]) => ({
    observation_id: id,
    species_id: "birdcam:" + key,
    started_at: date + "T" + time + ":00+09:00",
    ended_at: date + "T" + time + ":12+09:00",
  }));
  await page
    .locator("#import")
    .setInputFiles({
      name: "qa.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({ items: fixture })),
    });
  await page.waitForFunction(() => window.ORNISAtlas?.history.current().source === "observed");
  const state = () => page.evaluate(() => ORNISAtlas.history.current());
  const seek = async (offset) =>
    page.locator("#slider").evaluate((el, v) => {
      el.value = String(v);
      el.dispatchEvent(new Event("input"));
    }, offset);
  const current = await state();
  assert.equal(current.day, "2024-03-10");
  assert.ok(current.events.some((e) => e.type === "return" && e.key === "tree_sparrow"));
  assert.ok(current.milestones.some((e) => e.type === "leadership" && e.key === "japanese_tit"));
  assert.deepEqual(await page.evaluate(() => ORNISAtlas.dailySnapshot().visits.map((v) => v.id)), [
    "back",
  ]);
  await seek(0);
  assert.deepEqual(await page.evaluate(() => ORNISAtlas.dailySnapshot().visits.map((v) => v.id)), [
    "first",
    "late",
  ]);
  assert.deepEqual(
    (await state()).events.map((e) => e.type),
    ["discovery"],
  );
  await seek(1);
  const dayTwo = await state();
  await seek(8);
  const dayNine = await state();
  assert.equal(dayNine.visitCount, 0);
  assert.ok(
    Math.abs(
      dayNine.shares.japanese_tit / dayNine.neutralShare -
        (0.5 * dayTwo.shares.japanese_tit) / dayTwo.neutralShare,
    ) < 1e-12,
  );
  await page.locator("#factions button").first().click();
  assert.equal(await page.locator("#detail [data-watch]").count(), 4);
  await page.locator("#close").click();
  await seek(1);
  await page.locator("#world-history summary").click();
  await page.evaluate(() =>
    ORNISWorldEditor.restore({
      seed: 1901,
      overrides: { tree_sparrow: Object.keys(ORNIS.habitats.types)[0] },
    }),
  );
  await page.locator("#archive-save").click();
  assert.equal(await page.locator("#archive-list option").count(), 1);
  const waiting = page.waitForEvent("download");
  await page.locator("#archive-export").click();
  const download = await waiting;
  const json = JSON.parse(await fs.readFile(await download.path(), "utf8"));
  assert.equal(json.day, "2024-03-01");
  assert.equal(json.visits.length, 6);
  assert.equal(json.editor.seed, 1901);
  assert.ok(!json.visits.some((v) => v.observation_id === "back"));
  await page.evaluate(() => ORNISWorldEditor.restore({ seed: 8192, overrides: {} }));
  await page.locator("#archive-open").click();
  assert.equal((await state()).archived, true);
  assert.deepEqual((await state()).shares, dayTwo.shares);
  assert.deepEqual(await page.evaluate(() => ORNISAtlas.history.snapshot()), json);
  await page
    .locator("#archive-import")
    .setInputFiles({
      name: "bad.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({ ...json, visits: [...json.visits, json.visits[0]] })),
    });
  await page.waitForFunction(() =>
    document.querySelector("#archive-status").textContent.includes("실패"),
  );
  assert.deepEqual(await page.evaluate(() => ORNISAtlas.history.snapshot()), json);
  const sample = {
    observation_id: "during-archive",
    species_id: "birdcam:oriental_magpie",
    started_at: "2024-03-11T07:00:00+09:00",
    ended_at: "2024-03-11T07:01:00+09:00",
  };
  assert.deepEqual(
    await page.evaluate((v) => [ORNISAtlas.startVisit(v), ORNISAtlas.endVisit(v)], sample),
    [true, true],
  );
  assert.deepEqual(await page.evaluate(() => ORNISAtlas.history.snapshot()), json);
  await page.locator("#live").click();
  assert.equal((await state()).day, "2024-03-11");
  assert.equal((await state()).archived, false);
  assert.equal(await page.evaluate(() => ORNISWorldEditor.snapshot().seed), 8192);
  await page
    .locator("#archive-import")
    .setInputFiles({
      name: "world.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(json)),
    });
  await page.waitForFunction(() => ORNISAtlas.history.current().archived);
  const sequences = [];
  const frameHashes = [];
  for (let i = 0; i < 2; i++) {
    await page.evaluate(() => {
      window.historyDays = [];
      window.recordDate = (e) => window.historyDays.push([e.detail.day, e.detail.shares]);
      window.addEventListener("ornis:history", window.recordDate);
    });
    await page.locator("#play").click();
    const firstFrame = await page.evaluate(async () => {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const c = document.querySelector("#map"),
        pixels = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      const isoDate=ORNISAtlas.history.current().day;
      const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",pixels));
      return [isoDate,Array.from(hash, byte=>byte.toString(16).padStart(2,"0")).join("")];
    });
    frameHashes.push(firstFrame);
    await page.waitForFunction(() => document.querySelector("#play").textContent === "날짜별 재생");
    sequences.push(
      await page.evaluate(() => {
        window.removeEventListener("ornis:history", window.recordDate);
        return window.historyDays;
      }),
    );
  }
  assert.deepEqual(sequences[0], sequences[1]);
  assert.equal(frameHashes[0][0], "2024-02-29");
  assert.deepEqual(frameHashes[0], frameHashes[1]);
  assert.ok(sequences[0].some(([d]) => d === "2024-02-29"));
  // Snapshot survives reloading the local standalone page; the observed input was session-only.
  await page.reload();
  await page.locator("#world-history").evaluate((e) => {
    e.open = true;
  });
  await page.locator("#archive-open").click();
  assert.equal((await state()).day, json.day);
  assert.deepEqual(await page.evaluate(() => ORNISAtlas.history.snapshot()), json);
}

module.exports = verifyHistory;
if (require.main === module)
  (async () => {
    // Use one rasterizer for the exact frame hash. GPU canvas readbacks may round
    // antialiased edge colors differently after switching between GPU and CPU surfaces.
    const browser = await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH,
      args:["--disable-accelerated-2d-canvas"]});
    try {
      const page = await browser.newPage({ acceptDownloads: true });
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      await page.goto(pathToFileURL(path.resolve(process.argv[2] || "Atlas/previews/ornis_atlas.html")).href);
      await verifyHistory(page);
      assert.deepEqual(errors, []);
      console.log(
        "PASS: dated records, seven-day decay, discoveries/return/lead changes, portable checkpoints, local persistence, live isolation, identical time-lapse.",
      );
    } finally {
      await browser.close();
    }
  })().catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
