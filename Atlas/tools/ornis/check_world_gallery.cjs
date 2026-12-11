// Run against the standalone HTML, with the same environment as check_atlas.cjs.
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

(async () => {
  const file = path.resolve(process.argv[2] || "Atlas/previews/ornis-world-assets.html");
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: "reduce" });
    const problems = [];
    page.on("pageerror", (error) => problems.push(error.message));
    page.on("request", (req) => {
      if (/^https?:/.test(req.url())) problems.push(req.url());
    });
    await page.goto(pathToFileURL(file).href);
    await page.locator('[data-key="cherry_tree"]').waitFor();
    assert.equal(await page.locator(".card").count(), 52);
    assert.equal(await page.locator("#count").textContent(), "월드 49 · 편집 도구 3");
    const data = await page.evaluate(() => JSON.parse(document.getElementById("world-data").textContent));
    const item = data.entries.find((row) => row.key === "cherry_tree");
    assert.equal(data.entries.filter((row) => row.frames).length, 49);
    const selector = '[data-key="cherry_tree"]';
    const initialScene = await page.locator("#main-scene").evaluate((c) => c.toDataURL());
    const hashes = new Set([initialScene]);
    for (const season of ["summer", "autumn", "winter"]) {
      await page.locator('[data-season="' + season + '"]').click();
      assert.equal(await page.locator('[data-season="' + season + '"]').getAttribute("aria-pressed"), "true");
      hashes.add(await page.locator("#main-scene").evaluate((c) => c.toDataURL()));
    }
    assert.equal(hashes.size, 4, "all four riverbank compositions should differ");
    assert.equal(await page.locator('[data-key="floating_petals"] .absent').isVisible(), true);
    await page.locator('[data-season="spring"]').click();
    assert.equal(
      await page.locator(selector + " .sample canvas").evaluate((c) => c.offsetWidth),
      item.frames.spring[2],
    );
    await page.locator('[data-zoom="4"]').click();
    assert.equal(
      await page.locator(selector + " .sample canvas").evaluate((c) => c.offsetWidth),
      item.frames.spring[2] * 4,
    );
    await page.locator("#filter").fill("cherry_tree");
    assert.equal(await page.locator(".card").count(), 1);
    await page.locator(selector).click();
    assert.equal(await page.locator("#detail").isVisible(), true);
    assert.equal(await page.locator("#details figure").count(), 4);
    assert.equal(await page.locator("#detail-title").textContent(), item.label);
    assert.deepEqual(await page.locator("#bloom-frames figcaption").allTextContents(), [
      "꽃눈",
      "피기 시작",
      "만개",
      "낙화",
    ]);
    const stages = await page
      .locator("#bloom-frames canvas")
      .evaluateAll((nodes) => nodes.map((c) => c.toDataURL()));
    assert.equal(new Set(stages).size, 4);
    assert.equal(
      stages[2],
      await page
        .locator("#details figure")
        .first()
        .locator("canvas")
        .evaluate((c) => c.toDataURL()),
    );
    await page.keyboard.press("Escape");
    await page.locator("#filter").fill("");
    await page.locator("#category").selectOption("편집 도구");
    assert.equal(await page.locator(".card").count(), 3);
    await page.locator(".card").first().click();
    assert.equal(await page.locator("#bloom-section").isVisible(), false);
    await page.locator("#close").click();
    await page.locator("#filter").fill("no-such-asset");
    assert.equal(await page.locator("#empty").isVisible(), true);
    await page.locator("#filter").fill("");
    await page.locator("#category").selectOption("");
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.locator(selector).click();
    assert.equal(await page.locator("#detail").evaluate((d) => d.scrollWidth <= d.clientWidth + 1), true);
    await page.locator("#close").click();
    assert.deepEqual(problems, []);
    console.log(
      "World gallery passed · 49 assets, 3 editor indicators, four riverbanks, native/4×, filters, mobile, offline",
    );
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
