// Run against the built offline page. Set PLAYWRIGHT_CORE and CHROMIUM_PATH
// when using an existing local browser/driver installation.
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

(async () => {
  const file = path.resolve(process.argv[2] || "Atlas/previews/ornis_atlas.html");
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
    const errors = [],
      network = [];
    page.on("pageerror", (err) => errors.push(err.message));
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) network.push(r.url());
    });
    await page.goto(pathToFileURL(file).href);
    await page.evaluate(() => BirdArt.ready);
    assert.equal(await page.locator("#factions button").count(), 4);
    assert.equal(await page.locator("#date").textContent(), "2026.12.09");
    const first = page.locator("[data-visit]").first();
    const initial = await page.locator("#factions button").first().innerText();
    await page.waitForFunction(() =>
      /가상 주민 [1-9]/.test(document.querySelector("#population").textContent),
    );
    assert.equal(await page.locator("#factions button").first().innerText(), initial);
    // Drawn pixels on the rim have no territory beneath them. Hit one in both orientations
    // at a fractional zoom, so this verifies the actor's own hit target and anchor.
    await page.evaluate(() => {
      const draw = BirdArt.draw;
      window.rimPoints = {};
      const raster = document.createElement("canvas");
      raster.width = BirdArt.image.naturalWidth;
      raster.height = BirdArt.image.naturalHeight;
      const rc = raster.getContext("2d");
      rc.drawImage(BirdArt.image, 0, 0);
      const pixels = rc.getImageData(0, 0, raster.width, raster.height);
      BirdArt.draw = function (context, key, action, frame, x, y, scale, flip) {
        draw(...arguments);
        if (context.canvas.id !== "map" || action !== "idle" || key !== "tree_sparrow") return;
        const canvas = context.canvas;
        const wx = (x - 500) / 1.25,
          wy = (y - 355) / 1.25;
        if (Math.abs(Math.hypot(wx / 123, (wy + 7) / 93) - 1) > 0.025) return;
        const b = ORNIS.manifest.species.find((row) => row.key === key);
        const [ox, oy, w, h] = b.frames[action][frame],
          [ax, ay] = ORNIS.manifest.animations[action].anchor;
        ctxPixel: for (let py = 0; py < h; py++)
          for (let px = 0; px < w; px++) {
            const solid = (u, v) =>
              u >= 0 &&
              v >= 0 &&
              u < w &&
              v < h &&
              pixels.data[4 * ((oy + v) * pixels.width + ox + u) + 3] > 0;
            if (
              ![
                [0, 0],
                [-2, 0],
                [2, 0],
                [0, -2],
                [0, 2],
              ].every(([dx, dy]) => solid(px + dx, py + dy))
            )
              continue;
            const sx =
              x + (flip ? -1 : 1) * (Math.round(-ax * scale) + ((px + 0.5) * Math.round(w * scale)) / w);
            const sy = y + Math.round(-ay * scale) + ((py + 0.5) * Math.round(h * scale)) / h;
            window.rimPoints[String(flip)] = { sx, sy };
            break ctxPixel;
          }
      };
    });
    await page.locator("#plus").click();
    await first.click();
    await first.click();
    await page.waitForFunction(() =>
      document.querySelector("#population").textContent.endsWith("모의 방문 2"),
    );
    await page.waitForFunction(() => Object.keys(window.rimPoints).length === 2);
    for (const flip of [false, true]) {
      await page.evaluate((flip) => {
        const { sx, sy } = window.rimPoints[String(flip)];
        const canvas = document.querySelector("#map"),
          box = canvas.getBoundingClientRect(),
          fit = Math.min(box.width / 1000, box.height / 720);
        const x = box.left + (box.width - 1000 * fit) / 2 + sx * fit,
          y = box.top + (box.height - 720 * fit) / 2 + sy * fit;
        canvas.dispatchEvent(new MouseEvent("click", { clientX: x, clientY: y, bubbles: true }));
      }, flip);
      assert.equal(await page.locator("#detailtitle").innerText(), "참새");
      await page.locator("#close").click();
    }
    await page.locator("#newbird").click();
    assert.equal(await page.locator("#factions button").count(), 5);
    await page.locator("#skip7").click();
    assert.equal(await page.locator("#date").textContent(), "2026.12.16");
    await page.locator("#play").click();
    assert.equal(await page.locator("#date").textContent(), "2026.11.12");
    await page.locator("#live").click();
    await page.locator("#reset").click();
    assert.equal(await page.locator("#factions button").first().innerText(), initial);
    await page.locator("#plus").click();
    await page.locator("#minus").click();
    const make = (id, key, start = "2026-12-08T23:59:58+09:00", end = "2026-12-09T00:00:02+09:00") => ({
      observation_id: id,
      predicted_species_id: "birdcam:" + key,
      started_at: start,
      ended_at: end,
    });
    const one = make("a", "tree_sparrow"),
      two = make("b", "varied_tit");
    const rows = [
      one,
      two,
      one,
      make("unknown", "not_in_model"),
      { ...two, observation_id: "no", review: { status: "non_bird" } },
    ];
    await page.locator("#import").setInputFiles({
      name: "observations.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({ items: rows })),
    });
    await page.waitForFunction(() => document.querySelector("#source").value === "observed");
    assert.equal(await page.locator("#date").textContent(), "2026.12.08");
    assert.match(
      await page.locator("#import-status").textContent(),
      /추가 2건 · 중복 1건 · 대상 외\/형식 오류 2건/,
    );
    assert.equal(await page.locator("#factions button").count(), 2);
    await page.locator("#replay").click();
    await page.waitForFunction(() =>
      document.querySelector("#population").textContent.endsWith("관측 방문 2"),
    );
    await page.locator("#factions button").first().click();
    assert.equal(await page.locator("#detail [data-watch]").count(), 1);
    assert.match(await page.locator("#detail").innerText(), /실제 관측/);
    await page.locator("#detail [data-watch]").click();
    const live = make("live", "oriental_magpie");
    assert.deepEqual(
      await page.evaluate(
        (v) => [
          ORNISAtlas.startVisit(v),
          ORNISAtlas.startVisit(v),
          ORNISAtlas.endVisit(v),
          ORNISAtlas.endVisit(v),
        ],
        live,
      ),
      [true, false, true, false],
    );
    assert.equal(await page.locator("#factions button").count(), 3);
    await page.locator("#source").selectOption("demo");
    assert.equal(await page.locator("#factions button").first().innerText(), initial);
    assert.equal(await page.locator("#factions button").count(), 4);
    const keys = await page.evaluate(() => ORNIS.manifest.species.map((s) => s.key));
    await page.locator("#import").setInputFiles({
      name: "all-mapped-species.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(keys.map((key) => make("test-" + key, key)))),
    });
    await page.waitForFunction(
      (n) => document.querySelectorAll("#factions button").length === n,
      keys.length,
    );
    await page.locator("#replay").click();
    const expectedVisible = Math.min(12, keys.length + 3);
    await page.waitForFunction(
      (n) => document.querySelector("#population").textContent.endsWith("관측 방문 " + n),
      expectedVisible,
    );
    const capCounts = (await page.locator("#population").innerText()).match(/\d+/g).map(Number);
    assert.ok(capCounts[0] + capCounts[1] <= 18);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.locator("#factions button").last().click();
    assert.equal(await page.locator("#detailtitle").isVisible(), true);
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log(
      "PASS: Seed world, ambient isolation, concurrent visits, discovery, decay, timeline, reset, zoom, observed import/dedupe/replay, species detail, live lifecycle, offline load.",
    );
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
