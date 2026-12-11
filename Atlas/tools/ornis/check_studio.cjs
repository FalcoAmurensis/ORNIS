// Run against the packed standalone Atlas. See check_atlas.cjs for browser configuration.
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
      externalRequests = [];
    page.on("pageerror", (err) => errors.push(err.message));
    page.on("request", (req) => {
      if (/^https?:/.test(req.url())) externalRequests.push(req.url());
    });
    await page.goto(pathToFileURL(file).href);
    await page.evaluate(() => BirdArt.ready);
    const open = async (name) => {
      await page.locator("#studio-tools").click();
      await page.locator("#studio-" + name).click();
    };
    const click = (id) => page.locator("#studio-" + id).click();
    const current = () => page.evaluate(() => ORNISWorldEditor.snapshot());
    assert.deepEqual(await current(), { seed: 802, overrides: {} });
    const initialDay = await page.evaluate(() => ORNISAtlas.dailySnapshot());
    await open("edit");
    for (const bloomStage of ["buds", "early", "full", "falling"]) {
      await page.locator("#studio-bloom").selectOption(bloomStage);
      assert.equal(await page.locator("#studio-season").inputValue(), "spring");
      assert.equal(await page.evaluate(() => AtlasStudio.environmentPreview().bloomStage), bloomStage);
    }
    await page.locator("#studio-snow").selectOption("off");
    assert.deepEqual(await page.evaluate(() => AtlasStudio.environmentPreview()), {
      season: "spring",
      snow: false,
      bloomStage: "falling",
      snowStage: "none",
    });
    assert.deepEqual(await current(), { seed: 802, overrides: {} });
    assert.deepEqual(await page.evaluate(() => ORNISAtlas.dailySnapshot()), initialDay);
    await page.waitForFunction(() => document.getElementById("environment-label").textContent.includes("봄"));
    await page.locator("#studio-season").selectOption("winter");
    assert.equal(await page.locator("#studio-bloom").isVisible(), false);
    for (const snowStage of ["thin", "deep", "thaw"]) {
      await page.locator("#studio-snow").selectOption(snowStage);
      assert.deepEqual(await page.evaluate(() => AtlasStudio.environmentPreview()), {
        season: "winter",
        snow: true,
        snowStage,
        bloomStage: null,
      });
    }
    await page.locator("#studio-snow").selectOption("on");
    assert.deepEqual(await page.evaluate(() => AtlasStudio.environmentPreview()), {
      season: "winter",
      snow: true,
      bloomStage: null,
      snowStage: "deep",
    });
    await page.waitForFunction(() =>
      document.getElementById("environment-label").textContent.includes("겨울"),
    );
    assert.equal(await page.locator("#studio-species option").count(), 50);
    assert.equal(
      await page.locator("#studio-habitat option").count(),
      await page.evaluate(() => Object.keys(ORNIS.habitats.types).length + 1),
    );
    await page.locator("#studio-species").selectOption({ index: 49 });

    // Find a currently occupied territory through actual canvas click handling.
    // Fractional positions account for the normal map's object-fit and viewport.
    const hit = await page.evaluate(() => {
      const map = document.getElementById("map"),
        bird = document.getElementById("studio-species");
      const initial = bird.value,
        bounds = map.getBoundingClientRect();
      for (let y = 0.1; y < 0.9; y += 0.07) {
        for (let x = 0.08; x < 0.93; x += 0.07) {
          const clientX = bounds.x + x * bounds.width,
            clientY = bounds.y + y * bounds.height;
          map.dispatchEvent(new MouseEvent("click", { bubbles: true, clientX, clientY }));
          if (bird.value !== initial) return { key: bird.value, x, y };
        }
      }
      return null;
    });
    assert.ok(hit, "map editor should pick an occupied territory");
    assert.equal(await page.locator("#overlay").isVisible(), false);
    await page.evaluate(() => {
      window.worldChanges = 0;
      window.addEventListener("ornis:world-change", () => window.worldChanges++);
    });
    await page.locator("#studio-seed").fill("4294967295");
    await page.locator("#studio-habitat").selectOption("pond");
    await click("apply");
    assert.deepEqual(await page.evaluate(() => AtlasStudio.environmentPreview()), {
      season: null,
      snow: null,
      bloomStage: null,
      snowStage: null,
    });
    const savedWorld = { seed: 4294967295, overrides: { [hit.key]: "pond" } };
    assert.deepEqual(await current(), savedWorld);
    assert.equal(await page.evaluate(() => window.worldChanges), 1);
    assert.deepEqual(await page.evaluate(() => ORNISAtlas.dailySnapshot()), initialDay);
    await open("edit");
    await click("default");
    await click("cancel");
    assert.deepEqual(await current(), savedWorld);
    await page.reload();
    await page.evaluate(() => BirdArt.ready);
    assert.deepEqual(await current(), savedWorld);
    await page.evaluate((key) => {
      const bad = [
        null,
        { seed: -1, overrides: {} },
        { seed: 1, overrides: { bogus: "pond" } },
        { seed: 2, overrides: { [key]: "missing" } },
      ];
      for (const state of bad) {
        try {
          ORNISWorldEditor.restore(state);
        } catch {
          continue;
        }
        throw Error("invalid editor state should fail");
      }
      const copy = ORNISWorldEditor.snapshot();
      copy.seed = 2;
      copy.overrides[key] = "meadow";
    }, hit.key);
    assert.deepEqual(await current(), savedWorld);
    const archivedWorld = { seed: 77, overrides: { [hit.key]: "grove" } };
    await page.evaluate((state) => {
      const record = ORNISAtlas.history.snapshot();
      record.editor = state;
      ORNISAtlas.history.restore(record);
    }, archivedWorld);
    assert.deepEqual(await current(), archivedWorld);
    await open("edit");
    await page.locator("#studio-seed").fill("876");
    await click("apply");
    assert.equal((await current()).seed, 876);
    await page.locator("#source").selectOption("demo");
    assert.deepEqual(await current(), savedWorld);
    assert.deepEqual(
      await page.evaluate(() => JSON.parse(localStorage.getItem("ornis.atlas.world.v1"))),
      savedWorld,
    );

    await open("terrarium");
    const stage = page.locator("#studio-stage"),
      hud = page.locator("#studio-hud");
    assert.equal(await stage.getAttribute("data-mode"), "terrarium");
    assert.equal(await stage.locator("#map").count(), 1);
    assert.equal(await hud.isVisible(), true);
    assert.ok((await page.locator("#studio-date").textContent()).includes(initialDay.date));
    assert.equal(await page.locator(".layout").evaluate((n) => n.inert), true);
    await page.keyboard.press("Escape");
    assert.equal(await stage.isVisible(), false);
    assert.equal(await page.locator(".mapwrap > #map").count(), 1);
    assert.equal(await page.evaluate(() => document.activeElement.id), "studio-tools");
    await open("terrarium");
    await click("stage-saver");
    assert.equal(await stage.getAttribute("data-mode"), "screensaver");
    assert.equal(await hud.isVisible(), false);
    assert.equal(await stage.evaluate((n) => getComputedStyle(n).cursor), "none");
    await page.mouse.move(20, 20);
    await stage.waitFor({ state: "hidden" });
    assert.equal(await page.locator(".mapwrap > #map").count(), 1);
    assert.deepEqual(await page.evaluate(() => ORNISAtlas.dailySnapshot()), initialDay);

    await page.setViewportSize({ width: 390, height: 844 });
    await open("edit");
    const bounds = await page.locator("#studio-editor").boundingBox();
    assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 390, "mobile editor must fit");
    const mobileMap = await page.locator("#map").boundingBox();
    assert.ok(bounds.y + bounds.height <= mobileMap.y, "keep mobile territories available for selection");
    await page.keyboard.press("Escape");
    await page.evaluate(() => {
      document.getElementById("studio-stage").requestFullscreen = () => Promise.reject(Error("unsupported"));
    });
    await open("saver");
    assert.equal(await stage.isVisible(), true);
    const windowed = await stage.boundingBox();
    assert.deepEqual(windowed, { x: 0, y: 0, width: 390, height: 844 });
    await page.keyboard.press("Space");
    assert.equal(await stage.isVisible(), false);
    assert.equal(await page.locator(".layout").evaluate((n) => n.inert), false);
    assert.deepEqual(errors, []);
    assert.deepEqual(externalRequests, []);
    console.log(
      "Studio passed · map editing, archive isolation, persistence, Terrarium, screensaver, mobile and offline",
    );
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
