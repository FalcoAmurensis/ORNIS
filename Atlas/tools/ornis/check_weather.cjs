// Offline KMA browser integration test. Only the public API transport is mocked.
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, headless:true });
  try {
    const page = await browser.newPage({timezoneId:"Asia/Seoul"});
    await page.clock.install({time:new Date("2026-12-10T00:12:00+09:00")});
    const errors=[], requests=[];
    let fail=false;
    page.on("pageerror", e => errors.push(e.message));
    await page.route("https://apis.data.go.kr/**", async route => {
      const p=new URL(route.request().url()).searchParams;
      requests.push([p.get("base_date"),p.get("base_time")]);
      assert.equal(p.get("serviceKey"), "test+key");
      assert.equal(p.get("nx"), "60"); assert.equal(p.get("ny"), "127");
      if(fail) return route.fulfill({status:503,body:""});
      const prev=p.get("base_time")==="2300";
      const item=[["T1H","-2.1"],["PTY","3"],["WSD","2.5"]].map(([category,obsrValue])=>({
        category,obsrValue,baseDate:p.get("base_date"),baseTime:p.get("base_time"),nx:60,ny:127
      }));
      await route.fulfill({json:{response:{header:{resultCode:prev?"00":"03"},body:{items:{item:prev?item:[]}}}}});
    });
    await page.goto(pathToFileURL(path.resolve("Atlas/previews/ornis_atlas.html")).href);
    assert.equal(requests.length,0);
    await page.click("#kma-label");
    await page.fill("#kma-key","test%2Bkey");await page.fill("#kma-x","60");await page.fill("#kma-y","127");
    await page.click("#kma-form [type=submit]");
    await page.waitForFunction(()=>window.AtlasWeather.current()?.kind==="snow");
    assert.deepEqual(requests.slice(0,2),[["20261210","0000"],["20261209","2300"]]);
    assert.equal(await page.evaluate(()=>AtlasWeather.current().tempC),-2.1);
    assert.equal(await page.evaluate(()=>JSON.stringify(localStorage).includes("test+key")),false);
    fail=true;await page.click("#kma-form [type=submit]");
    await page.waitForFunction(()=>document.getElementById("kma-status").textContent.includes("이전 실황"));
    await page.click("#kma-stop");
    assert.equal(await page.evaluate(()=>AtlasWeather.current()),null);
    assert.equal(await page.evaluate(()=>localStorage.getItem("ornis-kma-grid-v1")),null);
    assert.deepEqual(errors,[]);
    const relay=await browser.newPage();
    await relay.clock.install({time:new Date("2026-12-10T09:15:00+09:00")});
    await relay.route("http://127.0.0.1:8765/ornis_atlas.html",r=>r.fulfill({
      path:path.resolve("Atlas/previews/ornis_atlas.html"),contentType:"text/html; charset=utf-8"}));
    let queries=0;
    await relay.route("http://127.0.0.1:8765/api/ornis/kma?**",r=>{
      assert.equal(new URL(r.request().url()).searchParams.has("serviceKey"),false);
      return r.fulfill({json:{observation:++queries===1?null:{kind:"wet",tempC:6.2,windMps:1.1,
        observedAt:Date.parse("2026-12-10T08:50:00+09:00"),nx:60,ny:127}}});
    });
    await relay.goto("http://127.0.0.1:8765/ornis_atlas.html");
    await relay.click("#kma-label");await relay.fill("#kma-x","60");await relay.fill("#kma-y","127");
    await relay.click("#kma-form [type=submit]");
    await relay.waitForFunction(()=>AtlasWeather.current()?.kind==="wet");
    assert.equal(queries,2);assert.match(await relay.locator("#kma-status").innerText(),/08:50 KST/);
    console.log("PASS KMA: opt-in, KST midnight fallback, snow, units, session key, failure, disconnect, widget relay");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
