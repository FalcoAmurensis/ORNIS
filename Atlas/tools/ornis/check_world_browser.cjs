// Exercise the actual local handler, packaged Atlas, settings and editor in a disposable world.
const assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const readline = require("node:readline");
const path = require("node:path");
const {chromium} = require(process.env.PLAYWRIGHT_CORE || "playwright-core");
async function main() {
  const server=spawn(process.env.ATLAS_PYTHON || "python",["-u","-m","Atlas.tools.ornis.world_browser_fixture"],{stdio:["pipe","pipe","inherit"]});
  const lines=readline.createInterface({input:server.stdout})[Symbol.asyncIterator]();
  let browser;
  try {
    const {value:url}=await lines.next();
    assert.match(url,/^http:\/\/127\.0\.0\.1:/);
    browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH});
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const errors=[];page.on("pageerror",e=>errors.push(e.message));
    await page.goto(url);await page.evaluate(()=>Promise.all([BirdArt.ready,OrnisTerrain.ready]));
    await page.locator("#world-panel summary").click();
    await page.locator("#world-migrate").click();
    await page.waitForFunction(()=>ORNISAtlas.history.current().source==="persistent");
    const frame=()=>page.evaluate(()=>fetch("/api/world/state").then(r=>r.json()));
    const initial=await frame();
    assert(Object.keys(initial.artifacts).length>0 && Object.keys(initial.territory).length>0);
    await page.selectOption("#world-param","radial_bias");
    await page.fill("#world-value","0.75");await page.locator("#world-settings button").first().click();
    await page.waitForFunction(async()=> (await (await fetch("/api/world/state")).json()).config.radial_bias===.75);
    await page.locator("#object-inherit").click();
    await page.fill("#zone-x","760");await page.fill("#zone-y","384");
    await page.locator("#world-zone button").click();
    await page.waitForFunction(async()=> (await (await fetch("/api/world/state")).json()).manual.zones?.["760,384"]==="locked");
    await page.locator("#world-panel summary").click();
    await page.locator("#studio-tools").click();await page.locator("#studio-edit").click();
    await page.selectOption("#studio-species","tree_sparrow");await page.selectOption("#studio-habitat","meadow");
    await page.locator("#studio-apply").click();
    await page.waitForFunction(async()=> (await (await fetch("/api/world/state")).json()).manual.overrides.tree_sparrow==="meadow");
    await page.reload();await page.waitForFunction(()=>ORNISAtlas.history.current().source==="persistent");
    assert.equal((await frame()).config.radial_bias,.75);
    assert.equal((await frame()).manual.overrides.tree_sparrow,"meadow");
    assert.equal((await frame()).manual.zones["760,384"],"locked");
    server.stdin.write("year\n");
    const {value:year}=await lines.next();
    await page.goto(year);await page.waitForFunction(()=>ORNISAtlas.history.current().source==="persistent");
    for (const n of [1,7,30,90,365]) {
      await page.locator("#slider").evaluate((el,n)=>{el.value=n;el.dispatchEvent(new Event("input"));},n);
      await page.waitForFunction(n=>document.querySelector("#slider").value==String(n) &&
        ORNISAtlas.history.current().day===new Date(Date.UTC(2025,0,1+n)).toISOString().slice(0,10),n);
      await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
      await page.locator("#map").screenshot({path:path.join("doc","world-year","atlas-day-"+n+".png")});
      if (n<365) assert(await page.locator("#studio-edit").isDisabled());
    }
    assert.deepEqual(errors,[]);console.log("PASS migration, settings, editor, restart and five historical Atlas renders");
  } finally {
    if (browser) await browser.close();
    server.stdin.end();if (server.exitCode===null) await once(server,"exit");
  }
}
main().catch(err=>{console.error(err);process.exitCode=1;});

