// Exercise the portable release through the same canvas clicks as the editor.
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [], remote = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => { if (/^https?:/.test(r.url())) remote.push(r.url()); });
    await page.goto(pathToFileURL(path.resolve(process.argv[2] || "Atlas/previews/ornis_atlas.html")).href);
    await page.evaluate(async () => {await Promise.all([BirdArt.ready,OrnisTerrain.ready]);});
    const observed = await page.evaluate(() => ORNISAtlas.dailySnapshot());
    async function open() {
      await page.click("#studio-tools");
      await page.click("#studio-edit");
    }
    async function canvasClick(x,y) {
      const p = await page.locator("#map").evaluate((canvas, pt) => {
        const b = canvas.getBoundingClientRect(), s = Math.min(b.width/canvas.width,b.height/canvas.height);
        return {x:b.left+(b.width-canvas.width*s)/2+pt.x*s, y:b.top+(b.height-canvas.height*s)/2+pt.y*s};
      }, {x,y});
      await page.mouse.click(p.x,p.y);
    }
    const draft = () => page.evaluate(() => AtlasPainter.draft() || []);
    await open();
    await page.selectOption("#studio-season","spring");
    const bloomImages = new Set();
    for (const stage of ["buds","early","full","falling"]) {
      await page.selectOption("#studio-bloom",stage);
      bloomImages.add(await page.evaluate((expected) => {
        const choice = AtlasStudio.environmentPreview();
        if (choice.bloomStage !== expected) throw Error("Blossom preview did not update");
        const env = AtlasEnvironment.state(new Date(2026,3,3,12), null, choice);
        const sample = document.createElement("canvas"); sample.width = 96; sample.height = 72;
        OrnisTerrain.paintProp(sample.getContext("2d"), {key:"cherry_tree",x:48,y:64}, env);
        return sample.toDataURL();
      },stage));
    }
    assert.equal(bloomImages.size,4,"All four spring poses should be visually distinct");
    await page.selectOption("#studio-season","winter");
    const snowImages = new Set();
    for (const stage of ["off","thin","deep","thaw"]) {
      await page.selectOption("#studio-snow",stage);
      snowImages.add(await page.evaluate(() => {
        const env = AtlasEnvironment.state(new Date(2026,0,9,12), null, AtlasStudio.environmentPreview());
        const sample = document.createElement("canvas"); sample.width = 256; sample.height = 200;
        const cells = [];
        for (let x=8;x<256;x+=8) for (let y=8;y<200;y+=8) cells.push({x,y});
        const scene = OrnisTerrain.makeScene({cells, owners:cells.map(()=>0), species:[{key:"eurasian_kestrel"}], habitats:["meadow"], step:8, seed:802});
        OrnisTerrain.paintGround(sample.getContext("2d"),scene,env);
        return sample.toDataURL();
      }));
    }
    assert.equal(snowImages.size,4,"Thin, deep, melting, and dry ground should look different");
    assert.equal(await page.locator("#world-brush optgroup option").count(),49);
    await page.selectOption("#world-brush","cherry_tree");
    await canvasClick(280,480);
    assert.deepEqual(await draft(),[{key:"cherry_tree",x:280,y:480}]);
    await canvasClick(500,350);
    assert.equal((await draft()).length,1);
    await page.selectOption("#world-brush","short_grass");
    await canvasClick(280,480);
    assert.equal((await draft()).length,2);
    await page.click("button[aria-label='배치 되돌리기']");
    assert.equal((await draft()).length,1);
    await page.click("#studio-apply");
    assert.equal(await page.evaluate(() => ORNISWorldEditor.snapshot().stamps[0].key),"cherry_tree");
    assert.deepEqual(await page.evaluate(() => ORNISAtlas.dailySnapshot()),observed);
    const saved = await page.evaluate(() => ORNISAtlas.history.snapshot());
    assert.equal(saved.editor.stamps[0].key,"cherry_tree");
    await page.reload();
    await page.waitForFunction(()=>window.ORNISWorldEditor?.snapshot().stamps?.length===1);
    await open();
    await page.selectOption("#world-brush","@erase");
    await canvasClick(280,480);
    assert.deepEqual(await draft(),[]);
    await page.click("#studio-cancel");
    assert.equal(await page.evaluate(()=>ORNISWorldEditor.snapshot().stamps.length),1);
    await open();
    await page.selectOption("#world-brush","@erase");
    await canvasClick(280,480);
    await page.click("#studio-apply");
    assert.equal(await page.evaluate(()=>Object.hasOwn(ORNISWorldEditor.snapshot(),"stamps")),false);
    await page.evaluate((checkpoint) => ORNISAtlas.history.restore(checkpoint),saved);
    assert.equal(await page.evaluate(() => ORNISWorldEditor.snapshot().stamps[0].key),"cherry_tree");
    await page.click("#live");
    assert.equal(await page.evaluate(()=>Object.hasOwn(ORNISWorldEditor.snapshot(),"stamps")),false);
    assert.deepEqual(errors,[]);
    assert.deepEqual(remote,[]);
    console.log("PASS offline painter: 49 assets, placement, protected bowl, layers, undo, apply/reload, cancel, erase, observation isolation");
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
