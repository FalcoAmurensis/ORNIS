// Usage matches check_atlas.cjs; an optional second argument saves screenshots.
const assert = require("node:assert/strict");
const {mkdir} = require("node:fs/promises");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

(async () => {
  const file=path.resolve(process.argv[2] || "Atlas/previews/bird_asset_viewer.html");
  const screenshots=process.argv[3];
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH, headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1360,height:900},deviceScaleFactor:1});
    const errors=[], requests=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url()))requests.push(r.url());});
    await page.context().setOffline(true);
    await page.goto(pathToFileURL(file).href);
    await page.locator("#gallery button").first().waitFor();
    const roster=await page.evaluate(()=>ORNIS.manifest.species.map(s=>[s.key,s.scientific]));
    assert.equal(await page.locator("#gallery button").count(),roster.length);
    const gallery=await page.locator("#gallery button").evaluateAll(buttons=>buttons.map(b=>{
      const c=b.querySelector("canvas"), data=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
      return [b.dataset.key,b.querySelector("em").textContent,data.some((value,i)=>i%4===3&&value===255)];
    }));
    assert.deepEqual(gallery,roster.map(([key,scientific])=>[key,scientific,true]));
    if(process.env.ORNIS_EXPECT_REVIEW==="1"){
      assert.equal(await page.evaluate(()=>Object.keys(ORNIS.qa).length),roster.length);
      for(const [key] of roster){
        await page.locator(`#gallery [data-key="${key}"]`).click();
        const status=await page.innerText("#qa");
        assert.doesNotMatch(status,/미검수/,key);
        assert.match(status,/시각 검수/,key);
      }
      await page.locator("#gallery button").first().click();
    }
    await page.click("#play");
    await page.click("[data-action=fly]");
    await page.click("#next");assert.equal(await page.innerText("#frame"),"2 / 4");
    await page.click("#previous");assert.equal(await page.innerText("#frame"),"1 / 4");
    for(const scale of [1,2,4,8]){
      await page.selectOption("#scale",String(scale));
      assert.equal(await page.locator("#specimen").evaluate(el=>el.width),48*scale);
    }
    for(const bg of ["map","dark","light"])await page.selectOption("#bg",bg);
    await page.click("#flip");assert.equal(await page.getAttribute("#flip","aria-pressed"),"true");
    await page.selectOption("#speed","2");
    await page.click("#play");
    await page.waitForFunction(()=>document.querySelector("#frame").textContent!=="1 / 4");
    await page.click("#play");
    const [key,name]=roster.at(-1);
    await page.fill("#search",name);
    assert.equal(await page.locator("#gallery button").count(),1);
    await page.click("#gallery button");assert.equal(await page.innerText("#latin"),name);
    await page.fill("#search","");
    await page.selectOption("#compare",key);
    assert.match(await page.innerText("#compareNames"),/2×$/);
    for(const action of ["idle","move","sleep","drink","peck","preen","fly","portrait"]){
      await page.click("[data-action="+action+"]");
      assert.equal(await page.locator("#sheet").evaluate(el=>el.height),action==="portrait"?64:48);
      assert(await page.locator("#saveSheet").evaluate(el=>el.href.startsWith("data:image/png;")));
      const offer=page.waitForEvent("download");
      await page.click("#saveFrame");
      assert.equal((await offer).suggestedFilename(),key+"-"+action+"-1.png");
    }
    for(let i=0;i<7;i++)await page.click("#place");
    assert(await page.locator("#place").isDisabled());assert.equal(await page.innerText("#bowlCount"),"8 / 8");
    await page.click("#clear");assert(await page.locator("#place").isEnabled());
    await page.click("#place");
    for(const a of ["idle","fly","drink"])await page.selectOption("#bowlAction",a);
    await page.selectOption("#scale","4");await page.click("[data-action=idle]");
    await page.click("#flip");await page.locator("#gallery button").first().click();
    await page.evaluate(()=>window.scrollTo(0,0));
    if(screenshots){
      await mkdir(screenshots,{recursive:true});
      await page.screenshot({path:path.join(screenshots,"viewer-desktop.png")});
    }
    for(const width of [320,390,768]){
      await page.setViewportSize({width,height:844});await page.selectOption("#scale","8");
      for(const a of ["idle","portrait"]){
        await page.click("[data-action="+a+"]");
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),
               "Horizontal page overflow at "+width+"px on "+a);
        assert(await page.locator("#stage").evaluate(s=>s.scrollWidth>=s.querySelector("canvas").width));
      }
    }
    await page.setViewportSize({width:390,height:844});
    await page.click("[data-action=idle]");await page.selectOption("#scale","4");
    await page.evaluate(()=>window.scrollTo(0,0));
    if(screenshots)await page.screenshot({path:path.join(screenshots,"viewer-mobile.png")});
    assert.deepEqual(requests,[]);assert.deepEqual(errors,[]);
    console.log(JSON.stringify({species:roster.length,actions:8,zooms:4,widths:[320,390,768,1360],errors,remoteRequests:requests}));
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
