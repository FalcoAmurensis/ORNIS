// Canvas-level checks using the embedded seasonal PNG and the actual terrain renderer.
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

(async () => {
  const pageFile = path.resolve(process.argv[2] || "Atlas/previews/ornis_atlas.html");
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,args:["--disable-accelerated-2d-canvas"]});
  try {
    const page = await browser.newPage();
    const errors = [], network = [];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{ if (/^https?:/.test(r.url())) network.push(r.url()); });
    await page.goto(pathToFileURL(pageFile).href);
    await page.evaluate(()=>OrnisTerrain.ready);
    const counts = await page.evaluate(()=>{
      const check = (value,why) => { if (!value) throw Error(why); };
      const habitats = Object.keys(ORNIS.habitats.types);
      const species = habitats.map(type=>({key:Object.entries(ORNIS.habitats.species).find(([,v])=>v.primary===type)[0]}));
      const w=960,h=320,cells=[],owners=[];
      for (let y=8;y<h;y+=8) for (let x=8;x<w;x+=8) {
        cells.push({x,y});
        owners.push(Math.floor(x/192)+5*Math.floor(y/160));
      }
      const options = {cells,owners,species,habitats,step:8,seed:802};
      const scene = OrnisTerrain.makeScene(options);
      const stable = OrnisTerrain.makeScene(options);
      check(JSON.stringify(scene.props)===JSON.stringify(stable.props),"seed changes native object anchors");
      check(habitats.every(type=>scene.props.some(p=>p.habitat===type)),"one or more habitats have no furnishings");
      check(scene.props.every((p,i)=>!i || p.y>=scene.props[i-1].y),"prop depth order");
      const ground = document.createElement("canvas");
      ground.width=w; ground.height=h;
      const ctx = ground.getContext("2d",{willReadFrequently:true});
      const now = new Date(2024,0,14,12);
      const state = (season,snow) => AtlasEnvironment.state(now,null,{season,snow});
      check(!state("winter",null).snow,"calendar alone added snow");
      check(AtlasEnvironment.state(now,{kind:"snow"}).snow,"observed snow missing");
      check(!AtlasEnvironment.state(now,{kind:"snow"},{snow:false}).snow,"explicit dry ground ignored");
      check(!AtlasEnvironment.state(now,{kind:"sleet",tempC:4}).snow,"warm sleet accumulated");
      check(AtlasEnvironment.state(now,{kind:"sleet",tempC:-1}).snow,"freezing sleet failed to accumulate");
      function pixels(s,env) {
        ctx.clearRect(0,0,w,h);
        OrnisTerrain.paintGround(ctx,s,env);
        return ctx.getImageData(0,0,w,h).data;
      }
      const isTree = t=>["cherry_tree","fruit_tree","broadleaf_tree"].includes(t.key);
      const trees=scene.props.filter(isTree), cherries=trees.filter(t=>t.key==="cherry_tree");
      function compare(before,after,mask,near,radius) {
        let count = 0;
        for (let i=0;i<before.length;i+=4) {
          if (![0,1,2,3].some(c=>before[i+c]!==after[i+c])) continue;
          const x=(i/4)%w+.5, y=Math.floor(i/4/w)+.5;
          if (mask && !ctx.isPointInPath(mask,x,y)) throw Error("seasonal pixels escaped at "+x+","+y+" ("+before.slice(i,i+4)+" → "+after.slice(i,i+4)+")");
          check(!near || near.some(p=>(p.x-x)**2+(p.y-y)**2<radius**2),"seasonal pixels too far from tree");
          count++;
        }
        return count;
      }
      const spring=state("spring",false), autumn=state("autumn",false), winter=state("winter",false);
      const petals = compare(pixels({...scene,petals:[]},spring),pixels(scene,spring),scene.water,cherries,56);
      const leaves = compare(pixels({...scene,leaves:[]},autumn),pixels(scene,autumn),scene.land,trees,47);
      const floating = compare(pixels({...scene,floating:[]},autumn),pixels(scene,autumn),scene.water,trees,56);
      const noop = compare(pixels({...scene,petals:[]},winter),pixels(scene,winter));
      check(noop===0,"winter drew spring petals");
      const snowMask = new Path2D(scene.snow); snowMask.addPath(scene.ice);
      const snow = compare(pixels(scene,winter),pixels(scene,state("winter",true)),snowMask);
      for (const [id,n] of Object.entries({petals,leaves,floating,snow})) check(n>0,"visible pixels missing for "+id);
      const colorCount=new Set();
      for (const season of ORNIS.worldArt.manifest.seasons) {
        const p=pixels(scene,state(season,false));
        let hash=0;
        for(let i=0;i<p.length;i+=17) hash=(Math.imul(hash,31)+p[i])|0;
        colorCount.add(hash);
      }
      check(colorCount.size===4,"season previews are identical");
      const dryScene = OrnisTerrain.makeScene({...options,habitats:habitats.map(()=>"stone")});
      const cherry = {key:"cherry_tree",x:96,y:88}, puddle = {key:"open_water",x:104,y:104};
      const marks = [cherry,puddle], mark = "floating_petals";
      const can = (list,season=spring)=>OrnisTerrain.canStamp(mark,104,104,season,dryScene,list);
      check(!can([puddle]) && !can([cherry]) && !can(marks,autumn),"manual petals ignore habitat or season");
      check(can(marks),"manual cherry and pond cannot host spring petals");
      ctx.clearRect(0,0,w,h);
      OrnisTerrain.paintStamp(ctx,mark,104,104,spring,dryScene,marks);
      const applied=ctx.getImageData(0,0,w,h).data;
      const [ax,ay]=ORNIS.worldArt.manifest.assets.open_water.anchor;
      let painted=0;
      for(let i=3;i<applied.length;i+=4) if(applied[i]) {
        painted++;
        const x=Math.floor(i/4)%w, y=Math.floor(i/4/w);
        check(x>=104-ax && x<120-ax && y>=104-ay && y<120-ay,"manual petals escaped painted water");
      }
      check(painted>0,"manual water and cherry failed to render petals");
      check(!OrnisTerrain.canStamp("ground_snow",72,72,winter,dryScene,marks),"dry manual brush deposited snow");
      check(OrnisTerrain.canStamp("ground_snow",72,72,state("winter",true),dryScene,marks),"snow was unavailable after explicit selection");
      return {habitats:habitats.length,props:scene.props.length,petalPixels:petals,groundLeafPixels:leaves,floatingLeafPixels:floating,snowIcePixels:snow};
    });
    // Track two actually painted trees and an arriving bird in the visible
    // canvas. This also catches accidentally baking a manual prop into the
    // background and drawing it for a second time in the foreground.
    await page.evaluate(()=>{
      const key="broadleaf_tree", [ax,ay]=ORNIS.worldArt.manifest.assets[key].anchor;
      const marks=[{key,x:280,y:184},{key,x:280,y:520}];
      const target=document.createElement("canvas").getContext("2d");
      const draw=CanvasRenderingContext2D.prototype.drawImage;
      const bird=BirdArt.draw, frames=[];
      let crop,frame=[];
      window.terrainDepth={frames,background:0};
      CanvasRenderingContext2D.prototype.drawImage=function(image,...args){
        if(this===target) crop=image;
        if(this.canvas.id==="map" && image.width===1000 && image.height===720) {
          frame=[]; frames.push(frame);
          if(frames.length>180) frames.shift();
        }
        if(crop && image===crop && args.length===2 && args[0]===280-ax) {
          const which=args[1]===184-ay ? "back" : args[1]===520-ay ? "front" : "";
          if(which && this.canvas.id==="map") frame.push(which);
          if(which && this!==target && this.canvas.id!=="map") window.terrainDepth.background++;
        }
        return draw.call(this,image,...args);
      };
      BirdArt.draw=function(context,key,action,f,x,y,...rest){
        if(context.canvas.id==="map" && action!=="fly" && y>240 && y<460) frame.push("bird");
        return bird.call(this,context,key,action,f,x,y,...rest);
      };
      OrnisTerrain.draw(target,key,0,0,AtlasEnvironment.state(new Date(),null,AtlasStudio.environmentPreview()));
      const world=ORNISWorldEditor.snapshot();
      ORNISWorldEditor.restore({...world,stamps:marks});
    });
    await page.locator("[data-visit]").first().click();
    await page.waitForFunction(()=>terrainDepth.frames.some(events=>{
      const back=events.indexOf("back"), bird=events.indexOf("bird"), front=events.indexOf("front");
      return back>=0 && bird>back && front>bird && events.lastIndexOf("front")===front && events.lastIndexOf("back")===back;
    }),null,{timeout:8000}).catch(async err=>{
      const state=await page.evaluate(()=>({frames:terrainDepth.frames.slice(-4),world:ORNISWorldEditor.snapshot(),background:terrainDepth.background}));
      throw Error(err.message+" "+JSON.stringify(state));
    });
    assert.equal(await page.evaluate(()=>terrainDepth.background),0,"manual props were also baked into the terrain");
    assert.deepEqual(errors,[]); assert.deepEqual(network,[]);
    console.log("Seasonal terrain passed",counts);
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
