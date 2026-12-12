/* Native-pixel terrain for the observation map. World coordinates are shared by
   ground tiles, habitat objects and the birds' feet. */
window.OrnisTerrain = (() => {
  "use strict";
  const world = ORNIS.worldArt, source = new Image(), cherry = world.bloomPng ? new Image() : null;
  function load(image,url) {
    return new Promise((resolve,reject)=>{
      image.onload=resolve; image.onerror=()=>reject(new Error("환경 PNG를 읽을 수 없습니다."));
      image.src=url;
    });
  }
  const landscape = {};
  const ready = Promise.all([
    load(source,world.png), cherry && load(cherry,world.bloomPng),
    ...Object.entries(world.landscape || {}).map(([key,url]) => {
      landscape[key] = new Image();
      return load(landscape[key],url);
    }),
  ]);
  const wetGround = new Set(["open_water", "shallow_water"]);
  const deciduous = new Set(["cherry_tree", "fruit_tree", "broadleaf_tree"]);
  const snowBearing = new Set(["conifer_tree","evergreen_tree",...deciduous,"dense_scrub","thorn_scrub","snag","hollow_trunk","fallen_log","crevice_rock","cut_bank","fence_post","eaves","building_ledge"]);
  for (const key of Object.keys(world.manifest.treeVariants || {})) {
    if (world.manifest.assets[key].deciduous) deciduous.add(key);
    snowBearing.add(key);
  }
  const furnishings = {
    village: ["eaves","fence_post","fruit_tree","tall_grass","dense_scrub","utility_wire"],
    stone: ["building_ledge","fence_post","dense_scrub","eaves","utility_wire"],
    grove: ["fruit_tree","cherry_tree","dense_scrub","broadleaf_tree","thorn_scrub","tall_grass"],
    broadleaf: ["broadleaf_tree","hollow_trunk","evergreen_tree","fern_patch","broadleaf_tree","snag","fallen_log"],
    pine: ["conifer_tree","hollow_trunk","conifer_tree","fallen_log","conifer_tree","crevice_rock"],
    understory: ["dense_scrub","fern_patch","fallen_log","thorn_scrub","fern_patch","hollow_trunk"],
    meadow: ["tall_grass","dense_scrub","tall_grass","fence_post","thorn_scrub"],
    reedbed: ["reed_clump","tall_grass","dense_scrub"],
    riverbank: ["crevice_rock","cut_bank","tall_grass","fence_post"],
    pond: ["reed_clump","dense_scrub","crevice_rock"],
    neutral: ["tall_grass","dense_scrub","crevice_rock"],
  };
  const cropCache = new Map(), patternCache = new Map();
  // Sheet rectangles stay in native pixels. Cache each sprite at map size so
  // snow, seasonal effects, editor guides and hit testing share one geometry.
  function crop(image,frame,key) {
    const out = document.createElement("canvas");
    [out.width,out.height] = world.manifest.assets[key].size;
    const g = out.getContext("2d");
    g.imageSmoothingEnabled = false;
    g.drawImage(image,...frame,0,0,out.width,out.height);
    return out;
  }
  function tile(key, season) {
    const id = key + "/" + season;
    if (cropCache.has(id)) return cropCache.get(id);
    const out = crop(source,world.manifest.assets[key].frames[season],key);
    cropCache.set(id,out);
    return out;
  }
  const bloomOrder = ["buds","early","full","falling"];
  function objectArt(key,env) {
    const stage = bloomOrder.indexOf(env.bloomStage);
    if (key!=="cherry_tree" || env.season!=="spring" || stage<0 || !cherry?.naturalWidth) return tile(key,env.season);
    const id="cherry/spring/"+stage;
    if (!cropCache.has(id)) {
      cropCache.set(id,crop(cherry,[stage%2*48,Math.floor(stage/2)*56,48,56],key));
    }
    return cropCache.get(id);
  }
  const shedding = env => env.season==="spring" && (!env.bloomStage || ["full","falling"].includes(env.bloomStage));
  function pattern(ctx,key,season) {
    const id = key + "/" + season;
    if (!patternCache.has(id)) {
      let image=tile(key,season);
      if (["short_grass","leaf_litter","needle_floor","wet_mud","gravel_bar","shallow_water","open_water"].includes(key)) {
        // Retain native pixels but vary the starting phase and handedness of a
        // texture. A large forest floor should not read as a 16px stamp grid.
        const patch=document.createElement("canvas"), w=image.width, h=image.height;
        patch.width=w*5; patch.height=h*5;
        const g=patch.getContext("2d");
        for(let y=0;y<5;y++) for(let x=0;x<5;x++) {
          g.save(); g.translate(x*w,y*h); g.beginPath(); g.rect(0,0,w,h); g.clip();
          if(hash(x,y,5)>.5) { g.translate(w,0); g.scale(-1,1); }
          const ox=Math.floor(hash(x,y,12)*w), oy=Math.floor(hash(y,x,27)*h);
          for(const dx of [-ox,w-ox]) for(const dy of [-oy,h-oy]) g.drawImage(image,dx,dy);
          g.restore();
        }
        image=patch;
      }
      patternCache.set(id,ctx.createPattern(image,"repeat"));
    }
    return patternCache.get(id);
  }
  function draw(ctx,key,x,y,env) {
    if (!source.naturalWidth || !world.manifest.assets[key]) return;
    const [ax,ay] = world.manifest.assets[key].anchor;
    ctx.drawImage(objectArt(key,env),Math.round(x-ax),Math.round(y-ay));
  }
  // Lay the snow sprite only over upward-facing opaque pixels. A rock, roof
  // or forked tree keeps its original silhouette and its transparent holes.
  function snowyObject(key,env) {
    const {season,snowStage="deep"}=env;
    const id = [key,season,"snow",snowStage,env.bloomStage].join("/");
    if (cropCache.has(id)) return cropCache.get(id);
    const base = objectArt(key,env), snow = tile("object_snow",overlaySeason("object_snow",season));
    const out = document.createElement("canvas");
    out.width = base.width; out.height = base.height;
    const g = out.getContext("2d");
    g.drawImage(base,0,0);
    const pixels = g.getImageData(0,0,out.width,out.height);
    const bounds = world.manifest.assets.object_snow.bounds?.[overlaySeason("object_snow",season)];
    const [left,top,right,bottom] = bounds || [0,0,snow.width,snow.height];
    const sw = right-left, sh = bottom-top;
    const flakes = snow.getContext("2d").getImageData(left,top,sw,sh).data;
    for (let y=0;y<out.height;y++) for (let x=0;x<out.width;x++) {
      const i = 4*(y*out.width+x);
      if (!pixels.data[i+3] || (y >= 2 && pixels.data[i-4*out.width+3] && pixels.data[i-8*out.width+3])) continue;
      const retention=hash(Math.floor(x/3),Math.floor(y/2),23);
      if ((snowStage==="thin" && retention>.53) || (snowStage==="thaw" && retention>.22)) continue;
      const f = 4*((y%sh)*sw+(x%sw));
      if (!flakes[f+3]) continue;
      for (let c=0;c<3;c++) pixels.data[i+c] = flakes[f+c];
    }
    g.putImageData(pixels,0,0);
    cropCache.set(id,out);
    return out;
  }
  function hash(x,y,seed) {
    let v = Math.imul(x,374761393)^Math.imul(y,668265263)^seed;
    v = Math.imul(v^(v>>>13),1274126177);
    return ((v^(v>>>16))>>>0)/4294967296;
  }
  const dist = (a,b) => (a.x-b.x)**2 + (a.y-b.y)**2;
  const phaseKey = (x,y) => x*4096+y;
  function groupPath(map,key) {
    if (!map.has(key)) map.set(key,new Path2D());
    return map.get(key);
  }
  function cutPath(rect,x,y,step) { rect.rect(x-step/2,y-step/2,step,step); }
  function surface(site,phase,grovePool) {
    const {x,y,habitat} = site;
    const contour = Math.sin(x/78+phase)+Math.cos(y/54-phase)+.48*Math.sin((x+y)/45);
    if (habitat==="riverbank" && ORNIS.stream)
      return contour>1.1 ? "short_grass" : "gravel_bar";
    if (habitat === "pond" || habitat === "reedbed" || habitat === "riverbank") {
      const meander = y+x*.17+Math.sin(x/64+phase)*21+Math.sin(x/153-phase)*26;
      const bank = Math.abs(((meander%126+126)%126)-63);
      const pool = Math.sin(x/45+phase)*Math.cos(y/37-phase)+.32*Math.sin((x+y)/46);
      const level = habitat === "riverbank" ? (26-bank)/18 : pool+(habitat === "pond" ? .20 : -.08);
      if (level > .54) return "open_water";
      if (level > .10) return "shallow_water";
      if (level > -.10) return "water_edge";
      return habitat === "riverbank" ? "gravel_bar" : level > -.55 ? "wet_mud" : "short_grass";
    }
    if (habitat === "grove" && grovePool) {
      const r = ((x-grovePool.x)/33)**2+((y-grovePool.y)/22)**2;
      if (r < .47) return "open_water";
      if (r < 1) return "shallow_water";
      if (r < 1.34) return "water_edge";
    }
    switch (habitat) {
      case "village":
        if (contour > .65) return (Math.floor(x/16)%6 === 0 || Math.floor(y/16)%4 === 0) ? "paddy_bund" : "paddy";
        return contour < -.9 ? "stone_paving" : contour > -.48 ? "bare_soil" : "short_grass";
      case "stone": return contour > 1.25 ? "short_grass" : "stone_paving";
      case "broadleaf": case "understory": return contour > 1.35 ? "short_grass" : "leaf_litter";
      case "pine": return contour > 1.55 ? "short_grass" : "needle_floor";
      case "grove": return contour > .12 ? "leaf_litter" : "short_grass";
      case "meadow": return contour < -1.15 ? "bare_soil" : "short_grass";
      default: return "short_grass";
    }
  }
  // Pick an inland spot in a grove. Its low bank gives flowering trees a
  // natural waterline even when the observed species do not claim a wetland.
  function grovePoolFor(sites,at,step,seed) {
    let best, rank = -1;
    for (const p of sites) {
      if (p.habitat !== "grove" || Math.round(p.x/step)%3 || Math.round(p.y/step)%3) continue;
      const score = hash(p.x+19,p.y,seed);
      if (score <= rank) continue;
      if ([[4,0],[-4,0],[0,3],[0,-3]].every(([a,b]) => at(p.x+a*step,p.y+b*step)?.habitat === "grove")) {
        rank = score; best = p;
      }
    }
    return best;
  }
  function accessory(p) {
    const {v,species} = p;
    const key = world.manifest.treeVariants?.[p.key] || p.key;
    if (key === "eaves" && species === "barn_swallow") return ["mud_nest",.14,.42];
    if (key === "broadleaf_tree" && species === "black_naped_oriole") return ["hanging_nest",.23,.52];
    if (key === "broadleaf_tree" && ["large_billed_crow","oriental_magpie","carrion_crow"].includes(species)) return ["stick_nest",-.07,.48];
    if (p.key === "fruit_tree" && v < .52) return ["blossom",-.17,.60];
    if (key === "conifer_tree" && v < .65) return ["cone",.30,.05];
    if ((key === "broadleaf_tree" || key === "fruit_tree") && v > .72) return ["mast",-.27,.04];
    if ((key === "snag" || key === "fallen_log") && v < .65) return ["ant_patch",.23,.06];
    if (key === "snag" && v > .7) return ["high_perch",.12,.74];
    if (key === "broadleaf_tree" && v < .22) return ["twig_branch",.19,.54];
    return null;
  }
  // Pick a stable age for each planting site from the selected calendar day.
  // Reserve sites first, then leave vacancies so a neighbour cannot immediately
  // replace a fading tree or change the species of the remaining trees.
  function ageTrees(props,day,seed,{minDays,maxDays,fadeDays,gapDays}) {
    for (let i=props.length-1;i>=0;i--) {
      const p=props[i];
      if (!p.key.endsWith("_tree")) continue;
      const lifetime=minDays+Math.floor(hash(p.x,p.y,seed^0x59a1)*(maxDays-minDays+1));
      const cycle=lifetime+gapDays;
      const start=Math.floor(hash(p.x,p.y,seed^0xa713)*cycle);
      const age=((day-start)%cycle+cycle)%cycle;
      if (age>=lifetime) {
        props.splice(i,1);
      } else if (age>=lifetime-fadeDays) {
        p.condition=(lifetime-age)/(fadeDays+1);
        p.accessory=null;
      }
    }
  }
  function makeScene({cells,owners,species,habitats,step=8,seed=0,day=null,blocked=()=>false,frame=null,marks=[],island=null}) {
    const sites = cells.map(({x,y},i) => ({x,y,habitat:frame?.habitats[i] ?? habitats[owners[i]] ?? "neutral",species:species[owners[i]]?.key}));
    const grid = new Map(sites.map(p => [phaseKey(p.x,p.y),p]));
    const at = (x,y) => grid.get(phaseKey(Math.round(x/step)*step,Math.round(y/step)*step));
    const phase = hash(43,55,seed)*Math.PI*2, pool = frame ? null : grovePoolFor(sites,at,step,seed);
    const snowSpots=[], thinSnow=new Path2D(), thawSnow=new Path2D();
    const ground = new Map(), borders=new Map(), water = new Path2D(), land = new Path2D(), snow = new Path2D(), ice = new Path2D();
    for (const [i,p] of sites.entries()) p.floor=frame?.floors[i] ?? surface(p,phase,pool);
    // Stored frames already contain their own watercourse. Build generated
    // hydrology before masks, props, footpaths and flight destinations.
    const stream=frame?.stream
      ? {points:frame.stream.points,channel:new Set()}
      : !frame && ORNIS.stream?.({sites,at,step,seed,hash,island});
    for (const p of sites) {
      p.wet = wetGround.has(p.floor);
      if (frame?.stream && p.wet) {
        p.stream = true;
        stream.channel.add(p);
      }
      let base = p.floor;
      if (base === "water_edge" || base === "paddy_bund") {
        cutPath(groupPath(borders,base),p.x,p.y,step);
        base = base === "paddy_bund" ? "bare_soil" : p.habitat === "riverbank" ? "gravel_bar" : "wet_mud";
      }
      cutPath(groupPath(ground,base),p.x,p.y,step);
      cutPath(p.wet ? water : land,p.x,p.y,step);
      if (p.wet && !p.stream && p.habitat !== "riverbank" && p.floor === "shallow_water") cutPath(ice,p.x,p.y,step);
      if (!p.wet && p.floor !== "water_edge") {
        const drift=Math.sin(p.x/37+phase)+Math.cos(p.y/29)+.27*Math.sin((p.x+p.y)/19);
        if(drift>-.7) {
          cutPath(snow,p.x,p.y,step);
          if(drift>.26) cutPath(thinSnow,p.x,p.y,step);
          if(drift>1.13) cutPath(thawSnow,p.x,p.y,step);
          const scatter=hash(p.x+27,p.y,seed);
          if(scatter<.10+Math.max(0,drift)*.31) snowSpots.push({
            x:Math.round(p.x+(hash(p.y,p.x,seed)-.5)*10),y:Math.round(p.y+(hash(p.x,p.y+32,seed)-.5)*12),drift,scatter,
          });
        }
      }
    }
    for (const p of sites) {
      if (p.floor!=="leaf_litter" && p.floor!=="needle_floor") continue;
      if (at(p.x-step,p.y)?.floor==="short_grass" || at(p.x,p.y+step)?.floor==="short_grass")
        cutPath(groupPath(borders,"wood_edge"),p.x,p.y,step);
    }
    const props = [];
    const plannerFor = list=>ORNIS.planting?.({at,props,seed,step,hash,blocked,marks:list});
    const planTree = plannerFor(marks);
    const placed = (p,key,shore=false) => {
      if (planTree && key.endsWith("_tree")) {
        // Same per-site draw as Planting.choose. A season or date change
        // must never reroll a planting site or hide a hand-planted tree.
        if (hash(p.x,p.y,seed^0x36c9115b) >= world.manifest.treeRetention) return false;
        key=planTree(p.x,p.y,"",shore).key;
        if (!key || marks.some(m=>m.key.endsWith("_tree") && dist(p,m)<28**2)) return false;
      }
      if (!world.manifest.assets[key]) return false;
      const obj = {...p,key,v:hash(p.x+13,p.y-11,seed)};
      if (blocked(obj,world.manifest.assets[key])) return false;
      obj.accessory = accessory(obj); props.push(obj); return true;
    };
    // Prefer the shore immediately upwind of a pond, keeping the tree's roots on land.
    if (frame) {
      for (const obj of Object.values(frame.artifacts)) {
        if (obj.lifecycle_state === "removed" || !world.manifest.assets[obj.asset_variant]) continue;
        const p = sites[obj.position];
        props.push({...p,key:obj.asset_variant,condition:obj.condition,v:obj.v ?? .5,accessory:obj.accessory});
      }
    } else {
    const shoreline = sites.filter(p => (["grove","pond","riverbank"].includes(p.habitat) ||
      (planTree && p.habitat==="reedbed")) && !p.wet &&
      p.floor !== "water_edge" && [[24,0],[-24,0],[0,24],[0,-24]].some(([dx,dy])=>at(p.x+dx,p.y+dy)?.wet));
    shoreline.sort((a,b)=>hash(a.x,a.y,seed)-hash(b.x,b.y,seed));
    for (const p of shoreline) {
      // A grove pond can support a flowering tree and a willow on opposite
      // banks. Keep long stretches of reeds and open riverbank between trees.
      const spacing=planTree && p.habitat==="grove" ? 72 : 150;
      if (!props.some(q=>dist(q,p)<spacing**2)) placed(p,"cherry_tree",true);
    }
    for (const p of sites) {
      const row = Math.round(p.y/step), col = Math.round(p.x/step);
      if ((row+Math.floor(phase))%5 || (col+Math.floor(row/5)*3+Math.floor(phase*2))%6) continue;
      const v = hash(p.x,p.y,seed);
      const q = at(p.x+(v-.5)*step*4,p.y+(hash(p.y,p.x,seed)-.5)*step*4) || p;
      if (v < (q.habitat === "neutral" ? .78 : .19) || props.some(other => dist(q,other)<34**2)) continue;
      if (q.wet) {
        if (q.floor === "shallow_water" && !q.stream && q.habitat !== "riverbank" && v > .52) placed(q,"aquatic_plants");
        continue;
      }
      if (q.habitat === "riverbank" && q.floor !== "water_edge" && q.species === "common_kingfisher" && at(q.x+16,q.y)?.wet) {
        placed(q,"overwater_perch"); continue;
      }
      if (q.floor === "paddy") continue;
      const choices = furnishings[q.habitat];
      const i = Math.floor(hash(q.x+68,q.y,seed)*choices.length);
      let key = q.floor === "water_edge" ? "reed_clump" : choices[i];
      if (planTree && q.floor==="short_grass" &&
          ((q.habitat==="stone" && key==="building_ledge") ||
          (q.habitat==="meadow" && v>.76) || (q.habitat==="understory" && v>.7)))
        key="broadleaf_tree";
      if (!world.manifest.assets[key]) key=q.habitat==="stone" ? "crevice_rock" : "fruit_tree";
      if (q.habitat==="village" && (key==="eaves" || key==="utility_wire")) {
        if (q.floor==="short_grass") key="fruit_tree";
        else if (props.some(t=>t.key===key && dist(t,q)<78**2)) key="fence_post";
      }
      placed(q,key);
    }
    if (planTree && world.manifest.treeCycle && Number.isInteger(day))
      ageTrees(props,day,seed,world.manifest.treeCycle);
    }
    props.sort((a,b)=>a.y-b.y || a.x-b.x);
    const trees = props.filter(p=>deciduous.has(p.key)), petals=[], leaves=[], floating=[];
    for (const p of sites) {
      const roll = hash(p.x+31,p.y,seed);
      if (roll > .13) continue;
      if (p.wet) {
        if (roll < .08 && trees.some(t=>t.key==="cherry_tree" && dist(t,p)<43**2)) petals.push(p);
        if (roll < .05 && trees.some(t=>dist(t,p)<42**2)) floating.push(p);
      } else if (p.floor !== "water_edge" && trees.some(t=>dist(t,p)<33**2)) leaves.push(p);
    }
    // Small pools can have too few wet cells to pass the scatter sampling.
    // Keep the first spring petals under the canopy on the actual water.
    if (planTree) for (const tree of trees) {
      if (tree.key!=="cherry_tree" || petals.some(p=>dist(tree,p)<43**2)) continue;
      let closest;
      for (let dx=-40;dx<=40;dx+=step) for (let dy=-40;dy<=40;dy+=step) {
        const p=at(tree.x+dx,tree.y+dy);
        if (p?.wet && dist(p,tree)<43**2 && (!closest || dist(p,tree)<dist(closest,tree))) closest=p;
      }
      if (closest) petals.push(closest);
    }
    // A second click can precede the redraw after painting water or undoing
    // a stroke. Only rebuild the planting lookup if the draft has changed.
    const previewTree = planTree && ((x,y,key,draft=marks) =>
      (draft===marks ? planTree : plannerFor(draft))(x,y,key));
    return {ground,borders,water,land,snow,thinSnow,thawSnow,snowSpots,ice,props,petals,leaves,floating,at,planTree:previewTree,stream};
  }
  function paintTiles(ctx,scene,env) {
    for (const [key,path] of scene.ground) {
      if (!world.manifest.assets[key]) continue;
      ctx.globalAlpha = wetGround.has(key) ? .96 : .70;
      ctx.fillStyle = pattern(ctx,key,env.season); ctx.fill(path);
    }
    ctx.globalAlpha = 1;
    for (const [key,path] of scene.borders) {
      if (!world.manifest.assets[key]) continue;
      ctx.fillStyle=pattern(ctx,key,env.season); ctx.fill(path);
    }
  }
  function paintGround(ctx,scene,env) {
    if (!source.naturalWidth) return;
    ctx.save(); ctx.imageSmoothingEnabled = false;
    const paint = ORNIS.cartography?.paintSurface || paintTiles;
    paint(ctx,scene,env,landscape);
    const effect = (path,points,key) => {
      ctx.save(); ctx.clip(path);
      for (const p of points) draw(ctx,key,p.x,p.y,env);
      ctx.restore();
    };
    if (shedding(env)) effect(scene.water,scene.petals,"floating_petals");
    if (env.season === "autumn") {
      effect(scene.land,scene.leaves,"fallen_leaves");
      effect(scene.water,scene.floating,"floating_leaves");
    } else if (env.season === "spring" || env.season === "winter") {
      effect(scene.land,scene.leaves.filter((_,i)=>i%4===0),"fallen_leaves");
    }
    if (env.snow) {
      if (world.manifest.assets.ground_snow) {
        const thin=env.snowStage==="thin", thaw=env.snowStage==="thaw";
        const area=thin ? scene.thinSnow : thaw ? scene.thawSnow : scene.snow;
        ctx.save(); ctx.clip(area);
        ctx.fillStyle=thaw ? "#dce3e020" : thin ? "#dce3e032" : "#dce3e04c"; ctx.fill(area);
        const snowySeason={season:overlaySeason("ground_snow",env.season)};
        for (const p of scene.snowSpots) {
          if(thin && (p.drift<=.26 || p.scatter>.29)) continue;
          if(thaw && (p.drift<=1.13 || p.scatter>.17)) continue;
          draw(ctx,"ground_snow",p.x,p.y,snowySeason);
        }
        ctx.restore();
      }
      if (env.snowStage!=="thaw" && world.manifest.assets.shore_ice && (env.season === "winter" || (env.temperature !== null && env.temperature <= 0))) {
        ctx.fillStyle = pattern(ctx,"shore_ice",overlaySeason("shore_ice",env.season)); ctx.fill(scene.ice);
      }
    }
    ctx.restore();
  }
  function overlaySeason(key,season) {
    return world.manifest.assets[key].visibility?.[season] === "hidden" ? "winter" : season;
  }
  function paintProp(ctx,p,env) {
    if (!source.naturalWidth) return;
    const [ax,ay] = world.manifest.assets[p.key].anchor;
    const art = env.snow && world.manifest.assets.object_snow && snowBearing.has(p.key) ? snowyObject(p.key,env) : objectArt(p.key,env);
    const x = Math.round(p.x-ax), y = Math.round(p.y-ay);
    if (p.condition !== undefined && p.condition < .96) {
      ctx.save(); ctx.globalAlpha *= .4 + .6*p.condition;
      const scale = .65 + .35*p.condition;
      ctx.drawImage(art,p.x-ax*scale,p.y-ay*scale,art.width*scale,art.height*scale);ctx.restore();
    } else ctx.drawImage(art,x,y);
    if (!p.accessory) return;
    const [key,dx,dy] = p.accessory;
    if ((key === "blossom" && env.season !== "spring") || (key === "hanging_nest" && !["spring","summer"].includes(env.season))) return;
    draw(ctx,key,p.x+dx*art.width,p.y-dy*art.height,env);
  }
  const effects = new Set(["floating_petals","floating_leaves","fallen_leaves","ground_snow","object_snow","shore_ice"]);
  const floors = new Set(["short_grass","leaf_litter","needle_floor","bare_soil","paddy","stone_paving","gravel_bar","wet_mud","shallow_water","open_water","wood_edge","water_edge","paddy_bund"]);
  let previousStamps;
  function stampContext(scene,marks) {
    if (previousStamps?.scene===scene && previousStamps.marks===marks) return previousStamps;
    const manual = (marks || []).filter(m=>world.manifest.assets[m.key]), objects = [...scene.props,...manual];
    // Match the painter's Y order if two adjacent 16-pixel brushes overlap.
    const paintedFloors = manual.filter(m=>floors.has(m.key)).reverse().sort((a,b)=>b.y-a.y);
    previousStamps = {scene,marks,paintedFloors,trees:objects.filter(m=>deciduous.has(m.key)),
      snowObjects:objects.filter(m=>snowBearing.has(m.key))};
    return previousStamps;
  }
  function localPixel(mark,x,y,season) {
    const art = world.manifest.assets[mark.key], [ax,ay] = art.anchor;
    const [w,h] = art.size;
    const u = Math.floor(x-mark.x+ax), v = Math.floor(y-mark.y+ay);
    return u>=0 && u<w && v>=0 && v<h ? [u,v,w] : null;
  }
  const alphaCache = new Map();
  function upperSurface(mark,x,y,env) {
    const local = localPixel(mark,x,y,env.season);
    if (!local) return false;
    const id = [mark.key,env.season,env.bloomStage].join("/");
    if (!alphaCache.has(id)) {
      const base = objectArt(mark.key,env);
      alphaCache.set(id,base.getContext("2d").getImageData(0,0,base.width,base.height).data);
    }
    const [u,v,w] = local, i=(v*w+u)*4+3, pixels = alphaCache.get(id);
    return !!pixels[i] && (v<2 || !pixels[i-4*w] || !pixels[i-8*w]);
  }
  function stampAllowed(key,x,y,env,layer) {
    const p = layer.scene.at(x,y);
    if (!p) return false;
    const painted = layer.paintedFloors.find(m=>localPixel(m,x,y,env.season));
    const floor = painted?.key || p.floor, wet = wetGround.has(floor);
    const nearTree = (radius,cherryOnly=false) => layer.trees.some(t=>
      (!cherryOnly || t.key==="cherry_tree") && (t.x-x)**2+(t.y-y)**2 < radius**2);
    switch (key) {
      case "floating_petals": return shedding(env) && wet && nearTree(45,true);
      case "floating_leaves": return env.season==="autumn" && wet && nearTree(45);
      case "fallen_leaves": return env.season!=="summer" && !wet && floor!=="water_edge" && nearTree(36);
      case "ground_snow": return env.snow && !wet && floor!=="water_edge";
      case "shore_ice": return env.snow && env.snowStage!=="thaw" && (env.season==="winter" || (env.temperature!=null && env.temperature<=0))
        && floor==="shallow_water" && !p.stream && p.habitat!=="riverbank";
      case "object_snow": return env.snow && layer.snowObjects.some(o=>upperSurface(o,x,y,env));
      default: return true;
    }
  }
  function stampClip(key,x,y,env,scene,marks,testOnly) {
    const layer=stampContext(scene,marks), art=world.manifest.assets[key];
    const [ax,ay]=art.anchor, [,,w,h]=art.frames[env.season], path=new Path2D();
    const left=Math.round(x-ax), top=Math.round(y-ay);
    // Scan only the brush footprint, including shoreline pixels within one cell.
    for (let v=0;v<h;v++) {
      let start=-1;
      for (let u=0;u<=w;u++) {
        const allowed=u<w && stampAllowed(key,left+u+.5,top+v+.5,env,layer);
        if (allowed) {
          if (testOnly) return true;
          if (start<0) start=u;
        } else if (start>=0) {
          path.rect(left+start,top+v,u-start,1); start=-1;
        }
      }
    }
    return testOnly ? false : path;
  }
  function canStamp(key,x,y,env,scene,marks) {
    if (!scene || !env || !source.naturalWidth || !world.manifest.assets[key]) return false;
    return !effects.has(key) || stampClip(key,x,y,env,scene,marks,true);
  }
  function paintStamp(ctx,key,x,y,env,scene,marks) {
    if (!source.naturalWidth || !scene) return;
    if (!effects.has(key)) {
      paintProp(ctx,{key,x,y},env);
      return;
    }
    const season = ["ground_snow","shore_ice","object_snow"].includes(key) ? overlaySeason(key,env.season) : env.season;
    ctx.save();
    ctx.clip(stampClip(key,x,y,env,scene,marks,false));
    draw(ctx,key,x,y,{season});
    ctx.restore();
  }
  function stampProp(mark,env,scene,marks) {
    if (mark.key!=="object_snow") return {...mark,manual:true};
    if (!env.snow || !source.naturalWidth) return null;
    const {key,x,y}=mark, [ax,ay]=world.manifest.assets[key].anchor, [,,w,h]=world.manifest.assets[key].frames[env.season];
    const image=document.createElement("canvas"); image.width=w; image.height=h;
    const g=image.getContext("2d"); g.translate(ax-x,ay-y);
    paintStamp(g,key,x,y,env,scene,marks);
    const parent=stampContext(scene,marks).snowObjects.filter(o=>localPixel(o,x,y,env.season)).sort((a,b)=>b.y-a.y)[0];
    return {key,x,y:(parent?.y ?? y)+.1,left:x-ax,top:y-ay,image,manual:true};
  }
  // Seasonal ground texture for code-drawn features (the central basin). Null until the atlas
  // has loaded, so an empty tile is never cached.
  function texture(ctx,key,season) {
    return source.naturalWidth && world.manifest.assets[key] ? pattern(ctx,key,season) : null;
  }
  return Object.freeze({ready,makeScene,paintGround,paintProp,draw,paintStamp,canStamp,stampProp,texture,landscape});
})();
