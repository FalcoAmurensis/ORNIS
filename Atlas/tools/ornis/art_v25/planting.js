// Local planting rules for the simulated 2.5 landscape. They operate on
// the unchanging terrain grid, independently of weather or animation time.
ORNIS.planting = ({at, props, seed, step, hash, blocked, marks}) => {
  const assets = ORNIS.worldArt.manifest.assets;
  const painted = new Map(), trees = [];
  const position = (x,y) => x*4096+y;
  // Match the painter's order and 16px footprints, including unsaved edits.
  for (const mark of [...marks].sort((a,b)=>a.y-b.y)) {
    const item = assets[mark.key];
    if (!item) continue;
    if (mark.key.endsWith("_tree")) trees.push(mark);
    if (item.category !== "바닥" && !["paddy_bund","water_edge"].includes(mark.key)) continue;
    const [ax,ay]=item.anchor, [w,h]=item.size;
    const left=mark.x-ax, top=mark.y-ay;
    for (let y=Math.ceil(top/step)*step;y<top+h;y+=step)
      for (let x=Math.ceil(left/step)*step;x<left+w;x+=step)
        painted.set(position(x,y),mark.key);
  }
  const water = new Set(["shallow_water","open_water"]);
  const soil = new Set(["short_grass","leaf_litter","needle_floor","bare_soil","gravel_bar"]);
  const floorAt = (x,y)=>painted.get(position(x,y)) ?? at(x,y)?.floor;
  const proximity = (a,b)=>(a.x-b.x)**2+(a.y-b.y)**2;
  function candidates(p,floor,near) {
    const bank = near.water;
    const edge = floor==="short_grass" || near.meadow;
    const orchard = ["fruit","persimmon"];
    if (floor==="gravel_bar" && p.habitat!=="riverbank") return [];
    switch(p.habitat) {
      case "riverbank": case "pond": case "reedbed":
        return bank ? ["willow"] : [];
      case "pine":
        return edge ? ["red_pine","juniper","conifer"] : ["fir","larch","conifer","red_pine"];
      case "broadleaf":
        return edge ? ["maple","birch","broadleaf","zelkova"] :
          ["broadleaf","evergreen","birch","zelkova","maple","camellia"];
      case "grove":
        if (bank) return ["willow","cherry"];
        if (near.farm) return [...orchard,"cherry"];
        return edge ? ["cherry","magnolia","persimmon","fruit","maple","camellia"] :
          ["zelkova","broadleaf","birch","maple","cherry","evergreen"];
      case "village":
        if (near.farm) return [...orchard,"zelkova"];
        if (near.paving) return ["ginkgo","magnolia","juniper","zelkova"];
        return [...orchard,"magnolia","camellia","ginkgo","cherry"];
      case "stone": return floor==="short_grass" ? ["ginkgo","zelkova","juniper"] : [];
      case "understory": return ["camellia","maple","evergreen"];
      case "meadow": return near.wood || near.farm ? ["fruit","persimmon","zelkova"] : [];
      default: return [];
    }
  }
  return (x,y,requested="",shore=false) => {
    const p = at(x,y);
    const floor = floorAt(x,y);
    if (!p || !soil.has(floor)) return {reason:"마른 흙이나 풀밭에 심어 주세요."};
    const near = {};
    let wetRoots=0;
    for(let dy=-40;dy<=40;dy+=step) for(let dx=-40;dx<=40;dx+=step) {
      const distance=dx*dx+dy*dy;
      if(!distance || distance>40**2) continue;
      const f=floorAt(x+dx,y+dy);
      if (water.has(f)) {
        near.water=true;
        if(distance<=2*step**2) wetRoots++;
      }
      if (distance>24**2) continue;
      if (f==="paddy" || f==="paddy_bund") near.farm=true;
      if (f==="stone_paving") near.paving=true;
      if (f==="short_grass") near.meadow=true;
      if (f==="leaf_litter" || f==="needle_floor") near.wood=true;
    }
    if (wetRoots>=4) return {reason:"뿌리가 잠기지 않는 땅을 골라 주세요."};
    const keys=candidates(p,floor,near).map(name=>name+"_tree");
    const habitat=ORNIS.habitats.types[p.habitat]?.label || "미점유 영역";
    if (!keys.length) return {reason:habitat+" · 이 자리는 비워 둡니다."};
    const nearby=[...props,...trees].filter(t=>t.key.endsWith("_tree") && proximity(t,p)<164**2);
    const choices=[];
    for (const [i,key] of keys.entries()) {
      if (blocked(p,assets[key])) continue;
      // Avoid neighbouring clones, but keep a given location reproducible.
      let score=hash(x+53*i,y-17*i,seed^0x2b7f);
      for(const t of nearby) if(t.key===key) score-=2-proximity(t,p)/164**2;
      if (shore && p.habitat==="grove" && key==="cherry_tree") score+=1;
      choices.push({key,score});
    }
    choices.sort((a,b)=>b.score-a.score);
    if (!choices.length) return {reason:"길과 물그릇, 지도 가장자리를 피해 주세요."};
    const best=choices[0].key;
    if (requested && !choices.some(c=>c.key===requested))
      return {reason:habitat+" · 이 자리에는 "+assets[best].label+" 추천"};
    const key=requested || best;
    return {key,reason:habitat+" · "+assets[key].label};
  };
};
