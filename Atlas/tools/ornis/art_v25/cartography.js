/* The illustrations span the entire map. The simulation grid is used only
   for habitat masks and hit testing. Keep authored stamps on their own layer. */
ORNIS.cartography = (() => {
  "use strict";
  const base = ORNIS.cartography;
  const W = 1000, H = 720;
  let cache;
  function layer(w=W,h=H) {
    const c = document.createElement("canvas");
    c.width=w; c.height=h;
    return c.getContext("2d");
  }
  function quarter(g, image, season, crop, dest) {
    const [x,y,w,h] = crop;
    const ox = season%2 * image.naturalWidth/2, oy = (season>>1) * image.naturalHeight/2;
    g.drawImage(image,ox+x,oy+y,w,h,...dest);
  }
  // Trace the same variable-width course used by the cell masks at native
  // resolution. The shallow edge extends a little beyond the deeper water.
  function paintStream(g,{points,channel},season) {
    g.save();
    // Restrict vector detail to the reach connected to the map's water mask.
    const mask=new Path2D();
    for (const p of channel) mask.rect(p.x-9,p.y-9,18,18);
    g.clip(mask);
    let bed;
    for (const [inset,ink] of [[-3,"#c8d2ab60"],[0,"#85c4bc"],[2,"#60aeb1"],
        [5,"#4397a8"],[9,"#34899f"]]) {
      const shape=new Path2D();
      for (const {x,y,width} of points) {
        const r=width-inset;
        shape.moveTo(x+r,y);
        shape.arc(x,y,r,0,2*Math.PI);
      }
      g.fillStyle=ink;
      g.fill(shape);
      if (inset===0) bed=shape;
    }
    g.clip(bed);
    g.globalAlpha=.38;
    g.fillStyle=OrnisTerrain.texture(g,"open_water",season);
    g.fillRect(0,0,W,H);
    // Short, scattered streaks of light follow the local current.
    g.globalAlpha=1;
    g.lineCap="round";
    for (let i=3;i<points.length-2;i+=3) {
      const p=points[i], q=points[i+1];
      const a=Math.atan2(q.y-p.y,q.x-p.x), offset=Math.sin(i*5.29)*p.width*.74;
      g.save();
      g.translate(p.x,p.y);g.rotate(a);
      g.beginPath();g.moveTo(-2,offset);g.lineTo(2+3*Math.cos(i*4.76),offset);
      g.strokeStyle=i%2 ? "#c0f5eb70" : "#bae5e339";g.lineWidth=1.2;
      g.stroke();g.restore();
    }
    g.restore();
  }
  function surface(scene,season,art) {
    const paper = layer(), tone=layer(W/4,H/4), fields=layer(W/4,H/4);
    const crop = [6,6,756,500], dest = [0,0,W,H];
    quarter(paper,art.ground,season,crop,dest);
    // Combine both kinds of cropland before tinting so even a translucent
    // edge cannot reveal the old rectangular division into paddies and bunds.
    const colors = {
      needle_floor:"#144f60a0", leaf_litter:season===2?"#a4402873":"#2359506b",
      bare_soil:season===3?"#b2997fa6":"#cc9663b8", stone_paving:"#827879d8",
      gravel_bar:"#e7d4adc9", wet_mud:"#897853ab", water_edge:"#8eb7a6d8",
      shallow_water:"#5dabb0ed", open_water:"#277d93f0",
    };
    for(let y=8;y<H;y+=8) for(let x=8;x<W;x+=8) {
      const p=scene.at(x,y);
      if (!p) continue;
      const i=x/4-1, j=y/4-1;
      if (p.floor==="paddy" || p.floor==="paddy_bund") {
        fields.fillRect(i,j,2,2);
        continue;
      }
      const ink = colors[p.floor] || (p.habitat==="neutral"?"#fff6de52":"");
      if(ink) { tone.fillStyle=ink; tone.fillRect(i,j,2,2); }
    }
    paper.filter="blur(3px)";
    paper.drawImage(tone.canvas,...dest);
    paper.filter="none";
    if (scene.ground.has("paddy") || scene.borders.has("paddy_bund")) {
      const rice=layer();
      rice.filter="blur(5px)";
      rice.drawImage(fields.canvas,...dest);
      rice.filter="none";
      rice.globalCompositeOperation="source-in";
      quarter(rice,art.rice,season,crop,dest);
      paper.drawImage(rice.canvas,0,0);
    }
    // Break up large stretches of open water with the existing ripple art.
    paper.save();
    paper.clip(scene.water);
    paper.globalAlpha=.46;
    paper.fillStyle=OrnisTerrain.texture(paper,"open_water",["spring","summer","autumn","winter"][season]);
    paper.fillRect(...dest);
    paper.restore();
    if (scene.stream) paintStream(paper,scene.stream,["spring","summer","autumn","winter"][season]);
    return paper.canvas;
  }
  function paintSurface(g,scene,env,art) {
    if(!art.ground.naturalWidth || !art.rice.naturalWidth) return;
    const season=env.seasonIndex;
    if (cache?.scene!==scene || cache.season!==season)
      cache={scene,season,paper:surface(scene,season,art)};
    g.drawImage(cache.paper,0,0);
  }
  function ground(g,scene,cells,env,owners,hover) {
    g.save();
    if (hover>=0) {
      const path=new Path2D();
      for (let i=0;i<cells.length;i++) if(owners[i]===hover && !scene.at(cells[i].x,cells[i].y).stream)
        path.rect(cells[i].x-4,cells[i].y-4,8,8);
      g.fillStyle="#fffde846"; g.fill(path);
    }
    for(const {key,x,y,condition=1} of scene.props) {
      const asset=ORNIS.worldArt.manifest.assets[key];
      let [w,h]=asset.size;
      if (key in ORNIS.worldArt.manifest.treeVariants) {
        const [left,top,right,bottom]=asset.bounds[env.season];
        w=right-left; h=bottom-top;
      }
      if(h<20) continue;
      g.save(); g.translate(x,y); g.transform(1,0,.58,.43,0,0);
      g.fillStyle="rgba(19,53,47,"+(.25*condition)+")";
      g.beginPath(); g.ellipse(0,h*.33,w*.42,h*.48,0,0,2*Math.PI); g.fill();
      g.restore();
    }
    g.restore();
  }
  // Use the original low stone rim and water from the shared map renderer.
  const {coast,grass,paths,label}=base;
  return Object.freeze({coast,grass,paths,label,paintSurface,ground});
})();
