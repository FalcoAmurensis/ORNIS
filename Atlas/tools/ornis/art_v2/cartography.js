/* V2 · The spring. Native-pixel illustration on the existing observation grid.
   Keep all marks deterministic in map space. Only the basin is cached by season. */
ORNIS.cartography = (() => {
  "use strict";
  const PI = Math.PI, TAU = 2 * PI;
  const grass = env => ["#b1d77d","#83be76","#d8b468","#aabfc0"][env.seasonIndex];
  const ink = "#243c43";
  function roll(x, y, salt=73) {
    let n = Math.imul(x, 49393273) ^ Math.imul(y, 198491317) ^ Math.imul(salt, 6542989);
    n = Math.imul(n ^ (n >>> 15), 2246822519);
    return ((n ^ (n >>> 13)) >>> 0) / 4294967296;
  }
  function mark(g, color, x, y, w=1, h=1) {
    g.fillStyle=color;
    g.fillRect(Math.round(x),Math.round(y),Math.round(w),Math.round(h));
  }
  function oval(g, c, x, y, rx, ry) {
    for(let j=-ry;j<=ry;j++){
      const d=Math.round(rx*Math.sqrt(1-(j/(ry+.35))**2));
      mark(g,c,x-d,y+j,2*d+1);
    }
  }
  function coast(g,island,env) {
    g.save();
    g.lineJoin="round";
    g.translate(0,18);
    g.shadowBlur=20; g.shadowColor="#0002"; g.shadowOffsetY=5;
    g.fillStyle="#553941"; g.fill(island);
    g.shadowBlur=0; g.shadowColor="transparent";
    g.clip(island);
    // The cut bank is drawn below the island. Its strata follow the actual shore.
    for(let x=0;x<g.canvas.width;) {
      const w=3+Math.floor(roll(x,13)*13);
      mark(g,["#915349","#ab674f","#975340","#77454a","#a36049"][Math.floor(roll(x,92)*5)],x,0,w,g.canvas.height);
      mark(g,"#f1975975",x,0,1,g.canvas.height);
      x+=w;
    }
    for (const [height,width,color] of [[0,4,"#47303d"],[-7,3,"#f0ac66aa"],[-12,6,"#673e40"],[-16,8,"#334839"],[-18,6,"#639248"]]) {
      g.save(); g.translate(0,height); g.lineWidth=width;
      g.strokeStyle=env.season==="winter" && height===-18 ? "#738b9b":color;
      g.stroke(island); g.restore();
    }
    g.restore();
    g.strokeStyle=ink; g.lineWidth=4; g.stroke(island);
  }
  function flowers(g,x,y,env,v) {
    const petal=env.season==="autumn"?"#ff9b36":v>.55?"#fff8d1":v>.21?"#ffc933":"#ff9989";
    for (let k=0;k<3;k++) {
      const px=x+Math.round(roll(x,y,11+k)*10)-5, py=y+Math.round(roll(x,y,21+k)*6)-3;
      mark(g,"#3b7357",px,py,1,4);
      mark(g,"#558346",px-2,py+2,2);
      mark(g,"#2b7455",px+1,py+1,2);
      mark(g,petal,px-1,py-1,3,2);
      mark(g,petal,px,py-2,1,4);
      mark(g,"#f49437",px,py);
    }
  }
  function ground(g,scene,cells,env,owners,hover) {
    g.save();
    const winter=env.season==="winter", fall=env.season==="autumn";
    const neutral=ORNIS.manifest.species.length;
    // Patches of clustered lights and shade break the tile rhythm.
    for (let i=0;i<cells.length;i++) {
      const {x,y,n}=cells[i], p=scene.at(x,y), v=roll(x,y), o=owners[i];
      if (hover===o) mark(g,"#fff9dc4a",x-4,y-4,8,8);
      if(!p||p.wet) continue;
      if (o===neutral) mark(g,winter?"#f1eadf48":"#fae4ae56",x-4,y-4,8,8);
      const light=n + .4*Math.sin(.064*x+.11*y);
      if (light>.41 || light<-.48) {
        mark(g,light>0?"#fff69e23":"#1349641e",x-4,y-4,8,8);
      }
      if (!["leaf_litter","short_grass","needle_floor"].includes(p.floor)) continue;
      if (v<.075 && !winter && !env.snow && p.floor==="short_grass") {
        flowers(g,x,y,env,roll(x,y,29));
      } else if (v>.73) {
        const a=x+Math.round(roll(y,x)*5)-3, b=y+Math.round(roll(x,y,123)*5)-3;
        const c=winter?"#72979d":fall?"#995538":"#3e7952";
        mark(g,c+"85",a,b,3); mark(g,c+"99",a-1,b-1,1,2);
        mark(g,c+"85",a+2,b-2,1,2); mark(g,c+"80",a+3,b-3);
        mark(g,"#ffffcc9c",a-1,b-2); mark(g,"#fffcd4b3",a+2,b-3);
      }
    }
    // Cast light from the upper left, keeping prop contacts fixed to the shared grid.
    for(const {key,x,y,condition=1} of scene.props) {
      const [w,h]=ORNIS.worldArt.manifest.assets[key].size;
      if(h<20) continue;
      g.save(); g.translate(x,y); g.transform(1,0,.58,.43,0,0);
      g.fillStyle="rgba(25,54,63,"+(.17*condition)+")";
      g.beginPath(); g.ellipse(0,h*.33,w*.41,h*.45,0,0,TAU); g.fill();
      g.restore();
    }
    g.restore();
  }
  function boardwalk(g,p,c,q,scene) {
    // Orient each plank to the local path tangent. Extend to the first
    // dry sample on either bank so the two ends sit on solid ground.
    const steps=Math.ceil(Math.hypot(q[0]-p[0],q[1]-p[1])/5);
    const samples=Array.from({length:steps+1},(_,i)=>{
      const t=i/steps, a=1-t;
      const xy=p.map((v,j)=>a*a*v+2*a*t*c[j]+t*t*q[j]);
      const d=p.map((v,j)=>a*(c[j]-v)+t*(q[j]-c[j]));
      const site=scene.at(...xy);
      return {xy,angle:Math.atan2(d[1],d[0]),water:site?.wet||site?.floor==="water_edge"};
    });
    samples.forEach(({xy,angle,water},i)=>{
      if(!water && !samples[i-1]?.water && !samples[i+1]?.water) return;
      g.save(); g.translate(...xy); g.rotate(angle);
      mark(g,"#1e405479",-2,-6,7,20);
      mark(g,"#603d36",-3,-9,7,19);
      mark(g,i%2?"#d59155":"#eda76d",-2,-8,5,16);
      mark(g,"#ffe09a",-2,-8,1,16);
      for(const side of [-1,1]) {
        mark(g,"#583c36",0,side*6);
        if(i%4===0) {
          mark(g,"#593743",-2,side*9-2,5,5);
          mark(g,"#f4c183",-1,side*9-1,3,2);
        }
      }
      g.restore();
    });
  }
  function paths(g,roads,scene) {
    g.save();
    // The current path is the exact boundary between owners.
    g.strokeStyle="#29443fb5"; g.lineWidth=3; g.stroke();
    g.setLineDash([5,3]); g.strokeStyle="#fffde2"; g.lineWidth=1.8; g.stroke(); g.setLineDash([]);
    g.lineCap="round";
    for (const [p,c,q] of roads) {
      g.beginPath(); g.moveTo(...p); g.quadraticCurveTo(...c,...q);
      for (const [width,color] of [[13,"#975f372b"],[10,"#dbac72bc"],[8,"#ffe0a6d4"]]) {
        g.lineWidth=width; g.strokeStyle=color; g.stroke();
      }
      for(let k=0;k<80;k++) {
        const t=k/80, a=1-t;
        const pt=j=>a*a*p[j]+2*a*t*c[j]+t*t*q[j]+(roll(k,p[j],j)-.5)*11;
        const x=pt(0),y=pt(1);
        mark(g,k%3?"#b1704b7d":"#fff3c2",x,y,k%4?2:4);
      }
      boardwalk(g,p,c,q,scene);
    }
    g.restore();
  }

  // Glazed tiles and a warm limestone cap. The inside rim is at (114,84)
  // and feet land at (123,93), measured from the raised ellipse at y = -7.
  function stone(g,env) {
    oval(g,"#24313f38",5,11,139,104);
    oval(g,"#22373662",2,8,136,103);
    oval(g,"#26383e",0,6,134,102);
    oval(g,"#865446",0,4,133,102);
    oval(g,"#f3ae56",0,2,133,101);
    oval(g,"#204558",0,0,133,101);
    for(let i=0;i<41;i++) {
      const a=PI*i/40;
      const x=Math.round(132*Math.cos(a)),y=Math.round(101*Math.sin(a));
      mark(g,"#123b4c",x,y-6,2,7);
      mark(g,"#58a5a0",x-1,y-6,1,6);
    }
    oval(g,ink,0,-7,134,102);
    oval(g,"#b67950",0,-7,132,101);
    oval(g,"#ffdc8a",0,-8,131,100);
    oval(g,"#fff1c1",0,-8,129,99);
    const blocks = ["#f7da9f","#f7d299","#efc990","#ffe4ac","#f6d096"];
    for(let y=-98;y<=98;y++) for(let x=-129;x<=129;x++) {
      const d=Math.hypot(x/129,y/98);
      if(d>1 || d<.84) continue;
      const t=(Math.atan2(y/98,x/129)/TAU+1.5)*32+.5;
      const r=roll(x,y);
      let c=blocks[Math.floor(t)%5];
      if(t%1<.055) c="#975e47";
      else if(t%1<.115 || d>.985 || r<.025) c="#fff2c4";
      else if(r>.948) c="#d69e6a";
      if(env.snow) {
        const amount=({thin:.37,deep:.84,thaw:.2})[env.snowStage]||.4;
        if(.52+.18*Math.sin(t*1.64)+.18*Math.cos(x/5+y/4)+.24*(r-.5)<amount) c=r<.8?"#fffbf2":"#d4edf3";
      }
      mark(g,c,x,y-8);
    }
    // Four compass inlays.
    for(let k=0;k<4;k++) {
      const x=122*Math.round(Math.cos(k*PI/2)), y=92*Math.round(Math.sin(k*PI/2))-8;
      for(let j=-5;j<=5;j++) {
        const w=5-Math.abs(j);
        mark(g,"#6f4f3e",x-w,y+j,w*2+1);
        if(w>0) mark(g,j<0?"#196975":"#389196",x-w+1,y+j,w*2-1);
      }
      mark(g,"#fff8cb",x-1,y-1,2,2);
    }
    oval(g,"#ae7050",0,-7,116,86);
    oval(g,"#70544c",0,-7,115,85);
    oval(g,"#203e47",0,-6,113,83);
  }
  function pad(g,x,y,r,flower,env) {
    const fall=env.season==="autumn";
    oval(g,"#154d62a8",x+1,y+3,r+1,Math.floor(.56*r));
    oval(g,"#195f56",x,y+1,r,Math.floor(.55*r));
    oval(g,fall?"#cab441":"#5ba94e",x,y-1,r,Math.floor(.55*r));
    oval(g,fall?"#ffd568":"#9ed85f",x-1,y-2,r-2,Math.floor(.42*r));
    mark(g,"#357c62",x,y-1,r+1);
    mark(g,"#357c62",x+3,y-2,r-2);
    mark(g,"#ffef9f",x-r+3,y-3,r-3);
    if (!flower || fall) return;
    for(const [dx,dy] of [[-5,-3],[4,-3],[0,-6],[-2,-4],[2,-4]]) {
      oval(g,"#b94c71",x+dx,y+dy,3,2);
      oval(g,"#ffb0b6",x+dx,y+dy-2,2,3);
      mark(g,"#fff5e3",x+dx-1,y+dy-4,2,3);
    }
    oval(g,"#fff6cf",x,y-4,5,2); mark(g,"#ed9c3a",x-2,y-5,5,2);
  }
  function water(g,env) {
    const winter=env.season==="winter";
    const colors=winter?["#356881","#4a8ba5","#68b0c1","#8dcbd4","#afe0e1","#ceecdf"]:
      ["#18576b","#1e8090","#31a7ae","#4fc7c0","#78ded0","#aaead0"];
    for(let y=-79;y<=79;y++) {
      const w=Math.floor(111*Math.sqrt(1-(y/79)**2));
      for(let x=-w;x<=w;x++) {
        const a=y+79*Math.sqrt(1-(x/111)**2);
        const d=Math.hypot((x+17)/123,(y-23)/98);
        const band=.09*Math.sin(y*.51+Math.cos(x*.18))+.08*roll(x>>2,y);
        const index=(a<3 || w-Math.abs(x)<1)?0:a<10?1:Math.max(2,Math.min(5,5-Math.floor((d+band)*3.65)));
        mark(g,colors[index],x,y-3);
      }
    }
    for (let i=0;i<135;i++) {
      const a=roll(i,32)*TAU, r=Math.sqrt(roll(i,46));
      const x=Math.cos(a)*98*r,y=Math.sin(a)*70*r-4;
      mark(g,i%3?"#ceffe370":"#07577144",x,y,2+roll(i,37)*8);
      if(i%10===0) {
        mark(g,"#fffde2",x+2,y-1,1,3);
        mark(g,"#fffde2",x,y,5);
      }
    }
    for(const [x,y,rx] of [[22,-21,13],[-31,17,17],[72,9,10],[-54,-28,8]]) {
      for(let j=0;j<80;j++) {
        const a=TAU*j/80;
        if(Math.abs(Math.sin(a))>.41 && (j<22 || j>29)) mark(g,"#e6fff6ac",x+rx*Math.cos(a),y+rx*.36*Math.sin(a),2);
      }
    }
    if(!winter) {
      for(const p of [[-85,4,7,false],[-68,22,12,true],[-49,30,7,false],[-78,33,5,false],[73,-24,10,true],[56,-18,6,false],[86,-16,6,false]]) pad(g,...p,env);
    } else {
      for (const [x,y,w] of [[-84,-22,14],[-76,-27,20],[64,30,18],[78,23,11]]) {
        mark(g,"#d0f2ee",x,y,w,3); mark(g,"#fffefa",x+2,y-2,w-5,2);
      }
    }
  }
  const poolCache=new Map();
  function basin(g,x,y,env) {
    const id=env.season+"/"+env.snowStage;
    if (!poolCache.has(id)) {
      const tile=document.createElement("canvas"); tile.width=300; tile.height=240;
      const c=tile.getContext("2d"); c.translate(150,116);
      stone(c,env); water(c,env);
      poolCache.set(id,tile);
    }
    g.drawImage(poolCache.get(id),x-150,y-116);
  }
  function label(g,x,y,b,active) {
    g.save(); g.translate(Math.round(x),Math.round(y));
    g.font="bold 15px 'Malgun Gothic',sans-serif";
    const w=Math.ceil(g.measureText(b.ko).width/2)*2+36;
    g.fillStyle="#25262f55"; g.beginPath(); g.roundRect(-w/2+1,-11,w,28,14); g.fill();
    g.fillStyle=active?"#223443":"#fffdf1"; g.strokeStyle=ink; g.lineWidth=1.6;
    g.beginPath(); g.roundRect(-w/2,-14,w,28,14); g.fill(); g.stroke();
    oval(g,b.color,-w/2+13,0,5,5);
    g.fillStyle=active?"#fffdf1":"#1d2e34"; g.textAlign="center"; g.textBaseline="middle";
    g.fillText(b.ko,7,1); g.restore();
    return w;
  }
  return Object.freeze({grass,coast,ground,paths,basin,label});
})();
