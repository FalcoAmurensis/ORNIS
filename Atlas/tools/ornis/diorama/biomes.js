/* Microrelief, alluvial banks and low ground cover. Generated once per world
   in the same horizontal model space as the trees, paths and water. */
window.DioramaBiomes=(()=>{
  "use strict";
  const {hash}=AtlasEnvironment;
  const {blend,color,clamp}=DioramaRaster;
  const shadow=color("#173f43"),sun=color("#fff3a9"),gravel=color("#b89d74");
  function smooth(t) {
    t=clamp(t);
    return t*t*(3-2*t);
  }
  function watercourse(scene,point) {
    const line=(scene.stream?.points||[]).map(p=>point(p.x,p.y));
    if(line.length<2) return {line:[],bed:()=>0};
    if(line[0][1]>line.at(-1)[1]) line.reverse();
    const dx=line.at(-1)[0]-line[0][0],dy=line.at(-1)[1]-line[0][1];
    const length=Math.hypot(dx,dy)||1;
    // Two short drops between quiet reaches of the existing Atlas stream.
    function bed(x,y,bank=0) {
      const up=-(x*dx+y*dy)/length+bank*(.34*Math.sin(.033*x)+.31*Math.cos(.045*y));
      const width=6+bank*1.5;
      return 12*smooth(.5+(up-137)/width)+17*smooth(.5+(up-255)/width)+4*smooth(up/295);
    }
    return {line,bed};
  }
  function distance(field,stride) {
    const d=new Uint8Array(field.length);
    for(let i=0;i<d.length;i++) d[i]=field[i]?0:48;
    for(let i=stride;i<d.length;i++) d[i]=Math.min(d[i],d[i-1]+1,d[i-stride]+1);
    for(let i=d.length-stride-1;i>=0;i--) d[i]=Math.min(d[i],d[i+1]+1,d[i+stride]+1);
    return d;
  }
  function relief({extent,stride,heights,inks,mask,wet,path,seed,env,course,props,point,index}) {
    const d=distance(wet,stride),road=distance(path,stride);
    const terraces=[[105,-276,178,90,74],[-184,-235,120,104,50],[300,-34,100,166,44],
      [-291,123,86,104,27],[168,255,132,81,24]].map(([x,y,w,h,z],i)=>
        [x+40*(hash(i,61,seed)-.5),y+40*(hash(i,62,seed)-.5),w,h,z]);
    for(let i=0;i<d.length;i++) {
      if(!mask[i]) continue;
      const x=i%stride-extent,y=Math.floor(i/stride)-extent;
      const r=Math.sqrt(x*x+y*y);
      if(r<120) continue;
      const t=hash(x>>2,y>>1,seed);
      const valley=course.bed(x,y,d[i])*smooth((r-120)/61);
      if(wet[i]) {
        heights[i]=1+valley;
        if(!wet[i+stride] || !wet[i+1]) inks[i]=blend(inks[i],0xffd2f9e5,t*.82);
        if(!wet[i-stride] || !wet[i-1]) inks[i]=blend(inks[i],shadow,.46);
      } else {
        const u=x+10*Math.sin(y*.047)+5*Math.cos(.064*x+.053*y);
        const v=y+8*Math.sin(x*.062)+3*Math.sin(.128*x-.036*y);
        let height=0;
        for(const [px,py,w,h,z] of terraces) {
          const k=1-((u-px)/w)**2-((v-py)/h)**2;
          if(k>0) height=Math.max(height,z*(k*.47+.27*smooth((k-.21)/.055)+.26*smooth((k-.64)/.045)));
        }
        const ridge=height*smooth((r-148)/71)*(.16+.84*smooth(road[i]/44));
        const rim=smooth((394-r)/57);
        heights[i]=1.65+valley+smooth((d[i]-2)/39)*(heights[i]-1.65+ridge*rim);
        if (d[i]<5+t*3) inks[i]=blend(inks[i],gravel,.55);
        if (d[i]<=2) inks[i]=blend(inks[i],shadow,.23);
      }
      if(path[i] && !wet[i]) heights[i]-=.58;
    }
    // Small shelves support the original footprints on steep ground. Blend
    // their edges into the slope and leave the stream and basin untouched.
    for(const p of props) {
      const log=p.key==="fallen_log";
      if(!log && !p.key.endsWith("_tree") && !["hollow_trunk","snag","fence_post","thorn_scrub"].includes(p.key)) continue;
      const [x,y]=point(p.x,p.y).map(Math.round);
      if(Math.abs(x)>extent-46 || Math.abs(y)>extent-46 || wet[index(x,y)]) continue;
      const h=heights[index(x,y)];
      const w=log?32:p.key==="fence_post"?24:19;
      for(let a=-w;a<=w;a++) for(let b=-19;b<=19;b++) {
        const i=index(x+a,y+b);
        if(!mask[i] || d[i]<4 || path[i] || (x+a)**2+(y+b)**2<130**2) continue;
        const r=Math.hypot((a-(log?6:0))/w,(b-(log?a*.3-2:0))/19);
        const f=smooth((1-r)/.56)*smooth((d[i]-4)/12);
        heights[i]+=(h-heights[i])*f;
      }
    }
    // Directional shading of the actual relief, plus crevice occlusion.
    for(let i=0;i<d.length;i++) {
      if(!mask[i] || wet[i]) continue;
      const x=i%stride-extent,y=Math.floor(i/stride)-extent;
      if (x*x+y*y<121*121) continue;
      const dx=heights[i+4]-heights[i-4],dy=heights[i+4*stride]-heights[i-4*stride];
      const slope=dx+.59*dy;
      const ao=Math.max(0,heights[i-4*stride-6]-heights[i]-2);
      const amount=clamp(slope*.047-.041*ao,-.42,.29);
      const t=hash(x>>2,y>>2,seed);
      // Exposed strata follow the slope of each ledge. Keep a grass lip,
      // then turn the steepest faces to warm stone, even in winter.
      if(dx*dx+dy*dy>90 && !path[i] && d[i]>3 && mask[i+4] && mask[i-4] && mask[i+stride*4] && mask[i-stride*4]) {
        const h=heights[i]+3*Math.sin(.16*x+.11*y)+1.5*t;
        const face=h%17<2?0xff554851:h%17<7?0xff605877:0xff77839a;
        const bare=smooth((Math.sqrt(dx*dx+dy*dy)-9)/9);
        inks[i]=blend(inks[i],face,.94*bare);
      } else if (slope>5 && t>.78 && !env.snow) inks[i]=blend(inks[i],gravel,.24);
      inks[i]=blend(inks[i],amount<0?shadow:sun,Math.abs(amount));
    }
    return d;
  }

  function detail({env,seed,geometry,index,zAt,path,wet,banks,inks,mask,clear,detail,ao}) {
    const winter=env.season==="winter",fresh=env.seasonIndex<2;
    const flowers=["#ff6856","#ffb824","#fffbdc","#ac8eed","#f48ba1"];
    const leaves=fresh?["#377449","#5b9838","#a4c842","#d3e76f"]:["#966034","#b08c48","#cfb052","#f9d37f"];
    const slate=["#918a77","#777e76","#a69c85","#cdc0a3"];
    let n=0;
    const rand=()=>hash(++n,1319,seed);
    const point=(x,y)=>geometry(x,y,zAt(x,y),1,false);
    // Consume the original sequence even for omitted decorations. The
    // surviving groups stay in place and leave no shadow when turned off.
    function scree(x,y,w,moss,visible) {
      const h=w*(.45+rand()*.62),ry=w*(.62+rand()*.34),ink=slate[Math.floor(rand()*4)];
      if(!visible) return;
      const g=point(x,y);
      ao(x,y,w);
      g.rock(0,0,h*.32,w,ry,h,ink);
      if (w>6 && (env.snow || moss)) {
        const cover=env.snow?"#eaf4eb":leaves[1];
        g.ball(-w*.23,0,h*.98,w*.71,w*.62,h*.28,cover);
        g.ball(w*.24,w*.32,h*.74,w*.46,w*.45,h*.29,cover);
      }
    }
    function tuft(x,y,h,bloom,visible) {
      const g=visible && point(x,y);
      if (visible) ao(x,y,h*.54);
      for(let l=0;l<4;l++) {
        const a=l*2.399,dx=Math.cos(a),dy=Math.sin(a);
        const w=h*(.28+rand()*.34),k=h*(.45+rand()*.65);
        if (!visible) continue;
        g.ball(dx*w*.6,dy*w*.6,k*.32,w*.59,w*.48,k*.54,leaves[l%3]);
        g.stick(dx*w*.5,dy*w*.5,k*.29,dx*w,dy*w,k,1.55,.45,leaves[l%3+1]);
      }
      if(!visible || !bloom || winter) return;
      const stem=h*1.26;
      g.stick(0,0,0,1,0,stem,1,.7,leaves[0]);
      g.ball(1,0,stem,3.7,3.4,3,bloom);
      g.dot(1,.94,stem+2.6,1.4,bloom==="#ffb824"?"#a65a27":"#fff68a");
    }

    // Break up the rock shelf with fractured boulders and groups of short
    // plants. All sites are inside the smaller of the two terrain profiles.
    for(let j=0;j<124;j++) {
      const a=rand()*Math.PI*2,r=j<70?321+rand()*33:144+rand()*180;
      const x=r*Math.cos(a),y=r*Math.sin(a);
      const i=index(x,y);
      if (path[i] || banks[i]<10) continue;
      const rock=j<70 && rand()<.6 || rand()<.14;
      const flower=flowers[Math.floor(rand()*flowers.length)];
      const offset=rand()*16;
      const keep=hash(j,2701,seed)<detail.groups;
      for(let k=0;k<13;k++) {
        const b=offset+k*2.4,w=Math.sqrt(k)*5.7;
        const u=Math.round(x+Math.cos(b)*w*1.34),v=Math.round(y+Math.sin(b)*w);
        const slot=index(u,v);
        if(u*u+v*v>361**2 || u*u+v*v<126**2 || path[slot] || banks[slot]<3) continue;
        const visible=keep && k<detail.tufts && !clear[slot];
        if(rock && k<4) scree(u,v,(j<70?13:9)-k*1.9+rand()*4,true,visible);
        else if(!env.snow || (inks[slot]&255)<190)
          tuft(u,v,4+rand()*(rock?9:6),!rock && rand()<.42?flower:null,visible);
      }
    }
    // Pebble shoals, reed pockets, tiny lights on the water and worn patches
    // of cobble. None of these surface details change any walkable cell.
    for(let y=-360;y<=360;y+=3) for(let x=-360;x<=360;x+=3) {
      const i=index(x,y);
      if(mask[i]!==3 || x*x+y*y>360**2) continue;
      const t=hash(x,y,seed),cluster=hash(x>>4,y>>4,seed);
      const visible=!clear[i] && hash(x+311,y-71,seed)<detail.bank;
      if (banks[i]>0 && banks[i]<10 && t<cluster*.41) {
        if(t<.027) tuft(x,y,9+cluster*8,null,visible);
        else scree(x,y,1.5+cluster*4,t<.08,visible);
      } else if(wet[i] && t<.024 && visible) {
        const g=point(x,y);
        g.ball(0,0,.48,4+t*140,1,.65,"#a6ede3");
        if(cluster>.59) g.dot(-6,0,1,1.3,"#d1ffeb");
      } else if(path[i] && t<.065*detail.bank && !wet[i]) {
        const g=point(x,y);
        g.rock(0,0,.6,2+cluster*3,1+cluster*2,1.32,cluster>.45?"#e3c590":"#af8152");
      }
    }
    const petals=env.season==="spring",autumn=env.season==="autumn";
    if(petals || autumn) for(let i=0;i<28*detail.bank;i++) {
      const angle=rand()*6.28,r=89+rand()*10;
      const g=point(Math.cos(angle)*r,Math.sin(angle)*r);
      g.ball(0,0,.6,petals?2:3.7,1.6,1.1,petals?"#ffdbd3":"#ffae43");
    }
  }
  return {watercourse,relief,detail};
})();
