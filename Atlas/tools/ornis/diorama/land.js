/* Logical Atlas -> model space. The (123,93) landing ring and the original
   wavy (435,299) coastline define two concentric rails. Map both monotonically,
   then rotate by 45 degrees. Neither the pitch nor the visible cut enters here. */
window.DioramaLand = (() => {
  "use strict";
  const {clamp,color,blend,light}=DioramaRaster;
  const TAU=Math.PI*2, R=360, landing=111, extent=440, stride=2*extent+1;
  const index=(x,y)=>(Math.round(y)+extent)*stride+Math.round(x)+extent;
  const noise=AtlasEnvironment.hash;
  function coordinates(radius) {
    // Tabulate the intersection of each ray from the perch centre with the
    // original boundary, accounting for the 7-unit offset between centres.
    const n=4096, coast=new Float32Array(n);
    for (let i=0;i<n;i++) {
      const a=i*TAU/n, dx=Math.cos(a)*123/435,dy=Math.sin(a)*93/299;
      let k=3.4;
      for (let j=0;j<4;j++) {
        const x=dx*k, y=dy*k-7/299;
        k*=radius(Math.atan2(y,x))/Math.hypot(x,y);
      }
      coast[i]=k;
    }
    const limit=(x,y)=>coast[(Math.round(Math.atan2(y,x)*n/TAU)+n)%n];
    function point(x,y) {
      const a=(x-500)/123, b=(y-348)/93, k=Math.hypot(a,b);
      const r=k<=1?landing*k:landing+(R-landing)*(k-1)/(limit(a,b)-1);
      const f=r/Math.max(k,1e-6)*Math.SQRT1_2;
      return [(a-b)*f,(a+b)*f];
    }
    function inverse(x,y,r,sampleRadius=r) {
      const a=(x+y)*Math.SQRT1_2,b=(y-x)*Math.SQRT1_2;
      const k=sampleRadius<=landing?sampleRadius/landing:1+(limit(a,b)-1)*(sampleRadius-landing)/(R-landing);
      const f=k/Math.max(r,1e-6);
      return [500+123*a*f,348+93*b*f];
    }
    return {point,inverse};
  }

  const pigments={
    short_grass:["#a7cb59","#8cbc51","#c5ac51","#b3b37c"],
    needle_floor:["#548f5b","#407959","#8e924c","#748360"],
    leaf_litter:["#78ac43","#649d4c","#c38339","#a28a5e"],
    wood_edge:["#92b846","#719a42","#c18e44","#98825c"],
    paddy:["#abc84c","#82b74e","#dfb750","#ab9c68"],
    paddy_bund:"#ac9054",bare_soil:"#ce9d61",stone_paving:"#a9a394",
    gravel_bar:"#d6b880",wet_mud:"#97845e",water_edge:"#a9c387",
    shallow_water:"#5bcfc1",open_water:"#238aa6",
  };
  const effects=["floating_petals","floating_leaves","fallen_leaves","ground_snow","object_snow","shore_ice"];
  const water=key=>key==="open_water" || key==="shallow_water";
  const swatches=(arr)=>arr.map(color);
  const stone=swatches(["#c2ab88","#d3ba92","#b09e84","#d4be9c","#b0a391","#cabb9e"]);
  const shadow=color("#193541"), sand=color("#f7cd81"), snow=color("#f7f6e1");
  // Presentation only. These settings never enter allocation, planting,
  // occupancy checks or the random stream used for the actual habitat props.
  const density={
    low:    {scatter:.14,groups:.32,tufts:6,bank:.26,tree:.87,grain:.31,verge:17,clearing:162},
    medium: {scatter:.42,groups:.63,tufts:9,bank:.57,tree:.94,grain:.62,verge:10,clearing:144},
    full:   {scatter:1,groups:1,tufts:13,bank:1,tree:1,grain:1,verge:0,clearing:0},
  };
  function prepare(frame,level="low") {
    const {seed,scene,env,radius,props,marks,footpaths}=frame;
    const detail=density[level];
    const {point,inverse}=coordinates(radius);
    const lighting=light(env), N=stride*stride;
    const heights=new Float32Array(N), inks=new Uint32Array(N), mask=new Uint8Array(N);
    const path=new Uint8Array(N), shade=new Uint8Array(N), wet=new Uint8Array(N);
    const clear=new Uint8Array(N);
    const bases={};
    for (const [key,p] of Object.entries(pigments)) bases[key]=color(Array.isArray(p)?p[env.seasonIndex]:p);
    const phase=noise(13,71,seed)*TAU;
    const stamps=new Map(), flakes=[];
    for (const m of [...marks].sort((a,b)=>a.y-b.y)) {
      if (Object.hasOwn(bases,m.key)) {
        const {anchor:[a,b],size:[w,h]}=ORNIS.worldArt.manifest.assets[m.key];
        for (let y=m.y-b;y<m.y-b+h;y++) for (let x=m.x-a;x<m.x-a+w;x++) stamps.set(y*1000+x,m.key);
      } else if (effects.includes(m.key) && OrnisTerrain.canStamp(m.key,m.x,m.y,env,scene,marks)) flakes.push(m);
    }
    function at(x,y) {
      const k=scene.at(x,y)?.floor;
      return (stamps.size && stamps.get(Math.floor(y)*1000+Math.floor(x))) || k || "short_grass";
    }
    function disk(field,x,y,rx,ry,value) {
      for(let j=Math.ceil(y-ry);j<=y+ry;j++) {
        const w=rx*Math.sqrt(Math.max(0,1-((j-y)/ry)**2));
        const lo=Math.max(-extent,Math.ceil(x-w)),hi=Math.min(extent,Math.floor(x+w));
        for(let i=index(lo,j),end=index(hi,j);i<=end;i++) if(field[i]<value) field[i]=value;
      }
    }
    // Sweep the original world quadratics, including the bends, before projecting.
    const roads=[];
    for (const [p,b,q] of footpaths) {
      const samples=[];
      for(let j=0;j<=180;j++) {
        const t=j/180,u=1-t;
        const xy=p.map((a,i)=>u*u*a+2*u*t*b[i]+t*t*q[i]);
        const [x,y]=point(...xy);
        const floor=at(...xy);
        samples.push({x,y,crossing:water(floor) || floor==="water_edge"});
        const w=6+Math.sin(t*24+phase)*1.1;
        if (detail.verge) disk(clear,x,y,w+detail.verge,w+detail.verge,1);
        disk(path,x,y,w+3,w+3,1);
        disk(path,x,y,w,w,2);
        disk(path,x,y,w-2,w-2,3);
      }
      roads.push(samples);
    }
    const zAt=(x,y)=>Math.abs(x)>extent||Math.abs(y)>extent ? 0 : heights[index(x,y)];
    // The two skins share all plantable ground. Extra material outside the
    // last logical cell is a visual apron, never an input to the simulator.
    for (let y=-extent;y<=extent;y++) for(let x=-extent;x<=extent;x++) {
      const r=Math.sqrt(x*x+y*y);
      if (r>433) continue;
      const i=index(x,y),a=Math.atan2(y,x);
      const fine=noise(x,y,seed),patch=noise(x>>2,y>>2,seed), fleck=noise(x>>1,y>>1,seed);
      const wave=.52*Math.sin(3*a+phase)+.31*Math.cos(5*a-phase)+.24*Math.sin(9*a+1)+.13*Math.sin(16*a+phase)+.10*Math.cos(27*a-.7);
      const shore=clamp(391+40*wave+1.8*(patch-.5),365,430);
      mask[i]=(r<=390?1:0)|(r<=shore?2:0);
      if (!mask[i]) continue;
      if (r<detail.clearing) clear[i]=1;
      let base,z;
      if (r<120) {
        if (r<102) {
          const ripple=Math.sin(y*.24+Math.sin(x*.09)+Math.sin(y*.09)*2);
          const t=clamp(.55+y/245+.055*ripple+.05*fleck-.35*clamp((r-87)/15));
          base=blend(0xff91531d,0xffd4dc6d,Math.floor(t*11)/11);
          if (r>99 || (r>97 && y<-25)) base=blend(base,shadow,.28);
          if (r>100 && y>0) base=0xffcbefa6;
          z=10;
        } else {
          const k=(a/TAU+.5)*24, block=Math.floor(k);
          const seam=Math.min(k-block,block+1-k)*28;
          const tint=noise(block,0,seed);
          base=stone[block%stone.length];
          const t=seam<1 ? -.65 : seam<2 ? -.31 : r<104 || r>118 ? -.28 : r<105 || r>117 || seam<3 ? .31 : 0;
          const v=t+(fleck-.5)*.11+(fine>.94?.12:0);
          base=blend(base,v>0?0xffffffff:shadow,Math.abs(v));
          if (Math.sin(a*12+phase)+Math.cos(a*5)+patch>1.32 && (r>115 || r<105 || seam<1.7))
            base=blend(base,0xff397578,.76);
          if (env.snow && y<42 && patch>.28) base=blend(base,snow,.8);
          z=16+tint*1.2-(seam<1?2:0);
        }
      } else {
        // Sample the grid through the inverse transformation, dither only the
        // material boundary. Elevation and all anchors stay in world space.
        const [lx,ly]=inverse(x,y,r,Math.min(r,354)+clamp((r-354)/22)*4*Math.cos(.1*x+.05*y));
        const key=at(lx+(patch-.5)*3,ly+(fleck-.5)*3);
        const grain=Math.sin(x*.046+phase)*Math.cos(y*.057)+.58*Math.cos(.07*x+.035*y+phase)+.32*Math.cos(.19*y-.08*x);
        const drift=Math.sin(x*.019+phase)+Math.cos(y*.025)+.4*Math.cos(.037*(x-y));
        const folds=.56*Math.sin(x*.029+Math.cos(y*.024)+phase)+.49*Math.cos(y*.044+phase)+.28*Math.sin(.054*x-.023*y);
        const hill=clamp((r-150)/142)*clamp(.45+.46*folds+.14*grain);
        let v=grain*.069+drift*.048+((patch-.5)*.06+(fleck-.5)*.018)*detail.grain;
        base=bases[key] || bases.short_grass;
        z=3+clamp((r-138)/60)*Math.max(0,drift*3+grain+3)+hill*12;
        if (water(key)) {
          wet[i]=1;
          z=1;
          v+=Math.sin(y*.42+Math.cos(x*.23))*.034;
          if (noise(x>>3,y,seed)>.956) v+=.26*detail.grain;
          if (env.snow && env.snowStage!=="thaw" && key==="shallow_water" && !scene.at(lx,ly)?.stream) base=0xffdfdaba;
        } else {
          if (key==="short_grass" || key==="leaf_litter" || key==="needle_floor") {
            const moss=folds+.41*grain+.34*(patch-.5);
            if (moss<-.38) base=blend(base,env.seasonIndex<2?0xff497434:0xff3f635e,clamp(-moss*.64));
            if (moss>.57) base=blend(base,0xff58d7db,.32);
            if (moss>.85 && hill>.68) {
              z+=6;
              v+=.06;
            }
          }
          if (key==="water_edge") z=2.2;
          if (key==="stone_paving") v+=((lx&15)<1 || ly%12<1)?-.16:.01;
          if (key==="paddy") v+=Math.sin(lx*.66)>.3?.08:-.04;
          if (path[i] || r<127+grain*2) {
            const t=r<125?.92:[0,.3,.74,.98][path[i]];
            base=blend(base,sand,clamp(t+(patch-.5)*.36));
            v*=.65;
            if (noise(x>>1,y,seed)>.93) v-=.21*detail.grain;
          }
          if (env.snow && key!=="water_edge" && drift*.6+grain*.35+patch*.32>({thin:.58,deep:-.61,thaw:1.08}[env.snowStage]??0)) {
            base=snow; v=v*.38-.05; z+=1;
          }
          if (r<132) v-=.38*clamp((132-r)/12);
          if (r>355) {
            // Tiny clumps in the turf cross-section. These are material
            // flecks, identical on the overlapping parts of either profile.
            const tuft=noise(x>>2,y>>1,seed);
            if(tuft>.88 && fleck>.4) v+=detail.grain*(fine>.54?.18:-.19);
            if(fine>.986) v-=.2*detail.grain;
          }
        }
        v=Math.floor(v*22)/22;
        base=blend(base,v<0?shadow:0xffbcffff,Math.abs(v));
      }
      heights[i]=z;
      inks[i]=base;
    }

    const course=DioramaBiomes.watercourse(scene,point);
    const banks=DioramaBiomes.relief({extent,stride,heights,inks,mask,wet,path,seed,env,course,props,point,index});
    // Record the same solid shapes once, including condition, accessories,
    // branch variation and minute ground detail, for either camera angle.
    const objects=[],ripples=[];
    for(let y=-353;y<=353;y+=7) for(let x=-353;x<=353;x+=9) {
      if (wet[index(x,y)] && noise(x,y,seed)<.22*detail.bank) ripples.push([x,y]);
    }
    function geometry(x,y,z,scale,cast) {
      function ball(a,b,h,rx,ry,rz,ink,style=0) {
        const u=x+a*scale,v=y+b*scale,l=h*scale;
        objects.push([0,u,v,z+l,rx*scale,ry*scale,rz*scale,ink,style]);
        if(cast && rx*scale>2) disk(shade,u+.69*l,v+.41*l,rx*scale,ry*scale,Math.max(42,82-l*.4));
      }
      function stick(a,b,h,i,j,k,r,t,ink) {
        objects.push([1,x+a*scale,y+b*scale,z+h*scale,x+i*scale,y+j*scale,z+k*scale,r*scale,t*scale,ink]);
        if (cast && r>=1.4) {
          const steps=Math.ceil(Math.hypot(a-i,b-j,h-k)/r);
          for (let m=0;m<steps;m++) {
            const f=m/steps,l=h+(k-h)*f,w=(r+(t-r)*f)*scale;
            disk(shade,x+(a+(i-a)*f+.69*l)*scale,y+(b+(j-b)*f+.41*l)*scale,w,w,80);
          }
        }
      }
      return {ball,stick,rock:(a,b,h,i,j,k,col)=>ball(a,b,h,i,j,k,col,2),dot:(a,b,h,r,col)=>ball(a,b,h,r,r,r,col,1)};
    }
    const snowPatches=flakes.filter(m=>m.key==="object_snow");
    // Planks follow the original path tangent above the channel, including
    // the dry support at each end. Keep these separate from habitat props.
    for(const samples of roads) {
      let last=null;
      for(let i=1;i<samples.length-1;i++) {
        const {x,y}=samples[i];
        if (!samples.slice(Math.max(0,i-3),i+4).some(p=>p.crossing)) {last=null;continue;}
        if (last && Math.hypot(x-last.x,y-last.y)<4.3) continue;
        const a=samples[i-1],b=samples[i+1],norm=Math.hypot(a.y-b.y,b.x-a.x);
        const u=(a.y-b.y)/norm,v=(b.x-a.x)/norm;
        const n=(last?.n??-1)+1;
        const g=geometry(x,y,Math.max(5,zAt(x,y)+1),1,true);
        g.stick(-10*u,-10*v,0,10*u,10*v,0,3.5,3.5,"#653b30");
        g.stick(-9*u,-9*v,2,9*u,9*v,2,2.57,2.57,n%2?"#e2964a":"#c5763c");
        for(const d of [-1,1]) {
          g.dot(d*u*7,d*v*7,4.6,1,"#663432");
          if (n%4===0) {
            g.stick(d*u*11,d*v*11,-5,d*u*11,d*v*11,8,2.7,2.2,"#704039");
            g.ball(d*u*11,d*v*11,8,2.3,2.3,1.3,"#edbd6c");
          }
        }
        last={x,y,n};
      }
    }
    for(const p of props) {
      if (effects.includes(p.key)) continue;
      const tree=p.key.endsWith("_tree");
      const [x,y]=point(p.x,p.y);
      const scale=(.65+.35*(p.condition??1))*(tree && !p.manual?detail.tree:1);
      if (detail.verge) {
        const space=(tree?2:1.3)*detail.verge;
        disk(clear,x,y,space,space,1);
      }
      const w=(tree?16:10)*scale;
      disk(shade,x,y,w*1.4,w,66); disk(shade,x,y,w*.77,w*.62,112);
      let step=0;
      const random=()=>noise(p.x+step++*31,p.y,seed);
      // Retain the painted snow brush's parent, rebuilding the snow on the
      // new canopy instead of projecting the old sprite's alpha mask.
      const [ax,ay]=ORNIS.worldArt.manifest.assets[p.key].anchor;
      const [w0,h0]=ORNIS.worldArt.manifest.assets[p.key].size;
      const painted=snowPatches.some(m=>m.x>=p.x-ax && m.x<p.x-ax+w0 && m.y>=p.y-ay && m.y<p.y-ay+h0);
      DioramaProps.draw(geometry(x,y,zAt(x,y)-1,scale,true),p,painted?{...env,snowStage:"deep"}:env,random);
    }
    // Small tufts and scattered flowers grow in material space, independent
    // of the chosen rim and camera. No placements are written back to Atlas.
    for(let j=0;j<1550*detail.scatter;j++) {
      const x=Math.round(noise(j,17,seed)*720-360),y=Math.round(noise(j,18,seed)*720-360);
      const i=index(x,y),r=Math.hypot(x,y);
      if(r>357 || r<129 || path[i] || clear[i]) continue;
      const [lx,ly]=inverse(x,y,r),key=at(lx,ly);
      const v=noise(j,91,seed), t=noise(j,92,seed);
      const z=zAt(x,y), g=geometry(x,y,z,1,false);
      if (water(key) || env.snow && (inks[i]&255)>182) continue;
      if (["bare_soil","stone_paving","gravel_bar","wet_mud","water_edge"].includes(key)) {
        if (t<.45) g.rock(0,0,0,1+3*v,1+2*v,1+2*v,v>.54?"#b89770":"#a9a187");
        continue;
      }
      if (t<.26 && key==="leaf_litter") {
        g.ball(0,0,.6,3,1.6,.9,v>.5?"#e4a64e":"#b68139");
        continue;
      }
      const gold=env.seasonIndex>1;
      const stem=gold?"#99823e":v>.56?"#5f9436":"#478138";
      const h=2+v*4;
      g.stick(0,0,0,-2,0,h*.7,1,.55,stem);
      g.stick(0,0,0,.5,0,h,1,.62,stem);
      g.stick(1,0,0,3,0,h*.68,1,.55,gold?"#e8c15a":"#c7dc59");
      if (t>.89 && env.season!=="winter") {
        const ink=v>.65?"#ff987a":v>.34?"#ffda50":"#fff6d2";
        for (let n=0;n<3;n++) g.ball(3*n-3,n%2,h+1-n,1.8,1.6,1.6,ink);
      }
    }
    DioramaBiomes.detail({env,seed,geometry,index,zAt,path,wet,banks,inks,mask,clear,detail,
      ao:(x,y,w)=>disk(shade,x+w*.26,y+w*.15,w*1.32,w*.93,82)});
    const litter=[...flakes];
    if (env.season==="spring" && env.bloomStage==="falling") for (const p of scene.petals) litter.push({...p,key:"floating_petals"});
    if (env.season==="autumn") for(const p of [...scene.floating,...scene.leaves]) litter.push({...p,key:"fallen_leaves"});
    for(const p of litter) {
      if (p.key==="object_snow") continue; // already on the upper faces of the owning prop
      const [x,y]=point(p.x,p.y),g=geometry(x,y,zAt(x,y)+.8,1,false);
      for(let n=0;n<5;n++) {
        const u=noise(n,p.x,seed)*12-6,v=noise(n,p.y,seed)*12-6;
        const ice=["shore_ice","ground_snow"].includes(p.key);
        g.ball(u,v,0,ice?5:2,ice?4:1.4,1,ice?"#e8f2f4":p.key==="floating_petals"?"#ffcdcf":"#e4a43d");
      }
    }
    for(let i=0;i<N;i++) if (mask[i]) {
      inks[i]=lighting.grade(shade[i]?blend(inks[i],shadow,shade[i]/255):inks[i]);
    }
    return {heights,inks,mask,wet,objects,ripples,lighting,zAt,point,phase,seed,scene,env,level,course};
  }
  return {index,extent,prepare,coordinates,pigments,effects};
})();
