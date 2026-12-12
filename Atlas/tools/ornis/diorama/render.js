/* One scene, two edge profiles and an independent orthographic camera. */
window.DioramaRenderer = (() => {
  "use strict";
  const {W,H,X,Y,clamp,color,blend,camera,target,finish}=DioramaRaster;
  const {index,extent,prepare}=DioramaLand;
  const {hash}=AtlasEnvironment;
  const configs=Object.freeze({
    A35:{terrain:"A",pitch:35},A48:{terrain:"A",pitch:48},
    B35:{terrain:"B",pitch:35},B48:{terrain:"B",pitch:48},
  });
  const paper=color("#f7f5eb"),shade=color("#20343b"),light=color("#fff6bb");
  const birdScale=1;
  const [sod,root,loam,clay,silt,shale,stone,bottom]=
    ["#688438","#6e4834","#a46541","#c78552","#86533f","#68605b","#95867a","#443639"].map(color);
  function section(x,y,h,depth,organic,seed) {
    const n=hash(x,h|0,seed),tile=hash(x>>2,h>>1,seed);
    const band=h+2*Math.sin(x*.04)+1.3*Math.sin(.13*x+y*.05)+tile*1.5;
    const u=x+(organic?h*.29:0);
    const vein=Math.sin(u*.064+y*.02)+.3*Math.cos(u*.23)+.15*Math.sin(u*.38);
    let ink;
    if (depth-h<2) return bottom;
    if (band<4 || (band<9 && hash(x>>1,6,seed)>.66)) ink=sod;
    else if (band<8) ink=root;
    else if (organic) {
      const t=band+vein*9;
      const v=hash(Math.floor((u+Math.sin(x*.07)*2)/18),33,seed);
      ink=t<22?loam:t<26?root:t<39?stone:t<50?shale:bottom;
      if (v<.13 && t>19) ink=bottom;
      else if (v>.58 && t>23) ink=blend(ink,light,.11);
      if ((u+Math.sin(x*.07)*2+3600)%18<1.5 && t>16) ink=blend(ink,bottom,.57);
    } else {
      ink=band<12?root:band<22?loam:band<25?clay:band<36?silt:band<39?root:band<50?shale:bottom;
      if(band>10 && band<38 && tile>.91) ink=tile>.96?stone:root;
      if(band>39 && band<50 && hash(x>>3,h>>2,seed)>.5) ink=stone;
    }
    const v=(tile-.5)*.14+(n-.5)*.065-x*.00048+vein*(organic?.13:.028);
    return blend(ink,v>0?light:shade,Math.abs(v));
  }
  function stage(g,model,terrain,borders) {
    const {s,c}=g.cam, organic=terrain==="B",bit=organic?2:1;
    const {mask,inks,heights,wet,seed,lighting,phase}=model;
    const stride=extent*2+1;
    g.falls=[];
    g.pixels.fill(paper);
    // Grounding shadow under the model, in several hard-edged opacity bands.
    for (let v=0;v<H;v+=g.step) {
      const dy=(v-Y-75*c)/(s*389);
      if(Math.abs(dy)>=1) continue;
      const w=Math.floor(410*Math.sqrt(Math.max(0,1-dy*dy)));
      for(let x=-w+w%g.step;x<=w;x+=g.step) {
        const d=(x/410)**2+dy*dy;
        g.pixels[(v*g.cols+X+x+16)/g.step]=blend(paper,shade,d>.96?.043:d>.88?.085:d>.77?.14:.21);
      }
    }
    // A column is a vertically extruded height field. Walk from back to
    // front, fill exposed steps and cliff faces at their actual world depth.
    for(let x=-extent;x<=extent;x+=g.step) {
      const u=X+x;
      let prev=0;
      for(let y=-extent;y<=extent;y++) {
        const i=index(x,y);
        if (!(mask[i]&bit)) { prev=0; continue; }
        const z=heights[i],v=Math.round(Y+y*s-z*c);
        const d=y*c+z*s;
        let ink=inks[i];
        if (prev && wet[i] && wet[i-stride] && heights[i-stride]-z>1) {
          ink=blend(ink,lighting.grade(0xffefecc1),.18+.53*hash(x>>1,47,seed));
        }
        if (prev && v>prev+1) {
          // Shading is already in the height field. Darkening every infill
          // pixel separately would cause horizontal stripes on steep slopes.
          const face=x*x+y*y<124*124?lighting.grade(0xff64788c):ink;
          for(let j=prev+1;j<v;j++) g.put(u,j,(y-1-(j-Y)*s)/c,face);
        }
        const edge=!(mask[i+stride]&bit);
        g.put(u,v,d,edge ? blend(ink,light,.18) : ink);
        prev=v;
        if (!edge) continue;
        const a=Math.atan2(y,x);
        const variance=13*Math.cos(7*a+phase)+7*Math.sin(15*a)+5*Math.cos(29*a+phase)+hash(x>>3,33,seed)*6;
        const thickness=(organic?48+variance:56)+z;
        if (wet[i] && y>0 && x%2===0) g.falls.push([x,y,z,thickness]);
        for(let j=1;j<=Math.round(thickness*c);j++) {
          let ink;
          if(wet[i]) {
            const t=j/(thickness*c),flow=hash(x>>1,42,seed);
            const foam=clamp((t-.73)*2.7+hash(x,j,seed)*.24);
            ink=blend(0xff92691f,0xffefecc1,clamp(.55*flow+(t<.07?.31:0)+foam));
            if (t>.84 && hash(x,91,seed)>.64 && j%4===1)
              g.ball(x,y+1,z-j/c,2.6,2.1,2.1,"#b1e7df");
          } else ink=section(x,y,j/c,thickness,organic,seed);
          g.put(u,v+j,d-j*s/c,lighting.grade(ink));
        }
      }
    }
    if (organic) {
      // Outcrops sit across the contour, with different widths, heights
      // and depths. They are part of the rock cut, never planting sites.
      for(let i=0;i<135;i++) {
        const a=i*2*Math.PI/135, ca=Math.cos(a),sa=Math.sin(a);
        let r=364;
        while(r<431 && mask[index(ca*r,sa*r)]&2) r++;
        if (wet[index(ca*(r-3),sa*(r-3))]) continue;
        const f=hash(i,37,seed),q=hash(i,93,seed);
        const base=-30-12*Math.cos(7*a+phase)-9*Math.sin(15*a);
        const w=9+f*21, h=10+q*24;
        g.ball((r-4)*ca,(r-4)*sa,base,w,w*.87,h,
          f>.75?"#9e8771":q>.55?"#796a61":"#807973",2);
        if(f>.48) g.ball((r+5)*ca,(r+5)*sa,base-h*.61,w*.64,w*.57,h*.72,"#72685e",2);
        if(f>.72) g.ball((r-1)*ca,(r-1)*sa,base+h*.7,w*.71,w*.64,4,"#809749",2);
      }
    }
    if (borders) {
      // Atlas skips the stream when connecting neighbouring territory cells.
      // Draw the same grid seams on the soil, behind the foreground volumes.
      const site=model.scene.at;
      for(let y=8;y<H;y+=8) for(let x=8;x<W;x+=8) {
        const p=site(x,y);
        if(!p || p.stream) continue;
        for(const [dx,dy] of [[8,0],[0,8]]) {
          const q=site(x+dx,y+dy);
          if(!q || q.stream || q.species===p.species) continue;
          for(let k=-4;k<4;k++) {
            const [u,v]=model.point(x+dx/2+k*dy/8,y+dy/2+k*dx/8);
            if(u*u+v*v<120*120) continue;
            const z=model.zAt(u,v);
            g.ball(u,v,z+1.4,1.8,1.8,1.5,"#3c5240",1);
            if (k<0) g.ball(u,v,z+2.8,1.2,1.2,1,"#fff4c9",1);
          }
        }
      }
    }
    for (const p of model.objects) {
      if (p[0]) g.stick(p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9]);
      else g.ball(p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8]);
    }
  }

  const unit=(x,y)=>{ const d=Math.hypot(x,y); return d?[x/d,y/d]:null; };
  function heading(p,point,now) {
    let from,to;
    if (p.escape) {
      const {x,y,perch,back}=p.escape;
      [from,to]=now<back?[{x,y},perch]:[perch,{x,y}];
    } else if (p.flight) ({from,to}=p.flight);
    else if (p.action==="move" || p.action==="fly") {
      from={x:p.fromX,y:p.fromY};
      to={x:p.toX??p.landX,y:p.toY??p.landY};
      if (p.departure<=now) {
        from={x:p.landX,y:p.landY};
        to={x:p.landX+p.side*220,y:p.landY-75};
      }
    }
    if (!from || !to || from.x==null || to.x==null) return null;
    const a=point(from.x,from.y),b=point(to.x,to.y);
    return unit(b[0]-a[0],b[1]-a[1]);
  }
  function dynamic(g,model,frame) {
    const {now,actors,species,reduced}=frame;
    const {point,zAt,lighting,seed}=model,{env}=frame;
    const {s,c}=g.cam;
    const t=reduced?0:frame.time*.001;
    function spot(x,y,z,ink,w=1,h=1) {
      const u=Math.round((X+x)/g.step)*g.step,v=Math.round((Y+y*s-z*c)/g.step)*g.step;
      const depth=y*c+z*s+1;
      for(let a=0;a<w;a+=g.step) for(let b=0;b<h;b+=g.step) g.put(u+a,v+b,depth+b*c/s,ink);
    }
    const glint=lighting.grade(color("#cafbdf"));
    for (const [x,y] of model.ripples) {
      const phase=Math.sin(t*2.4+y*.063+x);
      if (phase>.27) spot(x+phase*2,y,zAt(x,y)+.4,glint,Math.ceil(phase*6));
    }
    // Trace the real stream in model space. Depth tests keep the current
    // underneath planks and overhanging branches in every camera.
    const line=model.course?.line;
    if(line?.length>1) for(let i=0;i<26;i++) {
      const phase=hash(i,191,seed)*(line.length-1)+t*9;
      const offset=hash(i,135,seed)*16-8;
      for(let j=0;j<11;j++) {
        const p=(phase+j*.22)%(line.length-1),k=Math.floor(p);
        const [a,b]=line[k],[u,v]=line[k+1],dx=u-a,dy=v-b;
        const f=offset/(Math.hypot(dx,dy)||1);
        const x=a+dx*(p-k)-f*dy, y=b+dy*(p-k)+f*dx;
        if(Math.max(Math.abs(x),Math.abs(y))>extent || !model.wet[index(x,y)]) continue;
        spot(x,y,zAt(x,y)+.8,glint,j>=8?2:1);
      }
    }
    for(const [x,y,z,drop] of g.falls||[]) {
      const p=(hash(x,227,seed)+t*1.6)%1;
      const h=p*p*drop;
      spot(x,y+1,z-h,glint,1,Math.min(1+p*6,(drop-h)*c));
      if(p>.76) spot(x,y+3,z-drop+4*Math.sin((p-.76)*13),glint,2,2);
    }
    // A broken specular path and tiny wavelets in the dish.
    const glints=({low:32,medium:56,full:83})[model.level]??83;
    for(let i=0;i<glints;i++) {
      const y=hash(i,221,seed)*182-91;
      const x=(hash(i,222,seed)*2-1)*Math.sqrt(92*92-y*y)+Math.sin(i+t)*2;
      if (Math.sin(i*.27+t*1.8)>.16) spot(x,y,10.5,glint,2+i%6);
    }
    const rx=((env.sunPath??env.moonPath??.5)-.5)*111;
    for(let n=-13;n<=15;n++) {
      const w=Math.floor(Math.sqrt(Math.max(0,155-n*n))*(.8+.2*Math.sin(n*2+t*2)));
      if (w>0 && (n%4 || n<-4)) spot(rx-w+Math.sin(t*2+n*3)*2,-33+n,11,env.phase==="night"?0xfffaf2d7:0xffadf6fc,w*2);
    }
    for (const p of actors) {
      const [x,y]=point(p.x,p.y);
      const lift=(p.lift||0)+(p.action==="move"?Math.abs(Math.sin(Math.PI*(now-p.since)/250))*2:0);
      const z=zAt(x,y),r=Math.max(5,12-lift*.11);
      const forward=unit(-x,-y);
      // Sample the receiving surface so flight shadows follow steps and
      // stop at the water's lip instead of painting over a nearby canopy.
      if (x*x+y*y<366**2) for(let i=-12;i<=12;i++) for(let j=-8;j<=8;j++) {
        const d=(i*i+2*j*j)/(r*r);
        if (d>1) continue;
        const a=Math.round(x+i+lift*.69),b=Math.round(y+j+lift*.41),h=zAt(a,b);
        const u=X+a,v=Math.round(Y+b*s-h*c),k=(v*g.cols+u)/g.step;
        if (u%g.step || v%g.step) continue;
        if(g.depth[k]===-Infinity || Math.abs(g.depth[k]-b*c-h*s)>1.1) continue;
        g.touch(k);
        g.pixels[k]=blend(g.pixels[k],shade,(d<.45?.36:.2)*(p.alpha??1)*(1-lift/105));
      }
      // Blend up to a smooth flight surface above the basin and slopes.
      // Sampling over the wingspan avoids snapping to individual steps.
      let flight=16;
      if (lift>0) {
        for(let a=-30;a<=30;a+=6) for(let b=-30;b<=30;b+=6)
          flight=Math.max(flight,zAt(x+a,y+b)-.03*(a*a+b*b));
      }
      const local=g.local(x,y,z+lift+(flight-z)*clamp(lift/15),birdScale);
      local.waterDrop=(z-10)/birdScale;
      local.forward=forward;
      local.heading=heading(p,point,now);
      g.alpha(p.alpha??1);
      DioramaBirds.draw(local,p,species[p.i],now);
      g.alpha(1);
      if(local.ripple && !reduced) {
        const f=((now-p.since)%1000)/1000;
        const [dx,dy]=local.ripple;
        for(let j=0;j<60;j++) {
          const a=j*.105,u=x+dx*birdScale+f*12*Math.cos(a),v=y+dy*birdScale+f*12*Math.sin(a);
          if(u*u+v*v<10000) spot(u,v,11,glint);
        }
      }
    }
    const rain=["rain","sleet","snow"].includes(env.weather);
    const falling=env.season==="autumn" || env.bloomStage==="falling";
    const count=rain?310:falling?63:38;
    for(let i=0;i<count;i++) {
      const snow=env.weather==="snow" || (env.weather==="sleet" && i%2);
      const speed=rain?(snow?21:134):falling?11:2;
      const a=hash(i,132,seed)*6.283,r=350*Math.sqrt(hash(i,133,seed));
      const h=(hash(i,134,seed)*112+speed*t)%112;
      const x=Math.cos(a)*r+Math.sin(i+t)*4+h*clamp(env.wind,0,12)*.012,y=Math.sin(a)*r;
      const ink=rain?(snow?0xfff6ffff:0xffecd6bd):falling?(env.season==="spring"?0xffdbccff:0xff48a5ef):0xffadffff;
      spot(x,y,112-h,ink,rain&&!snow?1:2,rain&&!snow?5:2);
    }
  }

  function pipeline(step=1) {
    let model,work,showBorders;
    const sheet=document.createElement("canvas");
    sheet.width=W/step; sheet.height=H/step;
    const buffer=sheet.getContext("2d");
    const changes={marked:new Uint8Array(sheet.width*sheet.height),indices:[]};
    const layers=new Map();
    function paint(ctx,config,frame,borders=false,level="low") {
      if (!model || model.scene!==frame.scene || model.env.signature!==frame.env.signature || model.level!==level) {
        model=prepare(frame,level);
        layers.clear();
      }
      if (showBorders!==borders) {
        showBorders=borders;
        layers.clear();
      }
      const key=config.terrain+config.pitch;
      if (!layers.has(key)) {
        const g=target(camera(config.pitch),model.lighting,null,step);
        stage(g,model,config.terrain,borders);
        finish(g);
        layers.set(key,g);
        if(layers.size>4) layers.delete(layers.keys().next().value);
      }
      const base=layers.get(key);
      work=target(base.cam,model.lighting,work,step,changes);
      work.pixels.set(base.pixels);
      work.depth.set(base.depth);
      work.falls=base.falls;
      dynamic(work,model,frame);
      finish(work,base);
      buffer.putImageData(work.image,0,0);
      ctx.imageSmoothingEnabled=false;
      ctx.drawImage(sheet,0,0,ctx.canvas.width,ctx.canvas.height);
    }
    return {paint};
  }
  return {pipeline,configs,stage,dynamic,birdScale};
})();
