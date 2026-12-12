/* An orthographic pixel rasterizer. Coordinates in the horizontal
   camera basis are (right, near), with positive z above the soil. Larger depth wins. */
window.DioramaRaster = (() => {
  "use strict";
  const W=1000, H=720, X=W/2, Y=370;
  const clamp=(v,lo=0,hi=1)=>Math.min(hi,Math.max(lo,v));
  const rgba=(r,g,b)=>(255<<24)|(clamp(b,0,255)<<16)|(clamp(g,0,255)<<8)|clamp(r,0,255);
  const color=hex=>rgba(parseInt(hex.slice(1,3),16),parseInt(hex.slice(3,5),16),parseInt(hex.slice(5,7),16));
  const blend=(a,b,t)=>rgba((a&255)*(1-t)+(b&255)*t,(a>>8&255)*(1-t)+(b>>8&255)*t,(a>>16&255)*(1-t)+(b>>16&255)*t);
  function light(env) {
    const dusk=1-env.sunlight, warm=4*dusk*env.sunlight;
    const fog=({fog:.27,rain:.11,cloudy:.06,snow:.12,sleet:.1,wet:.08})[env.weather] || 0;
    const palettes=new Map();
    function grade(c) {
      if (warm) c=blend(c,0xff77a5ef,warm*.19);
      if (dusk) c=blend(c,0xff512217,dusk*.52);
      return fog ? blend(c,0xffdecdbc,fog) : c;
    }
    function palette(hex) {
      let row=palettes.get(hex);
      if (!row) {
        const c=color(hex), r=c&255,g=c>>8&255,b=c>>16&255;
        row=[.54,.7,1,1.19].map(k=>grade(rgba(
          r*k+(k>1?7:0),g*k+(k<1?5:2),b*k+(k<1?13:0))));
        row[2]=grade(c);
        palettes.set(hex,row);
      }
      return row;
    }
    return {grade,palette};
  }
  function camera(degrees) {
    if (!Number.isFinite(degrees) || degrees<=0 || degrees>=90) throw RangeError("0 < pitch < 90");
    const s=Math.sin(degrees*Math.PI/180), c=Math.cos(degrees*Math.PI/180);
    return {s,c,degrees,project:(x,y,z)=>[X+x,Y+y*s-z*c,y*c+z*s]};
  }
  // from normal dot (-.54,-.32,.78) to a band of the shared pigment ramp
  const band=v=>v<-.14?0:v<.23?1:v<.69?2:3;
  const bayer=[0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5];
  function target(cam,lighting,work,step=1,changes=null) {
    const {s,c}=cam;
    const cols=W/step,rows=H/step;
    const image=work?.image ?? new ImageData(cols,rows);
    const pixels=new Uint32Array(image.data.buffer), depth=work?.depth ?? new Float32Array(cols*rows);
    if (!work) depth.fill(-Infinity);
    let coverage=16;
    // Static layers need a full palette pass. For moving geometry record
    // each changed pixel just once, even when several primitives overlap.
    function touch(i) {
      if(changes && !changes.marked[i]) {
        changes.marked[i]=1;
        changes.indices.push(i);
      }
    }
    function put(u,v,d,ink) {
      if (u%step || v%step) return;
      const x=u/step,y=v/step,i=y*cols+x;
      if (x>=0 && x<cols && y>=0 && y<rows && d>=depth[i] && (coverage===16 || coverage>bayer[(x&3)+4*(y&3)])) {
        touch(i);
        pixels[i]=ink;
        depth[i]=d;
      }
    }
    // Intersect the camera ray through each pixel with the ellipsoid. The
    // depth of its centre alone would hide toes behind floors and beaks in heads.
    function ball(x,y,z,rx,ry,rz,hex,style=0) {
      const u=X+x, v=Y+y*s-z*c, d=y*c+z*s;
      const h=Math.sqrt((ry*s)**2+(rz*c)**2);
      const left=Math.ceil((u-rx)/step)*step,right=Math.floor(u+rx);
      const top=Math.ceil((v-h)/step)*step,bottom=Math.floor(v+h);
      const row=lighting.palette(hex);
      if (style===1 && rx<step) {
        put(Math.round(u/step)*step,Math.round(v/step)*step,d+rx,row[2]);
        return;
      }
      const ix=1/(rx*rx),iy=1/(ry*ry),iz=1/(rz*rz);
      const a=c*c*iy+s*s*iz, k=s*c*(iy-iz)/a;
      for (let j=top;j<=bottom;j+=step) {
        const dy=j-v, r=1-dy*dy/(h*h);
        for (let i=left;i<=right;i+=step) {
          const dx=i-u, disc=r-dx*dx*ix;
          if (disc<0) continue;
          let f=Math.sqrt(disc/a)-dy*k;
          let nx=dx*ix, ny=(dy*s+f*c)*iy, nz=(f*s-dy*c)*iz;
          if (style===2) {
            // Clip rock faces against tilted planes and quantize the normals.
            const cap=(.76*rz-dx*.18+dy*c-.1*dy*s)/(s+.1*c);
            if (cap<f) {
              f=cap;
              if ((dy*s+f*c)**2*iy+(f*s-dy*c)**2*iz+dx*dx*ix>1.01) continue;
              nx=.18; ny=.1; nz=1;
            } else {
              nx=Math.round(nx*rx*2)/rx; ny=Math.round(ny*ry*2)/ry; nz=Math.round(nz*rz*2)/rz;
            }
          }
          const n=Math.sqrt(nx*nx+ny*ny+nz*nz);
          const tone=style===1?2:band((-.54*nx-.32*ny+.78*nz)/n);
          put(i,j,d+f,row[tone]);
        }
      }
    }
    // Round sections along a tapered stem. Dense samples prevent gaps at
    // steep inclinations and handle end-on twigs without a degenerate axis.
    function stick(x,y,z,x2,y2,z2,r,t,hex) {
      const dx=x2-x,dy=y2-y,dz=z2-z;
      const steps=Math.max(1,Math.ceil(Math.hypot(dx,dy,dz)/Math.max(.8,Math.min(r,t)*.7)));
      for (let j=0;j<=steps;j++) {
        const f=j/steps,w=Math.max(.38,r+(t-r)*f);
        ball(x+dx*f,y+dy*f,z+dz*f,w,w,w,hex);
      }
    }
    // Upright cutout. Project its world anchor once, then sample native art
    // on a fixed pixel grid. A row above the feet is closer by dz*sin(pitch).
    function sprite(tile,x,y,z,ax,ay,flip,scale,contact) {
      const {w,h,rgba:src}=tile;
      const [u,v,d]=cam.project(x,y,z);
      if(contact) {
        // The feet and bill of a drinking pose are on different surfaces.
        // Orient the whole cutout along their projected chord, keeping its
        // original aspect ratio. Depth varies from the rim to the water.
        const [tx,ty,tz]=contact;
        const [bu,bv,bd]=cam.project(x+tx*scale,y+ty*scale,z+tz*scale);
        const length=Math.hypot(bu-u,bv-v);
        const angle=Math.atan2(bv-v,Math.abs(bu-u))-Math.atan2(h*.96-ay,w*.92-ax);
        const ca=Math.cos(angle),sa=Math.sin(angle),side=flip?-1:1;
        const radius=scale*Math.hypot(w*.6,h);
        for(let py=Math.ceil((v-radius)/step)*step;py<=v+radius;py+=step)
          for(let px=Math.ceil((u-radius)/step)*step;px<=u+radius;px+=step) {
            const a=(px-u)*side*ca+(py-v)*sa, b=(py-v)*ca-(px-u)*side*sa;
            const i=Math.floor(ax+a/scale),j=Math.floor(ay+b/scale);
            if(i<0 || i>=w || j<0 || j>=h) continue;
            const k=4*(j*w+i);
            if(src[k+3]<128) continue;
            const depth=d+a*(bd-d)/length-b*s/c;
            put(px,py,depth,lighting.grade(rgba(src[k],src[k+1],src[k+2])));
          }
        return;
      }
      const width=Math.max(1,Math.round(w*scale/step)), height=Math.max(1,Math.round(h*scale/step));
      const left=Math.round(u/step-(flip?w-ax:ax)*width/w), top=Math.round(v/step-ay*height/h);
      for(let j=0;j<height;j++) {
        const row=Math.floor((j+.5)*h/height)*w, py=(top+j)*step;
        const depth=d+(v-py)*s/c;
        for(let i=0;i<width;i++) {
          const col=Math.floor((i+.5)*w/width), k=4*(row+(flip?w-1-col:col));
          if(src[k+3]<128) continue;
          put((left+i)*step,py,depth,lighting.grade(rgba(src[k],src[k+1],src[k+2])));
        }
      }
    }
    function local(x,y,z,scale=1) {
      const blob=(a,b,h,i,j,k,col,style)=>ball(x+scale*a,y+scale*b,z+scale*h,i*scale,j*scale,k*scale,col,style);
      return {
        ball:blob, rock:(a,b,h,i,j,k,col)=>blob(a,b,h,i,j,k,col,2),
        dot:(a,b,h,r,col)=>blob(a,b,h,r,r,r,col,1),
        stick:(a,b,h,i,j,k,r,t,col)=>stick(x+scale*a,y+scale*b,z+scale*h,x+scale*i,y+scale*j,z+scale*k,r*scale,t*scale,col),
        sprite:(tile,a,b,h,ax,ay,flip=false,contact)=>sprite(tile,x+scale*a,y+scale*b,z+scale*h,ax,ay,flip,scale,contact),
      };
    }
    return {cam,image,pixels,depth,cols,rows,step,lighting,changes,touch,put,local,ball,stick,alpha(t) { coverage=Math.round(16*clamp(t)); }};
  }

  // Fixed pigment ramps. Quantize *after* lighting so a shared set of
  // shadow and highlight colours ties foliage, rocks and plumage together.
  const pigments=[
    "171727 282139 313149 464663 636177 7c7e93 a3a7b0 d2d3c6 fff9db fffff8",
    "17303a 193e42 245446 31654c 398160 5fa377 98c784 b8da97",
    "28412e 375632 426e36 558536 6e9f38 8eb541 aac950 c5dc64 e0ee8d",
    "454933 646439 88864a a39f52 b9b869 dcce87 ede8b9",
    "213653 294b6c 205e83 247c9d 2c98b0 46b4c2 66d4cf a2e8da e2fff0",
    "31303b 494045 605353 786560 95816f ab9481 c2af96 d6c4ad e9dcc9",
    "3e2831 583438 744136 905039 ac653b c58049 dda05e f2bd73 ffdb98 ffe8ab",
    "712f2b ad3831 db4931 f46d39 ff963f ffc742 ffeb67",
    "5c3348 924153 c05a61 e87579 fe9990 f3b79f ffd1c3 ffe6dc",
    "574760 7f638c 997cb8 b499e2 d9bde7 485a71 627a8c 8ea4af b6c6c7",
    "343e55 425775 565b54 6c7470 84897b 9fa48c c9cfb7",
  ].join(" ").split(" ").map(hex=>color("#"+hex));
  let lut;
  function paletteIndex() {
    if(lut) return lut;
    lut=new Uint32Array(32768);
    for(let i=0;i<lut.length;i++) {
      const r=(i&31)*8+4,g=(i>>5&31)*8+4,b=(i>>10)*8+4;
      let best=Infinity;
      for (const c of pigments) {
        const d=2*(r-(c&255))**2+3*(g-(c>>8&255))**2+2*(b-(c>>16&255))**2;
        if(d<best) {best=d;lut[i]=c;}
      }
    }
    return lut;
  }
  function finish(g,base) {
    const {pixels,depth,cols,step,changes}=g,colors=paletteIndex();
    // Outline the nearer side of discontinuities. No outline between
    // adjacent tiles of equal height, even when the material changes.
    const count=changes?changes.indices.length:pixels.length;
    for(let n=0;n<count;n++) {
      const i=changes?changes.indices[n]:n;
      if(changes) changes.marked[i]=0;
      if (depth[i]===-Infinity || (base && pixels[i]===base.pixels[i] && depth[i]===base.depth[i])) continue;
      let ink=pixels[i];
      const d=depth[i]-step*5;
      const rim=d>depth[i+cols] || d>depth[i+1],back=d>depth[i-cols] || d>depth[i-1];
      if (rim && !back) ink=blend(ink,0xff38221e,.68);
      else if (back && !rim) ink=blend(ink,0xff39261f,.42);
      pixels[i]=colors[(ink>>3&31)|(ink>>6&992)|(ink>>9&31744)];
    }
    if(changes) changes.indices.length=0;
  }
  return {W,H,X,Y,clamp,rgba,color,blend,light,camera,target,finish};
})();
