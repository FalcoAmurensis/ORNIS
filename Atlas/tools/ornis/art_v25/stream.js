// A connected watercourse is a property of the island. Habitat controls
// whether there is a stream and what grows on the banks, never its length.
ORNIS.stream = ({sites, at, step, seed, hash, island}) => {
  if (!sites.some(p=>p.habitat==="riverbank")) return null;
  const phase=hash(43,55,seed)*2*Math.PI, bend=hash(131,92,seed)*2*Math.PI;
  let cx,cy,rx,ry,angle;
  if (island) {
    ({cx,cy,rx,ry,angle}=island);
  } else {
    // The terrain editor and the small rectangular test maps use the same
    // generator without an inner exclusion zone.
    let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
    for (const p of sites) {
      left=Math.min(left,p.x); right=Math.max(right,p.x);
      top=Math.min(top,p.y); bottom=Math.max(bottom,p.y);
    }
    cx=(left+right)/2; cy=(top+bottom)/2;
    rx=(right-left+step)/2; ry=(bottom-top+step)/2;
    angle=Math.PI/2;
  }
  const nx=Math.cos(angle), ny=Math.sin(angle);
  const points=[];
  // Work in the island's ellipse to keep the reach safely outside the
  // basin. The two ends continue beyond the shoreline, even on lobed maps.
  const samples=Math.ceil(2.5*Math.max(rx,ry)/(step*.45));
  for(let i=0;i<=samples;i++) {
    const u=2.5*(i/samples-.5);
    // Relax the bends near the mouths so the channel crosses the shore
    // instead of skimming it and re-entering through a neighbouring cove.
    const drift=(.077*Math.sin(u*8+phase)+.029*Math.sin(14*u+bend))*
      Math.max(0,1-.84*u*u);
    const v=island ? .59*Math.exp(-1.95*u*u) + drift + .075*u : .26+drift;
    const width=17.5+3*Math.sin(10*u+bend)+1.6*Math.cos(u*25+phase);
    points.push({x:cx+rx*(ny*u+nx*v),y:cy+ry*(-nx*u+ny*v),width});
  }
  // Sweep discs into the actual terrain cells. Use one signed distance for
  // both banks so a downstream change of owner cannot introduce a seam.
  const distance=new Map();
  const extent=Math.ceil((23+step)/step)*step;
  for (const {x,y,width} of points) {
    const gx=Math.round(x/step)*step, gy=Math.round(y/step)*step;
    for(let dy=-extent;dy<=extent;dy+=step) for(let dx=-extent;dx<=extent;dx+=step) {
      const p=at(gx+dx,gy+dy);
      if(!p) continue;
      const value=Math.hypot(p.x-x,p.y-y)-width;
      if(value<step && value<(distance.get(p)??Infinity)) distance.set(p,value);
    }
  }
  // Discard grazing slivers beyond a headland, keeping the connected reach
  // through the middle of the course (including four-way pixel adjacency).
  const mid=points[Math.floor(samples/2)], start=at(mid.x,mid.y);
  if (!start || !(distance.get(start)<=0)) return null;
  const channel=new Set([start]), bank=new Set();
  for (const p of channel) {
    for(const q of [at(p.x-step,p.y),at(p.x+step,p.y),at(p.x,p.y-step),at(p.x,p.y+step)]) {
      if (!distance.has(q)) continue;
      if(distance.get(q)<=0) channel.add(q);
      else bank.add(q);
    }
  }
  for(const p of channel) {
    p.stream=true;
    p.floor=distance.get(p)<-6 ? "open_water" : "shallow_water";
  }
  for(const p of bank) if (!["shallow_water","open_water"].includes(p.floor)) p.floor="water_edge";
  return {points,channel};
};
