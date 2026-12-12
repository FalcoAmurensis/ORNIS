// Atlas drives the action clock. Each species supplies five original,
// tightly cropped poses: standing, dipping, tucked and two wing positions.
window.DioramaBirds = (() => {
  "use strict";
  const poses = {
    idle: [0,0], move: [0,0,0,0], sleep: [2], drink: [0,1,1],
    peck: [0,1], preen: [0,2,2], fly: [3,3,4,4],
  };
  const decoded = new WeakMap();
  function pixels(source) {
    let tile = decoded.get(source);
    if (!tile) {
      const {w,h} = source;
      const raw = atob(source.rgba);
      if (raw.length !== w*h*4) throw Error("Invalid Terrarium bird RGBA length");
      const rgba = new Uint8Array(raw.length);
      for (let i=0;i<raw.length;i++) rgba[i]=raw.charCodeAt(i);
      tile = {w,h,rgba};
      decoded.set(source,tile);
    }
    return tile;
  }

  function draw(g,actor,species,now) {
    const {action,since}=actor, {fps,count}=ORNIS.manifest.animations[action];
    const frame=Math.floor(Math.max(0,now-since)*fps/1000)%count;
    const pose=poses[action][frame];
    const tile=pixels(window.DioramaSheet.species[species.key][pose]);
    const traveling=action==="move" || action==="fly";
    const perched=action==="drink" || (actor.slot!=null && !actor.escape);
    const heading=traveling ? g.heading : perched ? g.forward : null;
    const flip=heading && Math.abs(heading[0])>.01 ? heading[0]<0 : Boolean(actor.flip);
    const [dx,dy]=heading || [flip?-1:1,0];
    // g.local already includes the terrain, hop and flight trajectory. Adjust
    // only the pose around that shared perch, never the simulation position.
    let advance=0, z=0, ax=.58, ay=1, contact;
    if (action==="fly") {
      ax=.55;
      ay=pose===3 ? .69 : .36;
      z=15+[0,1.2,2,1][frame];
    } else if (pose===1) {
      ax=.48;
      if(action==="drink" && g.forward && g.waterDrop!==undefined) {
        // Derive a shared point on the water from this species' bill reach.
        // The second beat touches down. The third lifts the bill again.
        ax=.42;ay=.95;
        const reach=tile.w*(.92-ax), drop=g.waterDrop;
        // A side-on bird reaches farther laterally than one behind the dish.
        // The point itself must be independent of the camera.
        const y=dy*reach;
        const x=(flip?-1:1)*reach*(1-.38*dy*dy-.14*dy);
        g.ripple=[x,y];
        contact=[x,y,-drop+(frame===2?3:0)];
      } else advance=2;
    } else if (pose===2) {
      ax=.55;
      if (action==="preen") advance=frame===1 ? -1 : 1;
    } else if (action==="move") {
      advance=[0,1.1,.35,-.85][frame];
    } else if (action==="idle") {
      z=frame*.8;
    }
    g.sprite(tile,advance*dx,advance*dy,z,tile.w*ax,tile.h*ay,flip,contact);
  }
  return Object.freeze({draw});
})();
