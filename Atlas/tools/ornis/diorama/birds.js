// The diorama bird rig is in ground units. All markings move with their
// anatomical part. Only the shared rasterizer knows the camera elevation.
window.DioramaBirds = (() => {
  "use strict";
  const ink = "#222439", ivory = "#fff1d4", white = "#fffaf0", slate = "#577caf",
    rust = "#d26528", cocoa = "#75402c", honey = "#ffcc32", cherry = "#ff4032";
  const sides = [-1, 1];

  // Species keys and identifying marks follow the Atlas field cards.
  // Lengths are measured from the hips (tail) and the skull centre (bill).
  function plumage(cap, face, breast, back, wing, traits = {}) {
    const bird = { cap, face, breast, back, wing, scale: 1, tail: 19, bill: 12,
      gape: 2, beak: ink, legs: "#ad563b", ...traits };
    // Give even the shortest bill a readable point beyond the rounded head.
    bird.bill += bird.bill <= 11 ? 1.6 : 1;
    return bird;
  }
  const tit = { cheek: white, bib: ink, bill: 11, scale: .93 };
  const thrush = { scale: 1.08, bill: 13, gape: 1.6, beak: "#ed9e31", tail: 20, stance: 1.5 };
  const woodpecker = { scale: 1.08, bill: 15, tail: 18, brace: true, cheek: white, mask: ink };
  const duck = { scale: 1.2, duck: true, tail: 17, bill: 14, legs: "#ff8a22", shoulder: "#305dc7", bar: white };
  const patterns = {
    tree_sparrow: plumage("#9d481f", ivory, ivory, "#c87735", cocoa,
      { cheek: white, fleck: ink, bib: ink, bar: ivory, bands: 2, gape: 2.4, scale: .98 }),
    brown_eared_bulbul: plumage("#89859a", "#97a2ab", "#dfd7c8", "#827575", "#554043",
      { scale: 1.1, cheek: "#ba4a20", crest: 5, bill: 14, gape: 1.6, tail: 23, spots: "#897771" }),
    japanese_tit: plumage(ink, ink, ivory, "#95b72d", slate,
      { ...tit, tie: ink, bar: white }),
    oriental_magpie: plumage(ink, ink, white, "#243157", "#205783",
      { scale: 1.13, bib: ink, shoulder: white, tail: 26, train: "#155772", bill: 14 }),
    oriental_turtle_dove: plumage("#a9928a", "#be9d91", "#d8af9b", "#9e6850", "#774938",
      { scale: 1.14, collar: "#393447", bar: "#dd9961", bands: 3, fan: true, tail: 20 }),
    feral_pigeon: plumage("#586174", "#667485", "#acb2bb", "#a1b1c6", "#8d94a4",
      { scale: 1.13, collar: "#149669", bib: "#8e4591", bar: ink, bands: 2, fan: true, cere: ivory, train: ink }),
    daurian_redstart: plumage("#c3c9d2", ink, "#fb8d2d", slate, "#363449",
      { shoulder: white, train: "#df6826", stance: 1, gape: 1.5 }),
    varied_tit: plumage(ink, ink, "#ff8629", "#bf5d22", "#5069a3",
      { ...tit, cheek: "#ffe7aa", scale: 1, nape: ivory, shoulder: "#476692" }),
    marsh_tit: plumage(ink, "#bda787", ivory, "#967c60", "#896b51",
      { ...tit, scale: .9, gape: 1.5 }),
    azure_winged_magpie: plumage(ink, "#e2d4c0", "#f1e0c4", "#b7a694", "#40a6ff",
      { scale: 1.1, tail: 24, bill: 13, cheek: white }),
    vinous_throated_parrotbill: plumage("#b95830", "#eaab65", "#ffc889", "#c57641", "#a8512e",
      { scale: .92, bill: 10.5, gape: 2.5, hook: true, tail: 21, beak: "#663824" }),
    long_tailed_tit: plumage(white, ivory, "#ffe9da", "#ac765d", ink,
      { scale: .86, tail: 29, bill: 10, shoulder: "#d29a80", bar: white }),
    large_billed_crow: plumage("#293248", ink, "#26283b", "#2f3955", "#1d2137",
      { scale: 1.22, gape: 3.2, bill: 15.5, hook: true, legs: ink, tail: 18 }),
    eurasian_nuthatch: plumage("#6b8eaa", white, "#e99a51", "#6c8eac", "#4a708b",
      { mask: ink, tail: 13, bill: 15, gape: 1.4, low: true }),
    oriental_greenfinch: plumage("#8c8d23", "#a7a139", "#beb524", "#8d8b22", "#463636",
      { bar: "#ffdc27", train: "#e8bc25", gape: 2.6, beak: "#f0bf8f" }),
    coal_tit: plumage(ink, ink, ivory, "#71746a", "#504b46",
      { ...tit, nape: white, bar: white, bands: 2, crest: 2, scale: .88 }),
    japanese_pygmy_woodpecker: plumage(cocoa, "#9d7356", ivory, "#76584b", "#473238",
      { ...woodpecker, scale: .93, bill: 13, bar: ivory, bands: 3, brow: ivory }),
    eurasian_jay: plumage("#d5a180", "#dfb291", "#e2ae91", "#bd8669", ink,
      { scale: 1.13, moustache: ink, shoulder: "#48acff", bar: "#63bdf5", bands: 2, bill: 13 }),
    brambling: plumage("#34313b", "#48434a", ivory, "#472f26", "#3d3132",
      { bib: "#f58030", shoulder: "#ff973c", bar: white, gape: 2.5, beak: "#deaa60" }),
    yellow_throated_bunting: plumage("#58362f", ink, ivory, "#bb6e34", cocoa,
      { brow: "#ffda28", bib: "#ffd11b", cheek: honey, crest: 4, bar: "#ffb667", gape: 2.3 }),
    warbling_white_eye: plumage("#a2b922", "#a0b82f", "#fff0c9", "#89a624", "#628535",
      { ring: white, bib: "#fdd829", scale: .86, gape: 1.4 }),
    carrion_crow: plumage("#222533", "#2b2c39", "#302e3a", "#343341", "#242331",
      { scale: 1.17, low: true, gape: 2.2, bill: 14.5, legs: ink, tail: 18 }),
    great_spotted_woodpecker: plumage(ink, ivory, ivory, ink, ink,
      { ...woodpecker, shoulder: white, nape: cherry, rump: cherry, bar: ivory }),
    gray_headed_woodpecker: plumage("#8d9995", "#b7bab1", "#d8d6ae", "#7a9040", "#557443",
      { ...woodpecker, cheek: null, mask: null, moustache: ink, forehead: cherry }),
    white_backed_woodpecker: plumage(cherry, white, ivory, white, ink,
      { ...woodpecker, bar: white, bands: 3, spots: "#5b403a", rump: "#db6150" }),
    ring_necked_pheasant: plumage("#136c55", "#225257", "#b54831", "#c87028", "#963512",
      { scale: 1.18, collar: white, ring: cherry, tail: 30, train: "#b56327", stance: 2, bar: "#ffb444",
        bands: 3, spots: cocoa, beak: "#edce8e" }),
    white_cheeked_starling: plumage("#48444a", "#37333a", "#ada69c", "#69605c", "#413c43",
      { scale: 1.07, cheek: white, beak: "#ff9629", legs: "#f08b32", tail: 14, bill: 13 }),
    bull_headed_shrike: plumage("#be6230", ivory, "#f5cc8e", "#8997a3", "#413738",
      { mask: ink, shoulder: white, hook: true, tail: 19 }),
    pale_thrush: plumage("#807773", "#968b80", white, "#7a7166", "#655854",
      { ...thrush, flank: rust }),
    naumanns_thrush: plumage("#886048", "#a16a43", ivory, "#91613a", "#724832",
      { ...thrush, brow: "#f3a363", flank: "#cf5c2f", spots: rust, bar: "#db813c" }),
    dusky_thrush: plumage("#493934", "#634037", white, "#6c4033", "#a14922",
      { ...thrush, brow: ivory, cheek: cocoa, spots: "#483431" }),
    gray_backed_thrush: plumage(slate, "#91a4b3", white, "#768795", "#586674",
      { ...thrush, flank: "#f08430" }),
    whites_thrush: plumage("#b57a38", "#ddac6b", "#f6d199", "#c18442", "#97612e",
      { ...thrush, bar: cocoa, bands: 3, spots: "#513120" }),
    chinese_grosbeak: plumage(ink, ink, "#c7a886", "#9c7a5e", "#3b343b",
      { bill: 13, gape: 3.3, beak: honey, shoulder: ink, bar: white, scale: 1.05 }),
    hawfinch: plumage("#b75527", "#df8941", "#f1c198", "#8f796d", "#453844",
      { bill: 13, gape: 3.4, beak: "#c5b7a5", collar: "#a9aab0", bib: ink, shoulder: ivory, tail: 14 }),
    rustic_bunting: plumage("#36252b", "#502e25", ivory, "#974422", "#723325",
      { brow: white, bib: rust, crest: 2.5, bar: ivory, beak: "#d09d79" }),
    meadow_bunting: plumage("#999da1", "#c9c4b5", "#efa666", "#b04d26", "#78412a",
      { mask: ink, moustache: ink, tail: 19, bar: "#e39353" }),
    black_faced_bunting: plumage("#908641", "#b2a447", "#e8d34e", "#966530", "#694c30",
      { mask: ink, bar: "#dbac51", bands: 2 }),
    eurasian_wren: plumage("#94542e", "#bd7643", "#e6a76e", "#a65327", cocoa,
      { scale: .88, raised: true, tail: 13, gape: 1.4, brow: ivory, bar: "#da8343", bands: 3 }),
    goldcrest: plumage(ink, "#acb285", ivory, "#7b9838", "#485936",
      { scale: .83, stripe: "#ffcd1b", bar: white, bill: 10.5, gape: 1.2 }),
    yellow_browed_warbler: plumage("#879447", "#a1aa56", "#ffffc5", "#889b32", "#506b33",
      { scale: .86, brow: "#fff871", bar: ivory, bands: 2, mask: cocoa, gape: 1.3 }),
    eastern_crowned_warbler: plumage("#566730", "#99a653", ivory, "#839439", "#546b34",
      { scale: .9, stripe: "#e6ea93", brow: ivory, rump: "#ffdb36", gape: 1.4, low: true }),
    barn_swallow: plumage("#133b80", "#263555", white, "#17396d", "#172341",
      { low: true, forehead: cherry, bib: rust, fork: true, tail: 24, bill: 10 }),
    black_naped_oriole: plumage("#ffda1e", "#ffce1e", "#ffc720", "#ffda1c", ink,
      { scale: 1.09, mask: ink, nape: ink, bar: honey, bill: 13, beak: "#e6744a" }),
    oriental_dollarbird: plumage("#293854", "#29364c", "#126c93", "#117990", "#18344d",
      { scale: 1.11, shoulder: "#46cbff", beak: cherry, gape: 2.7, hook: true }),
    eurasian_kestrel: plumage("#8593a6", "#aeadab", "#ffe0af", "#ae4f27", "#8a3b25",
      { scale: 1.12, hook: true, moustache: ink, cere: honey, legs: honey, spots: cocoa, tail: 21, train: ink }),
    white_wagtail: plumage(ink, white, white, slate, ink,
      { cheek: white, forehead: white, bib: ink, bar: white, tail: 25, wag: true, stance: 2, gape: 1.5 }),
    common_kingfisher: plumage("#1196c5", "#15689f", "#ff8a2d", "#00acc8", "#145d95",
      { cheek: "#f17825", bib: white, tail: 12, bill: 18, legs: rust, stripe: "#4bd9e0" }),
    eastern_spot_billed_duck: plumage("#534334", "#dbc899", "#c7a078", "#8c6442", "#674635",
      { ...duck, mask: ink, spots: cocoa, tip: honey }),
    mallard: plumage("#14894e", "#105e44", "#e4ddd2", "#b79f90", "#635d5d",
      { ...duck, collar: white, bib: cocoa, beak: honey, train: ink }),
  };

  // Model axes are rostral, lateral and vertical. Pitch turns the entire head,
  // including eye glints and bill, around the same pivot during a sip.
  function part(g, scale, dx, dy, pitch, x, y, z) {
    const cos = Math.cos(pitch), sin = Math.sin(pitch);
    function point(f, l, h) {
      const a = f * cos + h * sin;
      return [(x + a*dx - l*dy)*scale, (y + a*dy + l*dx)*scale, (z + h*cos - f*sin)*scale];
    }
    return {
      ball(f,l,h,r,color,height = r) {
        const [px,py,pz] = point(f,l,h);
        g.ball(px,py,pz,r*scale,r*scale,height*scale,color);
      },
      line(f,l,h, F,L,H, r,R,color) {
        const [px,py,pz] = point(f,l,h), [qx,qy,qz] = point(F,L,H);
        g.stick(px,py,pz,qx,qy,qz,r*scale,R*scale,color);
      },
      dot(f,l,h,r,color) {
        const [px,py,pz] = point(f,l,h);
        g.dot(px,py,pz,r*scale,color);
      },
    };
  }

  function head(p, b, sleep) {
    const { ball, line, dot } = p;
    ball(0,0,0,8.2,b.face);
    ball(-.45,0,2.3,8,b.cap,6.5);
    if (b.crest) {
      line(-1,0,6, -6,0,7+b.crest, 3.7,.65,b.cap);
      line(-3,0,4, -9,0,4+b.crest, 3,.55,b.cap);
    }
    if (b.nape) line(-7.6,0,1, -4,0,7.1, 2.8,2.6,b.nape);
    if (b.stripe) line(-5,0,7.1, 4.5,0,7.7, 2.2,2.1,b.stripe);
    if (b.forehead) ball(5.8,0,5.4,3,b.forehead);
    for (const s of sides) {
      if (b.cheek) dot(-.45,s*5.6,-.55,4.7,b.cheek);
      if (b.fleck) dot(-1.35,s*9.1,-.3,2,b.fleck);
      if (b.moustache) line(6,s*4.6,.7, 2.7,s*7.1,-4.4, 1.3,1.9,b.moustache);
      if (b.mask) {
        line(-5,s*6.4,1.9, 1,s*8,2.2, 1.5,1.9,b.mask);
        line(1,s*8,2.2, 7,s*4,1.8, 1.9,1.4,b.mask);
      }
      if (b.brow) line(-4,s*6.5,4.7, 5,s*4.9,5.4, 1.5,1.5,b.brow);
      if (sleep) {
        line(2,s*8.8,2.1, 6,s*5.9,2.1, .8,.8,ink);
      } else {
        if (b.ring) dot(2.2,s*2.7,1.35,5.6,b.ring);
        dot(3.25,s*4.38,1.92,3.9,"#110f20");
        dot(4.45,s*6.65,3.84,1.16,white);
      }
      if (b.duck) line(6,s*1.45,-.5, b.bill,s*1.4,-1.3, 1.9,1.55,b.beak);
    }
    if (!b.duck) line(7,0,0, b.bill,0,-1, b.gape+.65,b.hook ? 1.45 : .72,b.beak);
    if (b.tip) ball(b.bill,0,-1.3,2.3,b.tip,1.2);
    if (b.cere) ball(7,0,1.7,1.5,b.cere);
    if (b.hook) line(b.bill,0,-1, b.bill-.7,0,-3.6, 1.4,.6,b.beak);
  }

  function wing({line,dot}, b, s, frame) {
    if (frame !== null) {
      // Flap about the shoulder. The outer primaries trail the wrist.
      const angle = [1.07,.23,-.54,-.07][frame], reach = Math.cos(angle), rise = Math.sin(angle);
      const wrist = 5 + 9*reach, z = 3 + 9*rise;
      line(2,s*5,3, 2,s*wrist,z, 4.5,4.1,b.back);
      line(-5,s*5,2, -4,s*(wrist-1),z-1, 4,3.9,b.wing);
      for (let j=0; j<5; j++) {
        const length = 14 - j*2.1, tip = z + length*rise - (frame===3 ? 3 : 0);
        line(2-j*1.8,s*(wrist-1),z, -1-j*3.1,s*(wrist+length*reach),tip,
          2.8,1.05,j===1 && b.bar || b.wing);
      }
      if (b.shoulder) line(-2,s*wrist,z+2, 1,s*(wrist-4),z+3, 3.5,3.3,b.shoulder);
      return;
    }
    line(-2,s*6.25,2.7, -14,s*4.6,-2.4, 5,1.4,b.wing);
    line(-1,s*5.55,5.3, -7,s*5.5,3.8, 3.5,1.7,b.back);
    if (b.shoulder) {
      dot(-2.1,s*7.65,4.75,3.45,b.shoulder);
      dot(-5,s*7.3,3.25,2.95,b.shoulder);
    }
    if (b.bar) {
      // Curve each stripe over the closed wing, across both its upper and
      // outer faces so that the pattern survives the steeper view.
      const n = b.bands || 1;
      for (let j=0; j<n; j++) {
        const f = n===1 ? -7 : -4.2 - j*6.8/(n-1);
        const l = s*(9.45+f*.32), h=9+f*.61, r=n>2 ? .85 : 1.12;
        line(f-.4,s*(6.5+f*.15),h+.75, f,l,h,r,r,b.bar);
        line(f,l,h, f-1,s*(12.35+f*.42),3.1+f*.31, r,.9,b.bar);
      }
    }
  }

  function draw(g, actor, species, now) {
    const b = patterns[species.key];
    const {action, since} = actor, timing = ORNIS.manifest.animations[action];
    const frame = Math.floor(Math.max(0,now-since) * timing.fps / 1000) % timing.count;
    const fly = action==="fly", sleeping = action==="sleep", preen = action==="preen";
    const sip = action==="drink", dip = sip ? [0,1,.34][frame] : action==="peck" ? frame : 0;
    const bob = action==="idle" ? frame*.8 : action==="move" ? [0,.45,1.2,.45][frame] : 0;
    let [dx,dy] = actor.flip ? [-.98,.199] : [.98,.199];
    if (g.heading && (fly || action==="move")) [dx,dy] = g.heading;
    else if (g.forward && (sip || actor.slot!=null && !actor.escape)) [dx,dy] = g.forward;
    const z = (fly ? 14 : 11.3 + (b.stance || 0)) + bob*.45 - (sleeping ? 2.2 : 0);
    const {scale} = b;
    // Lean over the lip without sliding the toes off the perch.
    const lean = dip * (sip ? 4.7 : 2);
    const body = part(g,scale,dx,dy,.23*dip,lean*dx,lean*dy,z);
    const legs = dip ? part(g,scale,dx,dy,0,0,0,z) : body;
    const {ball,line} = body;
    const stride = action==="move" ? [0,3,0,-3][frame] : 0;
    const tailZ = b.raised ? 14 : b.brace ? 2-z : fly ? 0 : -5+dip+(b.wag ? bob*6 : -bob);
    for (const s of sides) {
      if (!fly && !sleeping) {
        const foot = -z+1+Math.max(0,s*stride*.5);
        legs.line(lean-1,s*3,-3, s*stride,s*3,foot, 1.3,1,b.legs);
        legs.line(s*stride-1,s*3,foot, s*stride+3,s*3.5,foot, 1,.84,b.legs);
        if (b.duck) legs.ball(2+s*stride,s*3.5,foot,2.7,b.legs,1);
      }
      const taper = b.tail>=26;
      line(-5,s*1.5,0, -b.tail,s*(b.fork ? 6 : b.fan ? 2.5 : taper ? .9 : 1.5),tailZ,
        2.8,b.fork ? .7 : b.fan ? 2.4 : taper ? .95 : 1.3,b.train || b.wing);
    }
    ball(1.9,0,.25,9.75,b.breast,8.95);
    ball(-2.65,0,2,8.1,b.back,7.1);
    if (b.duck) {
      line(-8,0,-.7, 4,0,-.7,7.7,8.3,b.breast);
      ball(-6,0,1.4,8.8,b.back,6.4);
    } else if (b.low) ball(-5,0,1,7.6,b.back,6.4);
    if (b.rump) ball(-7,0,-3.8,4.2,b.rump);
    body.dot(3.45,0,.75,8.85,b.breast);
    if (b.bib) {
      ball(8.5,0,3.2,5.3,b.bib);
      body.dot(10.1,0,3.9,4.45,b.bib);
    }
    if (b.tie) line(11,0,4, 8,0,-5, 2,1.4,b.tie);
    if (b.collar) ball(b.duck ? 8 : 5.8,0,6.2,8.15,b.collar,2.55);
    for (const s of sides) {
      if (b.flank) body.dot(4,s*6.1,-1,4.95,b.flank);
      if (b.spots) for (let i=0;i<3;i++) {
        const f=11.5-i*1.7, l=s*(4+i*2.35);
        line(f,l,2-i, f-.7,l,-1.4-i, 1.1,.64,b.spots);
      }
      wing(body,b,s,fly ? frame : null);
    }
    const turn = preen ? [1.5,2.26,1.97][frame] : sleeping ? .75 : 0;
    const cos = Math.cos(turn), sin = Math.sin(turn);
    const reach = sip ? 9.5/scale+7.3 : 13;
    const perched = b.duck ? 10 : b.low ? 9 : 6.7;
    const f = preen ? 2 : sleeping ? 3 : fly ? 10 : perched*(1-dip)+reach*dip;
    const l = preen ? 4 : 0;
    const rest = fly ? 5 : sleeping ? 7 : b.low ? 8 : 11.8+bob*.55;
    const pitch = preen ? .6 : sleeping ? .45 : -.19 + dip*(sip ? 1.23 : 1.05);
    const contact = b.bill*Math.sin(pitch) + Math.cos(pitch) - (sip ? (g.waterDrop ?? 6)/scale : 0);
    const height = z + rest + dip*(contact-z-rest);
    head(part(g,scale,dx*cos-dy*sin,dy*cos+dx*sin,pitch,f*dx-l*dy,f*dy+l*dx,height), b, sleeping);
  }
  return Object.freeze({ draw });
})();
