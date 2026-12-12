// Only embedded in the two read-only frames of the comparison.
  // The same demo records, positions and elapsed milliseconds feed both renderers.
  const illustrations = {birds: BirdArt.image, world: new Image(), bloom: new Image()};
  illustrations.world.src = ORNIS.worldArt.png;
  illustrations.bloom.src = ORNIS.worldArt.bloomPng;
  window.studyReady = Promise.all([
    BirdArt.ready, OrnisTerrain.ready, illustrations.world.decode(), illustrations.bloom.decode(),
  ]).then(() => {
    const fixtures = [
      {seed:802, overrides:{}},
      {seed:0, overrides:{}},
      {seed:802, overrides:{
        tree_sparrow:"riverbank", brown_eared_bulbul:"pond",
        japanese_tit:"pine", varied_tit:"reedbed",
      }},
    ];
    let last, actors;
    function pose([i,x,y,action],j) {
      // Keep the first four feet on the basin's rim. Place the other
      // specimens in clear, dry patches using only the common scene layout.
      if(j>=4) {
        const labels=species.slice(0,8).map((_,k)=>labelPosition(k)).filter(Boolean);
        const candidates=homeCells[i].filter(p=>{
          const site=habitatScene.at(p.x,p.y);
          return !site.wet && site.floor!=="water_edge" && site.floor!=="paddy"
            && !labels.some(l=>Math.abs(p.x-l.x)<78 && Math.abs(p.y-13-l.y)<33)
            && !sceneProps.some(b=>Math.abs(p.x-b.x)<31 && Math.abs(p.y-b.y)<32);
        });
        const distance=p=>(p.x-x)**2+(p.y-y)**2;
        if(candidates.length) ({x,y}=candidates.reduce((a,b)=>distance(a)<distance(b)?a:b));
      }
      return {i,x,y,action,alpha:1,flip:x>cx,since:-j*150};
    }
    function paint({season,light,layout,seconds,bloom}) {
      const key=[season,light,layout,bloom].join("/");
      if (last!==key) {
        worldStyle=fixtures[layout];
        rebuildIsland(worldStyle.seed);
        allocate();
        const hour=light==="night"?22:light==="dusk"?[19,20,18,17][season]:12;
        const date=new Date(2026,[3,6,9,0][season],12,hour,light==="dusk"?20:0);
        const weather={kind:light==="weather"?(season===3?"snow":"rain"):"clear",windMps:3};
        env=AtlasEnvironment.state(date,weather,{bloomStage:bloom,snowStage:weather.kind==="snow"?"deep":"none"});
        drawTerrain();
        actors=[
          [0,427,273,"drink"], [2,609,391,"idle"], [1,465,437,"idle"], [7,569,271,"preen"],
          [0,748,488,"peck"], [1,300,472,"idle"], [2,256,224,"move"], [7,435,220,"idle"],
        ].map(pose).sort((a,b)=>a.y-b.y);
        last=key;
      }
      const ms=Math.round(seconds*1000);
      renderMap(ms,ms,actors);
      return canvas;
    }
    return {paint, illustrations, species, animations:ORNIS.manifest.animations, world:ORNIS.worldArt.manifest};
  });
