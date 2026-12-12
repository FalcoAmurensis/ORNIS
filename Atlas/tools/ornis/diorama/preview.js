  // Only inserted into the offline study. Start on a reproducible plate,
  // then hand back to the regular Atlas world and animation clock.
  Promise.all([BirdArt.ready,OrnisTerrain.ready]).then(()=>{
    worldStyle={seed:802,overrides:{
      tree_sparrow:"grove",brown_eared_bulbul:"riverbank",
      japanese_tit:"pine",varied_tit:"broadleaf",
    }};
    rebuildIsland(worldStyle.seed);
    allocate();
    env=AtlasEnvironment.state(new Date(2026,3,12,12),{kind:"clear"},{bloomStage:"full"});
    drawTerrain();
    const random=rng(802);
    const cast=seedKeys.slice(0,4).map((key,i)=>{
      const p=guestAt({i:byKey.get(key),source:"demo",id:key},[0,1,3,4][i],[0,805,1170,0][i],8000,random);
      positionGuest(p,p.arrived,false);
      positionGuest(p,2300,false);
      p.since=[1870,1805,2170,1760][i];
      return p;
    });
    for (const [j,key] of seedKeys.slice(0,4).entries()) {
      const i=byKey.get(key);
      const sites=homeCells[i].filter(p=>p.r<.85 && p.r>.48 && canStand(i,p.x,p.y) &&
        !sceneProps.some(b=>Math.hypot(b.x-p.x,b.y-p.y)<29));
      if (!sites.length) continue;
      const {x,y}=sites[Math.floor(random()*sites.length)];
      cast.push({i,kind:"ambient",x,y,flip:x>cx,action:["move","idle","peck","preen"][j],alpha:1,since:1700});
    }
    $("studio-lab").click();
    renderMap(2300,2300,cast.sort((a,b)=>a.y-b.y));
    $("lab-hold").click();
    // This file has its own clock. Resume from the captured frame with the
    // same plantings and actors. The normal Atlas never pauses its live feed.
    visitors=cast.filter(p=>p.slot!=null);
    residents=cast.filter(p=>p.kind==="ambient");
    for(const [i,a] of residents.entries()) {
      a.expires=17500+i*2800;
      a.until=a.action==="move"?2300:3200+i*650;
    }
    nextSpawn=4900;
    let ms=2300,last=performance.now();
    function previewTick(now) {
      if (!DioramaLab.active) {
        visitors=[];residents=[];replayQueue=[];nextSpawn=nextRound=0;
        owners=null;dirty=true;worldChanged=true;env=null;
        requestAnimationFrame(animationLoop);
        return;
      }
      if (!DioramaLab.held) {
        ms+=clamp(now-last,0,100);
        renderMap(ms,ms);
      }
      last=now;
      requestAnimationFrame(previewTick);
    }
    requestAnimationFrame(previewTick);
    // End study entry.
  });
