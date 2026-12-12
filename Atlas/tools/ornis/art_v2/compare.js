(async () => {
  "use strict";
  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const tabButtons = all("nav button"), seasonButtons = all("#season button");
  const maps = all(".map"), closeups = all(".specimen");
  const state = {season:0, light:"day", layout:0, bloom:"full", seconds:0};
  let tab="maps", running=!matchMedia("(prefers-reduced-motion: reduce)").matches;
  let selected=0, movieTime=0, frame=0, lastDraw=-1;
  const names={idle:"대기",move:"이동",sleep:"수면",drink:"물 마시기",peck:"쪼기",preen:"깃 다듬기",fly:"비행"};
  const action=()=>$("action").value;
  const both=await Promise.all(JSON.parse($("pages").textContent).map(page=>new Promise((resolve,reject)=>{
    const box=document.createElement("iframe");
    box.hidden=true;
    box.onload=()=> {
      const ready=box.contentWindow.studyReady;
      if (!ready) reject(new Error("지도 모듈 로드 오류"));
      else ready.then(resolve,reject);
    };
    box.srcdoc=page;
    document.body.append(box);
  })));
  $("pages").remove();
  const {species,animations}=both[0], world=both[1].world;
  document.querySelector('[data-tab="world"]').textContent="월드 "+Object.keys(world.assets).length;
  const item=()=>species[selected];
  function draw(canvas, image, rect) {
    const [,,w,h]=rect;
    if(canvas.width!==w) canvas.width=w;
    if(canvas.height!==h) canvas.height=h;
    const g=canvas.getContext("2d");
    g.clearRect(0,0,w,h);
    g.imageSmoothingEnabled=false;
    g.drawImage(image,...rect,0,0,w,h);
  }
  function paintMap() {
    both.forEach((art,i)=>{
      const surface=art.paint(state);
      maps[i].getContext("2d").drawImage(surface,0,0);
    });
  }
  function paintBird() {
    const spec=animations[action()];
    frame=Math.floor(movieTime*spec.fps)%spec.count;
    $("frame").value=(frame+1)+" / "+spec.count;
    if(lastDraw===frame) return;
    both.forEach((art,i)=>draw(closeups[i].querySelector(".sprite"),art.illustrations.birds,item().frames[action()][frame]));
    lastDraw=frame;
  }
  function play(on) {
    running=on;
    $("motion").textContent=on?"일시 정지":"재생";
  }
  function selectBird(i) {
    selected=i;
    $("ko").textContent=item().ko;
    $("latin").textContent=item().scientific;
    $("marks").textContent=item().field_marks;
    both.forEach((art,j)=>draw(closeups[j].querySelector(".portrait"),art.illustrations.birds,item().frames.portrait[0]));
    for(const b of $("roster").children) b.setAttribute("aria-pressed",+b.dataset.index===i);
    movieTime=0; lastDraw=-1;
    const still=animations[action()].count===1;
    $("motion").disabled=$("previous").disabled=$("next").disabled=still;
    paintBird();
  }
  function pairedPortrait(b) {
    const button=document.createElement("button");
    const group=document.createElement("div"), name=document.createElement("span");
    button.className="sample"; group.className="group";
    name.textContent=b.ko;
    button.dataset.index=b.index;
    both.forEach(art=>{
      const portrait=document.createElement("canvas");
      draw(portrait,art.illustrations.birds,b.frames.portrait[0]);
      group.append(portrait);
    });
    button.append(group,name);
    button.onclick=()=>{
      if(tab!=="birds" && $("search").value) {
        $("search").value="";
        $("search").oninput();
      }
      if(tab!=="birds") setTab("birds");
      selectBird(b.index);
      scrollTo({top:0,behavior:"instant"});
    };
    return button;
  }
  function paintWorld() {
    const season=world.seasons[state.season], filter=$("filter").value;
    const grid=$("catalogue");
    grid.replaceChildren();
    let count=0, hidden=0;
    function add(name,size,key,bloomRect) {
      const cell=document.createElement("article"), pair=document.createElement("div");
      cell.className="asset"; pair.className="group";
      if(key) cell.dataset.key=key;
      for(const art of both) {
        const asset=art.world.assets[key];
        const rect=bloomRect ?? (asset && asset.visibility[season]!=="hidden" && asset.frames[season]);
        if(rect) {
          const c=document.createElement("canvas");
          draw(c,bloomRect ? art.illustrations.bloom : art.illustrations.world,rect);
          c.style.width=c.width*(c.width<=24?4:2)+"px";
          pair.append(c);
        } else {
          const ghost=document.createElement("span");
          ghost.textContent=asset ? "숨김" : "미제공"; ghost.className="placeholder"; pair.append(ghost);
        }
      }
      const h=document.createElement("h3"), small=document.createElement("small");
      small.textContent="　"+size.join(" × ");
      h.textContent=name; h.append(small);
      cell.append(pair,h); grid.append(cell);
    }
    for (const [key,asset] of Object.entries(world.assets)) {
      if(filter==="나무" ? !key.endsWith("_tree") : filter && filter!==asset.category) continue;
      const visible=asset.visibility[season]!=="hidden";
      add(asset.label,asset.size,key);
      count++;
      if(!visible) hidden++;
    }
    const bloom=state.season===0 && (!filter || filter===world.assets.cherry_tree.category);
    if(bloom) ["꽃눈","개화","만개","낙화"].forEach((name,j)=>add("벚꽃 · "+name,[48,56],null,[j%2*48,Math.floor(j/2)*56,48,56]));
    $("worldCount").textContent=count+"종"+(hidden?" · 계절 숨김 "+hidden+"종":"")+(bloom?" · 벚꽃 4단계":"");
  }
  function scene() {
    state.layout=$("layout").selectedIndex;
    state.light=$("light").value;
    state.bloom=$("blossom").value;
    $("blossom").hidden=state.season!==0;
    $("light").options[3].textContent=state.season===3?"눈":"비";
    $("conditions").textContent="시드 "+[802,0,802][state.layout]+"　/　"+seasonButtons[state.season].textContent+" · "+$("light").selectedOptions[0].textContent+"　/　1,000 × 720 px";
    if(tab==="world") paintWorld();
    if(tab==="maps") paintMap();
  }
  function setTab(id) {
    tab=id;
    for(const b of tabButtons) {
      $(b.dataset.tab).hidden=b.dataset.tab!==id;
      b.setAttribute("aria-pressed",b.dataset.tab===id);
    }
    for (const [key,which] of Object.entries({mapControls:"maps",birdControls:"birds",filter:"world",split:"maps"})) $(key).hidden=which!==id;
    $("season").hidden=id==="birds";
    $("motion").hidden=id==="world";
    $("motion").disabled=false;
    if(tab==="birds") selectBird(selected);
    else scene();
    const file={maps:"ornis_atlas",birds:"bird_asset_viewer",world:"ornis-world-assets"}[id]+".html";
    $("openA").href=($("openA").dataset.root ?? "")+file;
    $("openB").href=($("openB").dataset.root ?? "art-v2/")+file;
  }
  for(const b of tabButtons) b.onclick=()=>setTab(b.dataset.tab);
  seasonButtons.forEach((button,i)=>button.onclick=()=>{
    state.season=i;
    seasonButtons.forEach((b,j)=>b.setAttribute("aria-pressed",i===j));
    scene();
  });
  for (const id of ["layout","light","blossom","filter"]) $(id).onchange=scene;
  $("motion").onclick=()=>play(!running);
  $("split").onclick=()=>{
    const split=$("plates").classList.toggle("wipe");
    $("ratio").hidden=$("divider").hidden=!split;
    $("split").setAttribute("aria-pressed",split);
    $("split").textContent=split?"나란히":"겹쳐 보기";
  };
  $("ratio").oninput=()=>$("plates").style.setProperty("--split",$("ratio").value+"%");
  function drag(e) {
    const el=$("plates");
    if(!el.classList.contains("wipe"))return;
    if(e.type==="pointerdown") el.setPointerCapture(e.pointerId);
    if(!el.hasPointerCapture(e.pointerId)) return;
    const box=el.getBoundingClientRect();
    $("ratio").value=100*(e.clientX-box.left)/box.width;
    $("ratio").oninput();
  }
  $("plates").onpointerdown=$("plates").onpointermove=drag;
  for (const [key,name] of Object.entries(names)) $("action").add(new Option(name,key));
  $("action").onchange=()=>selectBird(selected);
  $("size").onchange=()=>closeups.forEach(el=>el.classList.toggle("native",$("size").selectedIndex===1));
  $("search").oninput=()=>{
    const query=$("search").value.trim().toLowerCase();
    const hits=species.filter(row=>(row.ko+" "+row.scientific+" "+row.key).toLowerCase().includes(query));
    $("roster").replaceChildren(...hits.map(pairedPortrait));
    $("empty").hidden=!!hits.length;
    if(hits.length) selectBird(hits.some(b=>b.index===selected)?selected:hits[0].index);
  };
  function stepFrame(delta) {
    const {count,fps}=animations[action()];
    play(false);
    movieTime=((frame+delta+count)%count+.001)/fps;
    paintBird();
  }
  $("next").onclick=()=>stepFrame(1);
  $("previous").onclick=()=>stepFrame(-1);
  if(world.treeVariants) $("filter").add(new Option("나무","나무"));
  for(const label of new Set(Object.values(world.assets).map(a=>a.category))) $("filter").add(new Option(label,label));
  $("popular").append(...[0,2,7,3,47,49].map(i=>pairedPortrait(species[i])));
  $("roster").append(...species.map(pairedPortrait));
  setTab("maps"); play(running);
  if (location.hash==="#winter-night") {
    $("light").value="night";
    seasonButtons[3].click();
  } else if (location.hash==="#trees" && world.treeVariants) {
    $("filter").value="나무";
    setTab("world");
  }
  $("status").hidden=true;
  document.querySelector("main").hidden=false;
  let last=performance.now();
  function tick(now) {
    const dt=(now-last)/1000;
    if(dt>=1/24) {
      last=now;
      if(running && !document.hidden) {
        if(tab==="maps") {state.seconds+=Math.min(.12,dt);paintMap()}
        if(tab==="birds") {movieTime+=Math.min(.12,dt);paintBird()}
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})().catch(e=>{
  document.getElementById("status").textContent="비교 화면을 열 수 없습니다. "+e.message;
  console.error(e);
});
