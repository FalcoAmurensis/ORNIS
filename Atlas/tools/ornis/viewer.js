(async () => {
  await BirdArt.ready;
  const $ = id => document.getElementById(id);
  const { species, animations } = ORNIS.manifest;
  const labels = {idle:"기본",move:"이동",sleep:"수면",drink:"음수",peck:"쪼기",preen:"깃 정리",fly:"비행",portrait:"초상화"};
  const context = id => $(id).getContext("2d");
  let bird = species[0], action = "idle", frame = 0, playing = true, flipped = false;
  let tick = performance.now(), elapsed = 0, visits = [null];
  const rowByKey = new Map(species.map(row=>[row.key,row]));
  const sheet = $("sheet");
  const ctx = context("specimen");
  let landscapeUrl;
  function portrait(canvas, row) {
    const c = canvas.getContext("2d");
    c.clearRect(0, 0, canvas.width, canvas.height);
    BirdArt.draw(c, row.key, "portrait", 0, canvas.width/2, canvas.height/2, canvas.width/64);
  }
  function gallery() {
    const query = $("search").value.trim().toLowerCase();
    $("gallery").replaceChildren();
    let found = 0;
    for (const row of species) {
      if (!`${row.ko} ${row.scientific} ${row.key}`.toLowerCase().includes(query)) continue;
      const b = document.createElement("button"), pic = document.createElement("canvas");
      pic.width = pic.height = 64;
      portrait(pic,row);
      const caption = document.createElement("span"), title = document.createElement("b"), latin = document.createElement("em");
      title.textContent = row.ko; latin.textContent = row.scientific;
      caption.append(title,latin); b.append(pic,caption);
      b.dataset.key=row.key; b.setAttribute("aria-pressed",row===bird);
      b.onclick = () => select(row); $("gallery").append(b); found++;
    }
    $("count").textContent = found;
  }
  function select(row) {
    bird=row; frame=0; elapsed=0; tick=performance.now();
    $("name").textContent=row.ko; $("latin").textContent=row.scientific;
    $("marks").textContent=row.field_marks;
    identity(row);
    for(const b of $("gallery").children) b.setAttribute("aria-pressed",b.dataset.key===row.key);
    showSheet(); refresh(); paint(performance.now());
  }
  function identity(row) {
    const qa=ORNIS.qa[row.key] || {};
    const state=(title,value)=>{const span=document.createElement("span");span.textContent=title+" · "+(value||"미검수");return span;};
    $("qa").replaceChildren(state("자동 검사",qa.automatic),state("시각 검수",qa.visual));
    portrait($("face"),row);
  }
  window.addEventListener("ornis:bird-art", () => {
    for (const b of $("gallery").children) portrait(b.querySelector("canvas"),rowByKey.get(b.dataset.key));
    identity(bird);
    showSheet();
    paint(performance.now());
  });
  function refresh() {
    for (const b of $("actions").children) b.setAttribute("aria-pressed",b.dataset.action===action);
    $("play").textContent=playing?"일시 정지":"재생";
    $("frame").textContent=`${frame+1} / ${bird.frames[action].length}`;
    $("flip").setAttribute("aria-pressed",flipped); $("flip").classList.toggle("on",flipped);
    $("stage").className="stage "+$("bg").value;
    const s=Number($("scale").value), size=bird.frames[action][0][2];
    $("specimen").width=size*s; $("specimen").height=size*s;
    const stage=$("stage");
    if($("bg").value==="map"){
      if(!landscapeUrl)landscapeUrl=makeLandscape();
      stage.style.backgroundImage='url("'+landscapeUrl+'")';
      stage.style.backgroundSize=96*s+"px "+64*s+"px";
      stage.style.imageRendering="pixelated";
    }else stage.style.backgroundImage="";
    const other=rowByKey.get($("compare").value);
    $("compareNames").textContent=`${bird.ko} · ${other.ko}　/　2×`;
  }
  function showSheet() {
    const frames=bird.frames[action], size=frames[0][2];
    sheet.width=size*frames.length;sheet.height=size;
    const c=sheet.getContext("2d");
    c.imageSmoothingEnabled=false;
    frames.forEach((r,i)=>c.drawImage(BirdArt.image,...r,i*size,0,size,size));
    sheet.style.width=sheet.width*2+"px"; sheet.style.height=sheet.height*2+"px";
    $("saveSheet").href=sheet.toDataURL("image/png");
    $("saveSheet").download=bird.key+"-"+action+".png";
    $("sheetInfo").textContent=`${bird.sheets?.[action] ?? bird.key + "/" + action}　·　${sheet.width} × ${size} px　·　${animations[action].fps} fps`;
  }
  function terrain(c,w,h) {
    c.fillStyle="#acb695"; c.fillRect(0,0,w,h);
    for(let i=0;i<28;i++) {
      const x=(i*43+7)%w,y=(i*19+5)%h;
      c.fillStyle=i%2?"#99a781":"#bcc3a0";c.fillRect(x,y,4,1);c.fillRect(x+2,y-2,1,3);
    }
  }
  function makeLandscape(){
    const map=document.createElement("canvas");map.width=96;map.height=64;
    const c=map.getContext("2d");terrain(c,96,64);
    for(let x=0;x<96;x++){
      const y=12+Math.round(5*Math.sin(x*Math.PI/48)+2*Math.sin(x*Math.PI/24));
      c.fillStyle="#a4a78a";c.fillRect(x,y,1,4);
      c.fillStyle="#c7bea0";c.fillRect(x,y+1,1,2);
    }
    for(const [x,y] of [[7,38],[33,54],[71,31],[87,56]]){
      c.fillStyle="#839578";c.fillRect(x,y,5,1);c.fillRect(x+1,y-2,1,2);c.fillRect(x+3,y-1,1,2);
    }
    return map.toDataURL("image/png");
  }
  function oval(c,x,y,rx,ry,color) {
    c.fillStyle=color;
    for(let j=-ry;j<=ry;j++){
      const dx=Math.round(rx*Math.sqrt(1-(j/ry)**2));
      c.fillRect(x-dx,y+j,2*dx+1,1);
    }
  }
  function updateVisits(){
    $("place").disabled=visits.length>=8;
    $("clear").disabled=visits.length===0;
    $("bowlCount").textContent=visits.length+" / 8";
  }
  const seats=[Math.PI,0,3.82,5.60,2.36,.80,4.65,1.58];
  function bowl(now){
    const bc=context("bowl"),cx=160,cy=96,rx=96,ry=23;
    terrain(bc,320,152);
    oval(bc,cx+5,cy+15,rx+3,ry+2,"#909d81");
    oval(bc,cx,cy+9,rx-1,ry+1,"#767c67");
    oval(bc,cx,cy+5,rx,ry,"#a39b82");
    oval(bc,cx,cy,rx+1,ry,"#d1c9a6");
    oval(bc,cx,cy,rx-8,ry-5,"#5d827e");
    oval(bc,cx,cy+1,rx-11,ry-8,"#88b4aa");
    bc.fillStyle="#b2cdbb";bc.fillRect(143,88,19,1);bc.fillRect(165,90,12,1);
    const act=$("bowlAction").value;
    const occupants=visits.map((key,i)=>{
      const angle=seats[i];
      return {key:key||bird.key,index:i,x:Math.round(cx+(rx-3)*Math.cos(angle)),
        y:Math.round(cy+(ry-1)*Math.sin(angle)),flip:Math.cos(angle)>0};
    }).sort((a,b)=>a.y-b.y);
    for(const p of occupants){
      const flight=act==="fly", ownTime=now+p.index*279;
      const lift=flight?Math.round(26+3*Math.sin(ownTime/520)):0;
      oval(bc,p.x,p.y,flight?6:10,2,flight?"#9ba18a":"#858d77");
      BirdArt.draw(bc,p.key,act,Math.floor(ownTime*animations[act].fps/1000),p.x,p.y-lift,2,p.flip);
    }
  }
  function paint(now) {
    const s=Number($("scale").value), canvas=$("specimen"), [ax,ay]=animations[action].anchor;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    BirdArt.draw(ctx,bird.key,action,frame,flipped?canvas.width-ax*s:ax*s,ay*s,s,flipped);
    const cc=context("comparison");cc.clearRect(0,0,320,124);
    cc.fillStyle="#a1ab90";cc.fillRect(12,96,296,1);
    const other=rowByKey.get($("compare").value);
    [bird,other].forEach((b,i)=>BirdArt.draw(cc,b.key,"idle",Math.floor(now*animations.idle.fps/1000),83+i*151,96,2));
    bowl(now);
  }
  function step(offset) {
    const n=bird.frames[action].length;
    playing=false;frame=(frame+offset+n)%n;elapsed=0;refresh();paint(performance.now());
  }
  for(const [name,label] of Object.entries(labels)){
    const b=document.createElement("button");b.textContent=label;b.dataset.action=name;
    b.onclick=()=>{action=name;frame=0;elapsed=0;showSheet();refresh();paint(performance.now());};
    $("actions").append(b);
  }
  species.forEach(row=>$("compare").add(new Option(row.ko,row.key)));
  $("compare").value=(rowByKey.get("oriental_magpie")||species[species.length-1]).key;
  $("compare").onchange=refresh;
  $("previous").onclick=()=>step(-1);$("next").onclick=()=>step(1);
  $("play").onclick=()=>{playing=!playing;elapsed=0;tick=performance.now();refresh();};
  $("flip").onclick=()=>{flipped=!flipped;refresh();};
  $("scale").onchange=$("bg").onchange=refresh;$("search").oninput=gallery;
  $("place").onclick=()=>{if(visits.length<8){if(visits[0]===null)visits[0]=bird.key;visits.push(bird.key);}updateVisits();};
  $("clear").onclick=()=>{visits=[];updateVisits();};
  $("saveFrame").onclick=()=>{
    const rect=bird.frames[action][frame], c=document.createElement("canvas");
    c.width=rect[2];c.height=rect[3];c.getContext("2d").drawImage(BirdArt.image,...rect,0,0,c.width,c.height);
    $("saveFrame").href=c.toDataURL("image/png");$("saveFrame").download=`${bird.key}-${action}-${frame+1}.png`;
  };
  $("saveFrame").href="#frame";
  gallery();select(bird);updateVisits();
  function loop(now) {
    if(playing){
      elapsed+=Math.min(1000,now-tick)*Number($("speed").value);
      const dur=1000/animations[action].fps;
      if(elapsed>=dur){
        frame=(frame+Math.floor(elapsed/dur))%bird.frames[action].length;elapsed%=dur;
        $("frame").textContent=`${frame+1} / ${bird.frames[action].length}`;
      }
    }
    tick=now;paint(now);requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
})().catch(error=>{document.querySelector("main").prepend(error.message);console.error(error);});
