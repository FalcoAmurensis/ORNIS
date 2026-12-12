/* Mounted only inside the development comparison. Keep the original map
   available as the fifth view and release all depth buffers on exit. */
window.DioramaLab = (() => {
  "use strict";
  const {configs,pipeline}=DioramaRenderer;
  const width=DioramaRaster.W*2,height=DioramaRaster.H*2;
  const views=Object.keys(configs);
  let root,stage,map,renderer,current,legacy,mode,held,stats;
  const pane=id=>root.querySelector('[data-pane="'+id+'"]');
  const byId=id=>root.querySelector("#lab-"+id);
  const button=id=>root.querySelector('[data-view="'+id+'"]');
  const icons={
    pause:"M5 4h5v16H5zm9 0h5v16h-5z", play:"M6 3l15 9-15 9z",
    save:"M11 3h2v10l4-4 1.4 1.4L12 17l-6.4-6.6L7 9l4 4zM4 17h2v2h12v-2h2v4H4z",
    close:"M6 4.6 12 10.6 18 4.6 19.4 6 13.4 12 19.4 18 18 19.4 12 13.4 6 19.4 4.6 18 10.6 12 4.6 6z",
  };
  const icon=key=>'<svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="'+icons[key]+'"/></svg>';
  const style=`
    #lab{position:absolute;inset:0;display:grid;grid-template-rows:auto minmax(0,1fr) auto;
      background:#e6e5da;color:#24372e;--paper:#f7f5eb;--pine:#275842;--line:#d9dacf;font:13px/1.4 "Segoe UI","Malgun Gothic",sans-serif}
    #lab header,#lab footer,#lab nav,#lab button,#lab .lab-actions,#lab .lab-name,#lab figcaption{display:flex;align-items:center}
    #lab header,#lab footer{justify-content:space-between;background:#fffef8;padding:13px 22px;gap:10px;flex-wrap:wrap}
    #lab header{border-bottom:1px solid var(--line)}
    #lab .lab-name{gap:12px;font-size:15px;font-weight:600}
    #lab .lab-name b{font:normal 23px/1 Georgia,serif;letter-spacing:2px;border-right:1px solid #caccbf;padding-right:13px}
    #lab nav{gap:3px;background:#edeee5;padding:4px;border-radius:9px}
    #lab button{font-size:13px;font-weight:600;border:0;border-radius:6px;gap:6px;justify-content:center;min-width:34px;height:34px;padding:6px 13px}
    #lab button:hover{background:#e2e5d8}
    #lab nav button{font-variant-numeric:tabular-nums}
    #lab button[aria-pressed=true],#lab-save{background:var(--pine);color:white}
    #lab #lab-save:hover{background:#183e2d}
    #lab .lab-actions{gap:7px}
    #lab [hidden]{display:none!important}
    #lab #lab-close{padding:5px}
    #lab-grid{min-height:0;display:grid;gap:2px;grid-template:repeat(2,minmax(0,1fr))/repeat(2,minmax(0,1fr))}
    #lab-grid.single{grid-template:100%/100%}
    #lab figure{margin:0;background:var(--paper);position:relative;min-width:0;min-height:0;isolation:isolate}
    #lab figure[data-pane=old]{background:white}
    #lab figcaption{position:absolute;top:15px;left:18px;font:600 12px/1.2 "Segoe UI",sans-serif;color:#57645a;gap:10px;pointer-events:none}
    #lab figcaption b{padding:5px 9px;border-radius:4px;background:#dbe8d5;color:#254c38;letter-spacing:.6px}
    #lab [data-pane^=B] b{background:#f0e3cb;color:#86541e}
    #lab .lab-angle{font-weight:400;padding-left:9px;border-left:1px solid #b1baaa}
    #lab canvas{display:block;width:100%;height:100%;object-fit:contain;image-rendering:pixelated}
    #lab-grid:not(.single) canvas{cursor:zoom-in}
    #lab-grid.single canvas{cursor:zoom-out}
    #lab .lab-download{position:absolute;right:13px;bottom:10px;background:#fffef890;color:#697263;border:1px solid #d9dacf;padding:5px}
    #lab footer{border-top:1px solid var(--line);font-size:12px;font-variant-numeric:tabular-nums;color:#54645c;padding-block:10px}
    #lab-metrics{font-family:Consolas,monospace}
    #lab #lab-borders{height:25px;font-size:12px;border:1px solid var(--line);padding:3px 10px}
    #lab-density{display:flex;align-items:center;gap:3px}
    #lab #lab-density button{height:25px;font-size:12px;padding:3px 9px}
    #lab #lab-density button:first-of-type{margin-left:6px}
    #lab footer span{white-space:pre}
    @media(max-width:1120px){#lab footer span{display:none}}
    @media(max-width:1030px){#lab .lab-name span{display:none}#lab header,#lab footer{padding:8px 12px}#lab button{padding:5px 9px}#lab .lab-name b{border:0;padding:0}}
    @media(max-width:740px){#lab nav{order:3;width:100%}#lab nav button{flex:1;padding:4px 2px}
      #lab figcaption{top:7px;left:7px;font-size:10px;gap:4px}#lab figcaption span,#lab footer span{display:none}
      #lab .lab-download{right:6px;bottom:6px}#lab footer{font-size:10px}#lab header{gap:5px}}
  `;
  function open(host,canvas,leave) {
    stage=host; map=canvas;
    renderer=pipeline();
    root=document.createElement("div");
    root.id="lab";
    root.innerHTML=`<style>${style}</style>
      <header>
        <div class="lab-name"><b>ORNIS</b><span>Terrarium</span></div>
        <nav aria-label="비교 화면">${["grid",...views,"old"].map((id,i)=>
          '<button data-view="'+id+'" title="단축키 '+i+'">'+({grid:"2 × 2",old:"기존"}[id]||id)+'</button>').join("")}</nav>
        <div class="lab-actions">
          <button id="lab-hold" title="표시된 프레임 고정 (Space)">${icon("pause")}화면 고정</button>
          <button id="lab-save">${icon("save")}PNG 저장</button>
          <button id="lab-close" aria-label="비교 닫기" title="닫기 (Esc)">${icon("close")}</button>
        </div>
      </header>
      <div id="lab-grid">${views.map(id=>`<figure data-pane="${id}">
        <canvas width="${width}" height="${height}" aria-label="${id}"></canvas>
        <figcaption><b>${id}</b><span>${id[0]==="A"?"Circular Diorama":"Organic Island Diorama"}</span>
        <span class="lab-angle">${configs[id].pitch}°</span></figcaption>
        <button class="lab-download" title="${id} PNG 저장" aria-label="${id} PNG 저장">${icon("save")}</button>
      </figure>`).join("")}<figure data-pane="old" hidden></figure></div>
      <footer><output id="lab-scene"></output>
        <div id="lab-density" role="group" aria-label="장식 밀도">장식 밀도
          <button data-density="low" aria-pressed="true">낮음</button>
          <button data-density="medium" aria-pressed="false">중간</button>
          <button data-density="full" aria-pressed="false">높음</button>
        </div>
        <button id="lab-borders" aria-pressed="false">영토선</button>
        <span id="lab-format"></span><output id="lab-metrics"></output></footer>`;
    stage.append(root);
    pane("old").append(map);
    for(const id of views) {
      pane(id).querySelector("canvas").onclick=()=>select(mode==="grid"?id:"grid");
      pane(id).querySelector("button").onclick=()=>save(id);
    }
    for (const b of root.querySelectorAll("[data-view]")) b.onclick=()=>select(b.dataset.view);
    byId("close").onclick=leave;
    byId("save").onclick=()=>save(mode);
    byId("hold").onclick=hold;
    const levels=root.querySelectorAll("[data-density]");
    for(const option of levels) option.onclick=()=>{
      if (option.getAttribute("aria-pressed")==="true") return;
      for(const b of levels) b.setAttribute("aria-pressed",b===option);
      if (current) draw();
    };
    byId("borders").onclick=e=>{
      const b=e.currentTarget;
      b.setAttribute("aria-pressed",b.getAttribute("aria-pressed")!=="true");
      if(current) draw();
    };
    select("grid");
    button("grid").focus();
  }
  function select(id) {
    mode=id;
    byId("borders").hidden=id==="old";
    byId("density").hidden=id==="old";
    stats={at:performance.now(),total:0,n:0};
    byId("grid").classList.toggle("single",id!=="grid");
    for(const b of root.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed",b.dataset.view===id);
    for(const name of [...views,"old"]) pane(name).hidden=name!==id && !(id==="grid" && name!=="old");
    const size=id==="old"?map.width+" × "+map.height:id==="grid"?width*2+" × "+height*2:width+" × "+height;
    byId("format").textContent=id==="old"?"기존 테라리움   ·   "+size:"정투영   ·   Yaw 45°   ·   Roll 0°   ·   PNG "+size;
    byId("save").title=id==="grid"?"2 × 2 합본 저장 ("+width*2+" × "+height*2+")":"현재 화면 저장 ("+size+")";
    byId("metrics").textContent=held?"고정됨":"측정 중";
    if (current) draw();
  }
  function save(id) {
    if (!current) return;
    let canvas;
    if (id==="grid") {
      canvas=document.createElement("canvas");
      canvas.width=2*width;canvas.height=2*height;
      const ctx=canvas.getContext("2d");
      views.forEach((v,i)=>ctx.drawImage(pane(v).querySelector("canvas"),(i%2)*width,Math.floor(i/2)*height));
    } else canvas=pane(id).querySelector("canvas");
    const link=document.createElement("a");
    const suffix=id==="old"?"":density()+"-";
    link.download="ORNIS-"+current.seed+"-"+Math.round(current.time)+"-"+suffix+id+".png";
    canvas.toBlob(blob=>{
      if (!blob) return;
      link.href=URL.createObjectURL(blob);
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    },"image/png");
  }
  function hold() {
    if (!current) return;
    if (!held) {
      // Copy only moving actors. Static scene data and the old map canvas
      // stay referenced until resume, even when a live observation arrives.
      if(mode!=="old") legacy();
      current={...current,actors:structuredClone(current.actors)};
    }
    held=!held;
    byId("hold").innerHTML=held?icon("play")+"재생":icon("pause")+"화면 고정";
    byId("metrics").textContent=held?"고정됨":"측정 중";
    stats={at:performance.now(),total:0,n:0};
  }
  const density=()=>root.querySelector('[data-density][aria-pressed="true"]').dataset.density;
  function draw() {
    const start=performance.now();
    if (mode==="old") {
      if (!held) legacy();
    } else {
      const borders=byId("borders").getAttribute("aria-pressed")==="true";
      const level=density();
      for(const id of mode==="grid"?views:[mode]) {
        renderer.paint(pane(id).querySelector("canvas").getContext("2d"),configs[id],current,borders,level);
      }
    }
    const {env,seed,props,actors}=current;
    const text="시드 "+seed+"  ·  "+env.seasonLabel+" "+env.phaseLabel+"  ·  지물 "+props.length+"  ·  새 "+actors.length;
    if (byId("scene").textContent!==text) byId("scene").textContent=text;
    if (held) return;
    stats.total+=performance.now()-start;stats.n++;
    const elapsed=performance.now()-stats.at;
    if (elapsed>850) {
      const mem=performance.memory;
      byId("metrics").textContent=(stats.total/stats.n).toFixed(1)+" ms  ·  "+(stats.n*1000/elapsed).toFixed(1)+" FPS"+
        (mem?"  ·  JS heap "+(mem.usedJSHeapSize/1048576).toFixed(1)+" MiB":"");
      stats={at:performance.now(),total:0,n:0};
    }
  }
  function present(frame,flat) {
    if (held) return;
    current=frame;legacy=flat;
    draw();
  }
  function keydown(e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return false;
    if(e.key==="Tab") {
      const list=[...root.querySelectorAll("button")].filter(b=>b.getClientRects().length);
      list[(list.indexOf(document.activeElement)+(e.shiftKey?-1:1)+list.length)%list.length].focus();
    } else if (e.key===" " && !e.repeat) hold();
    else if (/^[0-5]$/.test(e.key)) select(["grid",...views,"old"][Number(e.key)]);
    else return false;
    e.preventDefault();
    return true;
  }
  function close() {
    stage.prepend(map);root.remove();
    root=stage=map=renderer=current=legacy=null;
    held=false;
  }
  return Object.freeze({open,close,present,keydown,get active(){return !!root;},get held(){return !!held;}});
})();
