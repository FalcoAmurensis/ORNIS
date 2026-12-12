// A single live view of the Atlas scene. Only presentation preferences belong
// here. The Atlas animation loop owns the clock, observations and actors.
window.OrnisTerrarium = (() => {
  "use strict";
  const {configs,pipeline}=DioramaRenderer;
  const key="ornis.terrarium.v1";
  const terrain={A:"원형 지형",B:"자연 섬"};
  const density={low:"낮음",medium:"중간",full:"높음"};
  const sources={persistent:"영속 월드",demo:"시뮬레이션",observed:"실제 관측"};
  const width=DioramaRaster.W*2,height=DioramaRaster.H*2;
  let root,map,wasHidden,ctx,renderer,frame,options;
  const el=id=>root.querySelector("#terrarium-"+id);

  function preferences() {
    let saved;
    try {saved=JSON.parse(localStorage.getItem(key));} catch {} // Private storage or old data.
    return {
      variant:Object.keys(configs).includes(saved?.variant)?saved.variant:"B35",
      density:Object.keys(density).includes(saved?.density)?saved.density:"low",
      borders:saved?.borders===true,
    };
  }
  const paths={
    back:"M19 12H5m7-7-7 7 7 7",
    focus:"M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5",
    settings:"M3 7h5m4 0h9M3 17h9m4 0h5M12 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0m4 10a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    close:"m6 6 12 12M18 6 6 18",
    save:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  };
  const icon=name=>`<svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <path d="${paths[name]}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  function variantButton([id,{terrain:kind,pitch}]) {
    const shape=kind==="A"?'<circle r="16"/>':
      '<path d="M-14-7Q-11-14-5-13T5-15Q14-15 13-6T17 1Q18 8 9 10T-1 15Q-9 16-10 10T-17 4Q-18-1-14-7Z"/>';
    return `<button type="button" data-variant="${id}">
      <svg width="38" height="34" viewBox="-20 -16 40 34" aria-hidden="true">
        <g fill="#a97950" transform="translate(0 4) scale(1 ${Math.sin(pitch*Math.PI/180)})">${shape}</g>
        <g fill="${kind==="A"?"#8eb56b":"#54966e"}" transform="scale(1 ${Math.sin(pitch*Math.PI/180)})">${shape}</g>
      </svg>
      <span><b>${id}</b>${terrain[kind]} ${pitch}°</span></button>`;
  }

  const style=`
    #terrarium{--pine:#254f3e;--line:#d9ddcf;--pad:clamp(14px,2vw,30px);
      position:absolute;inset:0;display:grid;grid-template: auto minmax(0,1fr) auto / minmax(0,1fr) auto;
      color:#273f34;background:#f7f5eb;font:14px/1.5 "Segoe UI","Malgun Gothic",sans-serif}
    #terrarium [hidden]{display:none!important}
    #terrarium button{display:flex;align-items:center;justify-content:center;gap:7px;padding:0 13px;
      min-height:40px;font:600 13px/1.4 "Segoe UI","Malgun Gothic",sans-serif;color:var(--pine);
      border:1px solid var(--line);border-radius:10px;background:#fffef8;cursor:pointer;white-space:nowrap}
    #terrarium button:hover:enabled{background:#eef2e6}
    #terrarium button:focus-visible{outline:2px solid #357858;outline-offset:2px}
    #terrarium button.square{width:40px;padding:0}
    #terrarium-view{position:relative;grid-area:1/1/-1/2;min-height:0;min-width:0}
    #terrarium-canvas{position:absolute;inset:0;display:block;width:100%;height:100%;object-fit:contain;image-rendering:pixelated}
    #terrarium-status{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
      width:max-content;max-width:90%;text-align:center;overflow-wrap:anywhere;padding:10px 14px;border-radius:10px;background:#fffef8}
    #terrarium-toolbar,#terrarium-info{grid-column:1/-1;position:relative;display:flex;align-items:center;gap:9px;
      padding-inline:max(var(--pad),env(safe-area-inset-left)) max(var(--pad),env(safe-area-inset-right));pointer-events:none}
    #terrarium-toolbar{grid-row:1;padding-block:max(var(--pad),env(safe-area-inset-top)) 10px}
    #terrarium-toolbar button{pointer-events:auto}
    #terrarium #terrarium-exit{font-size:14px}
    #terrarium-toolbar .wordmark{margin-right:auto;margin-left:9px;font:23px/1 Georgia,serif;letter-spacing:.5px}
    #terrarium-toolbar i{letter-spacing:-.5px}
    #terrarium #terrarium-settings[aria-expanded=true],#terrarium #terrarium-save{background:var(--pine);border-color:var(--pine);color:#fff}
    #terrarium #terrarium-save:hover:enabled{background:#183d2d}
    #terrarium-info{grid-row:3;padding-block:10px max(var(--pad),env(safe-area-inset-bottom));color:#526456;
      font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
    #terrarium-source{font-weight:600;color:var(--pine)}
    #terrarium-date:not(:empty){border-left:1px solid #bcc7b7;padding-left:10px}
    #terrarium-period:not(:empty){margin-left:5px}
    #terrarium-current{margin-left:auto;display:flex;gap:9px;align-items:center}
    #terrarium-current b{padding:3px 8px;border-radius:5px;color:#315643;background:#dce8d9;letter-spacing:.5px}
    #terrarium-current b.island{background:#f0e3cb;color:#81531d}
    #terrarium-panel{grid-area:2/2/3/3;align-self:start;width:334px;margin-right:max(var(--pad),env(safe-area-inset-right));
      max-height:100%;overflow:auto;overscroll-behavior:contain;padding:15px 18px 18px;border-radius:16px;
      background:#fffef9;border:1px solid var(--line);box-shadow:0 10px 34px #303c2912,0 2px 5px #303c2906}
    #terrarium-panel h2{display:flex;align-items:center;justify-content:space-between;margin:0;font-size:16px}
    #terrarium #terrarium-close{border:0;background:transparent;margin-right:-8px}
    #terrarium #terrarium-close:hover{background:#eef2e6}
    #terrarium-panel h3{font-weight:600;font-size:13px;margin:12px 0 7px}
    #terrarium-panel .choices{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}
    #terrarium-panel [data-variant]{text-align:left;justify-content:start;min-height:62px;padding:6px 10px;
      gap:9px;font-size:12px;font-weight:400;color:#4b6052}
    #terrarium-panel [data-variant] b{display:block;color:var(--pine);font-size:14px;font-weight:650;letter-spacing:.4px}
    #terrarium-panel [data-variant][aria-pressed=true] b:after{content:"✓";margin-left:6px;color:#357858}
    #terrarium-panel .choices button[aria-pressed=true]{border-color:#438162;box-shadow:inset 0 0 0 1px #438162;background:#eaf2e5}
    #terrarium-panel .levels{grid-template-columns:repeat(3,minmax(0,1fr))}
    #terrarium #terrarium-borders{width:100%;justify-content:space-between;margin:8px 0 13px;border:0;padding:0}
    #terrarium-borders span{display:flex;align-items:center;background:#99a79d;width:36px;height:21px;border-radius:15px;padding:3px}
    #terrarium-borders span:before{content:"";background:white;width:15px;height:15px;border-radius:50%}
    #terrarium-borders[aria-pressed=true] span{justify-content:flex-end;background:var(--pine)}
    #terrarium #terrarium-save{width:100%;min-height:44px}
    #terrarium-save small{font:400 12px/1.4 "Segoe UI",sans-serif;color:#d9eadd;margin-left:auto}
    #terrarium-warning{font-size:12px;color:#8b4821;margin-top:9px}
    #terrarium.quiet{cursor:none}
    #terrarium.quiet #terrarium-canvas{outline:0}
    #terrarium.quiet #terrarium-view{grid-column:1/-1}
    #terrarium-tip{position:absolute;bottom:var(--pad);justify-self:center;background:#223a30eb;color:white;
      font-size:13px;border-radius:8px;padding:8px 12px;pointer-events:none;animation:terrarium-tip 3s forwards}
    @keyframes terrarium-tip{0%,80%{opacity:1}100%{opacity:0;visibility:hidden}}
    @media(max-width:690px),(max-height:540px){
      #terrarium{--pad:12px}
      #terrarium-toolbar,#terrarium-info{gap:6px}
      #terrarium-toolbar .wordmark{margin-left:3px;font-size:20px}
      #terrarium-toolbar .wordmark span,#terrarium-period,#terrarium-visits{display:none}
      #terrarium-toolbar button{padding-inline:10px}
      #terrarium-info{font-size:12px}
      #terrarium-date{padding-left:7px}
      #terrarium-current{gap:6px}
    }
    @media(max-width:640px),(max-aspect-ratio:4/5){
      #terrarium.open #terrarium-view{grid-area:2/1/3/-1}
      #terrarium.open #terrarium-info{display:none}
      #terrarium-panel{grid-area:3/1/4/-1;justify-self:center;width:min(410px,calc(100% - 24px));
        margin:0 0 max(12px,env(safe-area-inset-bottom));padding:8px 14px 14px;max-height:55vh;max-height:55dvh}
      #terrarium-panel h3{margin:5px 0}
      #terrarium-panel [data-variant]{min-height:54px;padding:4px 7px;gap:6px}
      #terrarium #terrarium-borders{margin:4px 0 7px}
    }
    @media(max-width:350px){
      #terrarium-toolbar .wordmark{font-size:16px}
      #terrarium-current span{display:none}
      #terrarium-panel [data-variant] svg{width:28px}
    }
  `;

  function refreshDate() {
    if (!frame) return;
    const day=window.ORNISAtlas?.dailySnapshot();
    if (!day) return;
    el("source").textContent=sources[day.source] || day.source;
    el("date").dateTime=el("date").textContent=day.date;
    el("visits").textContent="방문 "+day.visits.length+"건";
  }
  function setStatus(text) {
    if (!root) return;
    if (el("status").textContent===text && el("status").hidden===!text) return;
    el("status").textContent=text || "";
    el("status").hidden=!text;
  }
  function present(next) {
    if (!root) return;
    const first=!frame;
    if (first || frame.env.signature!==next.env.signature)
      el("period").textContent=[next.env.seasonLabel,next.env.phaseLabel].filter(Boolean).join(" · ");
    frame=next;
    renderer.paint(ctx,configs[options.variant],frame,options.borders,options.density);
    if (first) {
      refreshDate();
      setStatus("");
      el("save").disabled=false;
    }
  }
  function update(change) {
    if (change) {
      Object.assign(options,change);
      try {localStorage.setItem(key,JSON.stringify(options));el("warning").hidden=true;}
      catch {el("warning").hidden=false;}
    }
    const {variant,borders}=options;
    const {terrain:kind,pitch}=configs[variant];
    for(const field of ["variant","density"]) {
      for(const button of root.querySelectorAll("[data-"+field+"]"))
        button.setAttribute("aria-pressed",button.dataset[field]===options[field]);
    }
    el("borders").setAttribute("aria-pressed",borders);
    const badge=el("current").querySelector("b"),label=terrain[kind]+" "+pitch+"°";
    badge.textContent=variant;
    badge.classList.toggle("island",kind==="B");
    el("current").querySelector("span").textContent=label;
    ctx.canvas.setAttribute("aria-label","테라리움 · "+label);
    if (frame) present(frame);
  }
  function panel(show) {
    root.classList.toggle("open",show);
    el("panel").hidden=!show;
    el("settings").setAttribute("aria-expanded",show);
    (show?root.querySelector('[data-variant][aria-pressed="true"]'):el("settings")).focus({preventScroll:true});
  }
  function quiet(hide) {
    if (!el("panel").hidden) panel(false);
    root.classList.toggle("quiet",hide);
    el("toolbar").hidden=el("info").hidden=hide;
    el("tip").hidden=!hide;
    (hide?ctx.canvas:el("focus")).focus({preventScroll:true});
  }
  function save() {
    if (!frame) return;
    const link=document.createElement("a");
    link.download=`ORNIS-${el("date").dateTime}-${options.variant}-${options.density}-${Math.round(frame.time)}.png`;
    ctx.canvas.toBlob(blob=>{
      if (!blob) return;
      link.href=URL.createObjectURL(blob);
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    },"image/png");
  }
  function open(host,canvas,leave) {
    if (root) close();
    map=canvas;
    wasHidden=map.hidden;
    map.hidden=true;
    renderer=pipeline();
    options=preferences();
    root=document.createElement("div");
    root.id="terrarium";
    root.innerHTML=`<style>${style}</style>
      <div id="terrarium-view">
        <canvas id="terrarium-canvas" width="${width}" height="${height}" tabindex="-1"></canvas>
        <div id="terrarium-status" role="status">월드를 불러오는 중…</div>
      </div>
      <div id="terrarium-toolbar">
        <button type="button" id="terrarium-exit" title="Atlas로 돌아가기 (Esc)">${icon("back")}Atlas</button>
        <div class="wordmark"><span>ORNIS </span><i>Terrarium</i></div>
        <button type="button" id="terrarium-focus" class="square" title="화면만 보기" aria-label="화면만 보기">${icon("focus")}</button>
        <button type="button" id="terrarium-settings" aria-expanded="false" aria-controls="terrarium-panel"
          aria-haspopup="dialog">${icon("settings")}설정</button>
      </div>
      <div id="terrarium-info">
        <span id="terrarium-source"></span><time id="terrarium-date"></time><span id="terrarium-period"></span><span id="terrarium-visits"></span>
        <span id="terrarium-current"><b></b><span></span></span>
      </div>
      <div id="terrarium-panel" role="dialog" aria-labelledby="terrarium-title" hidden>
        <h2 id="terrarium-title">화면 설정
          <button type="button" class="square" id="terrarium-close" aria-label="설정 닫기">${icon("close")}</button>
        </h2>
        <h3 id="terrarium-variants">지형과 각도</h3>
        <div class="choices" role="group" aria-labelledby="terrarium-variants">${Object.entries(configs).map(variantButton).join("")}</div>
        <h3 id="terrarium-density">장식 밀도</h3>
        <div class="choices levels" role="group" aria-labelledby="terrarium-density">
          ${Object.entries(density).map(([id,label])=>`<button type="button" data-density="${id}">${label}</button>`).join("")}
        </div>
        <button type="button" id="terrarium-borders">영토선 표시<span aria-hidden="true"></span></button>
        <button type="button" id="terrarium-save" disabled>${icon("save")}PNG 저장<small>${width} × ${height}</small></button>
        <div id="terrarium-warning" role="status" hidden>이 브라우저에서 설정을 저장할 수 없습니다.</div>
      </div>
      <div id="terrarium-tip" role="status" hidden>화면을 누르거나 Esc 키를 눌러 돌아오세요.</div>`;
    host.append(root);
    ctx=el("canvas").getContext("2d");
    for(const field of ["variant","density"]) {
      for(const button of root.querySelectorAll("[data-"+field+"]"))
        button.onclick=()=>update({[field]:button.dataset[field]});
    }
    el("borders").onclick=()=>update({borders:!options.borders});
    el("save").onclick=save;
    el("settings").onclick=()=>panel(el("panel").hidden);
    el("close").onclick=()=>panel(false);
    el("focus").onclick=()=>quiet(true);
    el("exit").onclick=leave;
    el("view").onclick=()=>{
      if (root.classList.contains("quiet")) quiet(false);
      else if (!el("panel").hidden) panel(false);
    };
    window.addEventListener("ornis:history",refreshDate);
    update();
    host.focus({preventScroll:true});
  }
  function keydown(e) {
    if (!root || e.altKey || e.ctrlKey || e.metaKey) return false;
    if (root.classList.contains("quiet") && ["Escape","Tab","Enter"," "].includes(e.key)) quiet(false);
    else if (e.key==="Escape" && !el("panel").hidden) panel(false);
    else if (e.key==="Tab") {
      const scope=el("panel").hidden?el("toolbar"):el("panel");
      const list=[...scope.querySelectorAll("button:enabled")];
      const i=list.indexOf(document.activeElement);
      const next=i<0?(e.shiftKey?list.length-1:0):(i+(e.shiftKey?-1:1)+list.length)%list.length;
      list[next].focus();
    } else return false;
    e.preventDefault();
    e.stopPropagation();
    return true;
  }
  function close() {
    if (!root) return;
    window.removeEventListener("ornis:history",refreshDate);
    map.hidden=wasHidden;
    root.remove();
    root=map=ctx=renderer=frame=options=null;
  }
  return Object.freeze({open,close,present,keydown,setStatus,get active(){return !!root;}});
})();
