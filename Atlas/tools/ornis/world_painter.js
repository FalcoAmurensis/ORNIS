/* Place the same seasonal PNGs used by the generated terrain. */
(() => {
  "use strict";
  const pack = window.ORNIS?.worldArt;
  const assets = pack?.manifest?.assets || {};
  const seasonNames = ["spring", "summer", "autumn", "winter"];
  const erase = "@erase";
  const fitTree = "@tree";
  const treeBrush = () => !!pack.manifest.treeVariants &&
    (select.value === fitTree || select.value.endsWith("_tree"));
  let hint;
  let select, preview, undoButton, editor, artwork;
  let marks = [], undoStack = [], cursor = null, lastSeason = "", scene;
  // Keep older editions' stamps in saved maps, but never draw, select or
  // offer an unavailable building in the current palette.
  const retired = new Set(["eaves","building_ledge"].filter(key=>!assets[key]));
  const layer = (key) => key === "cut_bank" || retired.has(key) ? 2 : assets[key].category === "바닥" ? 0 :
    ["경계", "계절 효과"].includes(assets[key].category) ? 1 : 2;
  const change = () => window.dispatchEvent(new Event("ornis:painter-change"));
  const editing = () => !!editor && !editor.hidden;
  const activeMarks = world => (editing() ? marks : world.stamps) || [];

  function stateFields(stamps) {
    if (stamps === undefined || (Array.isArray(stamps) && !stamps.length)) return {};
    if (!Array.isArray(stamps)) throw Error("지도 배치 목록을 확인하세요.");
    const seen = new Set();
    const clean = stamps.map((mark) => {
      if (!mark || (!Object.hasOwn(assets, mark.key) && !retired.has(mark.key)) ||
          !Number.isInteger(mark.x) || !Number.isInteger(mark.y) ||
          mark.x < 0 || mark.x >= 1000 || mark.y < 0 || mark.y >= 720)
        throw Error("배치할 에셋이나 지도 좌표를 확인하세요.");
      const id = layer(mark.key) + "/" + mark.x + "/" + mark.y;
      if (seen.has(id)) throw Error("같은 자리에 중복된 에셋이 있습니다.");
      seen.add(id);
      return { key: mark.key, x: mark.x, y: mark.y };
    });
    return { stamps: clean };
  }
  function thumbnail(season) {
    lastSeason = season;
    if (!preview) return;
    const ctx = preview.getContext("2d");
    ctx.clearRect(0, 0, preview.width, preview.height);
    const item = assets[select.value===fitTree ? cursor?.tree?.key : select.value];
    if (!item || !artwork?.complete || !artwork.naturalWidth) return;
    const [sx, sy, w, h] = item.frames[season];
    const scale = Math.min(2, 32 / w, 32 / h), width = Math.round(w * scale), height = Math.round(h * scale);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(artwork, sx, sy, w, h, Math.floor((32-width)/2), Math.floor((32-height)/2), width, height);
  }
  function mount(host) {
    if (!host || !Object.keys(assets).length) return;
    editor = host.closest("form");
    host.innerHTML = '<label for="world-brush">에셋 배치</label><div style="display:flex;align-items:center;gap:6px"><canvas width="32" height="32" aria-hidden="true" style="flex:0 0 32px;image-rendering:pixelated"></canvas><select id="world-brush" style="min-width:0;flex:1"></select><button type="button" aria-label="배치 되돌리기" disabled>되돌리기</button></div>';
    select = host.querySelector("select");
    preview = host.querySelector("canvas");
    undoButton = host.querySelector("button");
    select.add(new Option("영역 선택", ""));
    select.add(new Option("배치 지우기", erase));
    if (pack.manifest.treeVariants) {
      select.add(new Option("지형에 맞는 나무",fitTree));
      hint=document.createElement("p");
      hint.id="tree-hint";
      hint.setAttribute("role","status");
      hint.hidden=true;
      host.append(hint);
    }
    const groups = new Map();
    for (const [key,item] of Object.entries(assets)) {
      const groupName = pack.manifest.treeVariants && key.endsWith("_tree") ? "나무" : item.category;
      if (!groups.has(groupName)) {
        const group = document.createElement("optgroup");
        group.label = groupName;
        select.append(group);
        groups.set(groupName, group);
      }
      groups.get(groupName).append(new Option(item.label, key));
    }
    artwork = new Image();
    artwork.onload = () => thumbnail(lastSeason || "spring");
    artwork.src = pack.png;
    select.onchange = () => {
      cursor = null;
      if (hint) {
        hint.hidden=!treeBrush();
        hint.textContent=assets[select.value]?.placement || "지도 위에서 심을 자리를 골라 주세요.";
      }
      thumbnail(lastSeason || "spring");
    };
    undoButton.onclick = () => {
      if (!undoStack.length) return;
      marks = undoStack.pop();
      undoButton.disabled = !undoStack.length;
      change();
    };
  }
  function reset(saved) {
    marks = stateFields(saved).stamps || [];
    undoStack = [];
    cursor = null;
    if (undoButton) undoButton.disabled = true;
    change();
  }
  function close() {
    cursor = null;
    if (hint) hint.hidden=true;
    if (select) select.value = "";
    change();
  }
  function position(x, y) {
    return { x: Math.round(x / 8) * 8, y: Math.round(y / 8) * 8 };
  }
  function hover(x, y, valid) {
    cursor = editing() && select.value && Number.isFinite(x) && Number.isFinite(y)
      ? { ...position(x, y), valid } : null;
    if (cursor && treeBrush()) previewTree(cursor);
    return !!cursor;
  }
  function previewTree(point) {
    point.scene=scene;
    point.tree=point.valid && scene?.planTree?.(point.x,point.y,select.value===fitTree ? "" : select.value,marks);
    if (select.value===fitTree && point===cursor) thumbnail(lastSeason || "spring");
    const text=point.tree?.reason || "지도 안쪽의 땅을 골라 주세요.";
    if (hint.textContent!==text) hint.textContent=text;
    return point.tree?.key;
  }
  function click(x, y, valid) {
    if (!editing() || !select.value) return false;
    const point = position(x, y);
    const key = treeBrush() ? previewTree({...point, valid}) : select.value;
    if (!valid || !key) return true;
    let next;
    if (key === erase) {
      // Prefer the forefront stamp. A click on its painted silhouette can
      // remove it even when its ground contact lies in an adjacent cell.
      const found = [...marks].reverse().sort((a,b) => layer(b.key)-layer(a.key) || b.y-a.y)
        .find((s) => {
          if (retired.has(s.key)) return false;
          const a = assets[s.key], [ax, ay] = a.anchor, [w,h] = a.size;
          return (s.x === point.x && s.y === point.y) ||
            (x >= s.x-ax && x < s.x-ax+w && y >= s.y-ay && y < s.y-ay+h);
        });
      if (!found) return true;
      next = marks.filter(s => s !== found);
    } else {
      const sameSlot = s => s.x === point.x && s.y === point.y && layer(s.key) === layer(key);
      if (marks.some(s => sameSlot(s) && s.key === key)) return true;
      next = [...marks.filter(s => !sameSlot(s)), { key, ...point }];
    }
    undoStack.push(marks);
    marks = next;
    undoButton.disabled = false;
    change();
    return true;
  }
  function draw(ctx, world, env, terrainScene) {
    scene = terrainScene;
    const list = activeMarks(world);
    const foreground=[];
    const order = list.filter(s=>!retired.has(s.key)).sort((a,b) => layer(a.key)-layer(b.key) || a.y-b.y);
    for (const s of order) {
      if (layer(s.key)===2 || s.key==="object_snow") {
        const p=OrnisTerrain.stampProp(s,env,terrainScene,list);
        if(p) foreground.push(p);
      } else OrnisTerrain.paintStamp(ctx,s.key,s.x,s.y,env,terrainScene,list);
    }
    return foreground;
  }
  function guide(ctx, env) {
    if (!editing()) return;
    const season = seasonNames.includes(env?.season) ? env.season : "spring";
    if (season !== lastSeason) thumbnail(season);
    if (!cursor || !select.value) return;
    if (treeBrush() && cursor.scene!==scene) previewTree(cursor);
    const {x, y, valid} = cursor, chosen=cursor.tree?.key;
    const item = assets[chosen || select.value];
    const [ax, ay] = item?.anchor || [4,4], [w,h] = item?.size || [8,8];
    ctx.save();
    const shown = treeBrush() ? !!chosen : !item || window.OrnisTerrain.canStamp(select.value,x,y,env,scene,marks);
    if (chosen) {
      ctx.globalAlpha=.8;
      OrnisTerrain.paintProp(ctx,{key:chosen,x,y},env);
      ctx.globalAlpha=1;
    }
    ctx.strokeStyle = valid && shown ? "#f5e9bd" : "#e48677";
    ctx.lineWidth = 1;
    ctx.setLineDash([2,2]); ctx.strokeRect(x-ax+.5, y-ay+.5, w, h); ctx.setLineDash([]);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillRect(x-2,y,5,1); ctx.fillRect(x,y-2,1,5);
    ctx.restore();
  }
  window.AtlasPainter = Object.freeze({ stateFields, mount, reset, close, hover, click, draw, guide, activeMarks,
    planting: () => editing() && treeBrush(),
    draft: () => stateFields(marks).stamps });
})();
