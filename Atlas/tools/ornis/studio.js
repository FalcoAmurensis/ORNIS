/* World appearance and map presentation for the offline Atlas. */
(() => {
  "use strict";
  const host = document.getElementById("studio-hook");
  const canvas = document.getElementById("map");
  const painter = window.AtlasPainter;
  const species = ORNIS.manifest.species;
  const speciesKeys = new Set(species.map((row) => row.key));
  const habitatTypes = ORNIS.habitats.types;
  // The optional stream example has its own settings and never replaces a
  // map saved from the normal landing page.
  const streamExample = !!ORNIS.stream && location.hash==="#stream";
  const storageKey = "ornis.atlas.world.v1" + (streamExample ? ".stream" : "");
  const defaultWorld = { seed: 802, overrides: streamExample ? {
    tree_sparrow:"pine", brown_eared_bulbul:"riverbank", japanese_tit:"broadleaf", varied_tit:"grove",
  } : {} };
  const asObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

  function validateWorld(input) {
    if (
      !asObject(input) ||
      !Number.isInteger(input.seed) ||
      input.seed < 0 ||
      input.seed > 0xffffffff ||
      !asObject(input.overrides)
    )
      throw new Error("지도 시드 또는 서식지 설정을 확인하세요.");
    const overrides = {};
    for (const [key, habitat] of Object.entries(input.overrides)) {
      if (!speciesKeys.has(key) || typeof habitat !== "string" || !Object.hasOwn(habitatTypes, habitat)) {
        throw new Error("지원하지 않는 종 또는 서식지입니다.");
      }
      overrides[key] = habitat;
    }
    return Object.freeze({
      seed: input.seed,
      overrides: Object.freeze(overrides),
      ...painter?.stateFields(input.stamps),
    });
  }
  let world = validateWorld(defaultWorld);
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved) world = validateWorld(JSON.parse(saved));
  } catch {
    /* Local storage can be unavailable for a standalone file. */
  }

  const style = document.createElement("style");
  style.textContent = `
    #studio-hook{position:relative}
    #studio-hook [hidden]{display:none!important}
    #studio-hook button,#studio-hook input,#studio-hook select{font:inherit}
    .studio-menu,.studio-editor{position:absolute;right:0;top:calc(100% + 8px);z-index:8;box-shadow:0 8px 36px #0001;background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:9px}
    .studio-menu{min-width:150px;padding:4px}
    .studio-menu button,.studio-menu a{display:block;width:100%;text-align:left;border:0;background:transparent;padding:9px 12px;border-radius:7px;color:inherit;text-decoration:none;font-size:12px}
    .studio-menu button:hover,.studio-menu button:focus-visible,.studio-menu a:hover,.studio-menu a:focus-visible{background:#f3f3f3}
    .studio-editor{padding:14px 16px;width:min(310px,calc(100vw - 26px));font-size:13px}
    .studio-editor label{display:grid;gap:4px;color:var(--muted);margin:8px 0}
    .studio-editor select,.studio-editor input{display:block;width:100%;min-width:0;background:var(--bg);border:1px solid var(--line);border-radius:5px;color:var(--ink);padding:6px 8px}
    .studio-editor .studio-seed-line{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:6px}
    .studio-editor button{padding:6px 9px}
    .studio-editor .studio-apply-row{display:flex;align-items:center;gap:6px;margin-top:11px}
    .studio-preview{display:flex;gap:6px;margin:10px 0 0;padding:5px 8px 0;border:1px solid var(--line);border-radius:6px}
    .studio-preview legend{font-size:12px;color:var(--muted);padding:0 4px}
    .studio-editor .studio-preview label{flex:1;min-width:0;margin:0 0 7px}.studio-preview select{padding:5px 2px}
    .studio-apply-row button:first-child{margin-right:auto}
    .studio-editor p{font-size:12px;color:var(--muted);margin:5px 0}
    .studio-stage{position:fixed;inset:0;z-index:1000;background:var(--bg);color:var(--ink);display:grid;place-items:center;overflow:hidden}
    .studio-stage #map{display:block;width:100%;height:100%;max-width:100%;max-height:100%;object-fit:contain;pointer-events:none}
    .studio-stage[data-mode="screensaver"],.studio-stage[data-mode="screensaver"] *{cursor:none}
    .studio-hud{position:absolute;inset:auto max(12px,env(safe-area-inset-right)) max(12px,env(safe-area-inset-bottom)) auto;
      display:flex;flex-wrap:wrap;align-items:center;justify-content:flex-end;gap:8px;font-size:12px;padding:6px 8px;background:#fffffff0;border:1px solid var(--line);border-radius:8px;max-width:calc(100% - 24px)}
    .studio-hud button{font-size:12px;padding:5px 10px}
    @media(max-width:700px){
      #studio-hook{position:static}.sourcebar{position:relative}.studio-menu{right:0;top:100%}
      #studio-hook.editing{position:relative;flex:1 0 100%;display:grid;justify-items:end}
      .studio-editor{position:static;width:100%;margin-top:7px;padding:10px 12px;box-shadow:none}
      .studio-editor label{margin:5px 0}.studio-editor .studio-apply-row{margin-top:6px}
    }
  `;
  document.head.append(style);
  host.innerHTML = `
    <button type="button" id="studio-tools" aria-expanded="false" aria-controls="studio-menu">지도 도구</button>
    <div class="studio-menu" id="studio-menu" hidden>
      <button type="button" id="studio-edit">월드 편집</button>
      <a href="ornis-world-assets.html" id="studio-gallery">월드 에셋</a>
      <a href="bird_asset_viewer.html" id="studio-birds">조류 도감</a>
      <button type="button" id="studio-terrarium">테라리움</button>
      ${window.OrnisTerrarium ? '<button type="button" id="studio-original">기존 테라리움</button>' : ""}
      ${window.DioramaLab ? '<button type="button" id="studio-lab">테라리움 2.5D 비교</button>' : ""}
      <button type="button" id="studio-saver">화면보호기</button>
    </div>
    <form class="studio-editor" id="studio-editor" aria-label="월드 편집" hidden>
      <strong>월드 편집</strong>
      <label for="studio-seed">지도 시드</label>
      <div class="studio-seed-line"><input id="studio-seed" type="number" min="0" max="4294967295" step="1" required><button type="button" id="studio-random">새 시드</button></div>
      <label>종<select id="studio-species"></select></label>
      <label>서식지<select id="studio-habitat"></select></label>
      <p>지도에서 영역을 눌러 종을 선택할 수 있습니다.</p>
      <div id="studio-painter"></div>
      <fieldset class="studio-preview"><legend>계절 미리보기</legend>
        <label>계절<select id="studio-season"><option value="">자동</option><option value="spring">봄</option><option value="summer">여름</option><option value="autumn">가을</option><option value="winter">겨울</option></select></label>
        <label id="studio-bloom-row">벚꽃<select id="studio-bloom"><option value="">자동</option><option value="buds">꽃눈</option><option value="early">피기 시작</option><option value="full">만개</option><option value="falling">낙화</option></select></label>
        <label>쌓인 눈<select id="studio-snow"><option value="">자동</option><option value="off">없음</option><option value="thin">얇게</option><option value="deep">수북하게</option><option value="thaw">녹는 중</option><option value="on" hidden>수북하게</option></select></label>
      </fieldset>
      <div class="studio-apply-row">
        <button type="button" id="studio-default">기본값</button>
        <button type="button" id="studio-cancel">취소</button>
        <button type="submit" id="studio-apply">적용</button>
      </div>
    </form>
    <div class="studio-stage" id="studio-stage" role="dialog" aria-modal="true" tabindex="-1" hidden>
      <div class="studio-hud" id="studio-hud">
        <time id="studio-date"></time>
        <button type="button" id="studio-stage-saver">화면보호기</button>
        <button type="button" id="studio-exit">닫기</button>
      </div>
    </div>`;
  painter?.mount(document.getElementById("studio-painter"));
  const el = (name) => document.getElementById("studio-" + name);
  const menu = el("menu"),
    editor = el("editor"),
    tools = el("tools");
  const seedInput = el("seed"),
    birdSelect = el("species"),
    habitatSelect = el("habitat");
  const stage = el("stage"),
    hud = el("hud");
  let preview = Object.freeze({ season: null, snow: null, snowStage: null, bloomStage: null });
  function updatePreview() {
    const season = el("season").value || null;
    const bloomRow = el("bloom-row");
    bloomRow.hidden = Boolean(season && season !== "spring");
    if (bloomRow.hidden) el("bloom").value = "";
    const bloomStage = el("bloom").value || null;
    const snowValue = el("snow").value;
    const snowStage = { off: "none", on: "deep" }[snowValue] || snowValue || null;
    const snow = snowStage === null ? null : snowStage !== "none";
    if (preview.season === season && preview.snowStage === snowStage && preview.bloomStage === bloomStage)
      return;
    preview = Object.freeze({ season, snow, snowStage, bloomStage });
    window.dispatchEvent(new CustomEvent("ornis:environment-preview", { detail: preview }));
  }
  function clearPreview() {
    el("season").value = "";
    el("snow").value = "";
    el("bloom").value = "";
    updatePreview();
  }
  el("season").onchange = el("snow").onchange = updatePreview;
  el("bloom").onchange = () => {
    // Selecting an explicit bloom stage also previews spring on a winter observation date.
    if (el("bloom").value && !el("season").value) el("season").value = "spring";
    updatePreview();
  };
  for (const bird of species) birdSelect.add(new Option(bird.ko, bird.key));
  habitatSelect.add(new Option("종 기본값", ""));
  for (const [key, value] of Object.entries(habitatTypes)) habitatSelect.add(new Option(value.label, key));
  let draftOverrides = {};
  function refreshHabitat() {
    const key = birdSelect.value;
    const primary = ORNIS.habitats.species[key]?.primary;
    habitatSelect.options[0].text = primary ? "종 기본값 · " + habitatTypes[primary].label : "종 기본값";
    habitatSelect.value = draftOverrides[key] || "";
  }
  function resetDraft(input) {
    seedInput.value = String(input.seed);
    draftOverrides = { ...input.overrides };
    refreshHabitat();
    painter?.reset(input.stamps);
  }
  function toggleMenu(open) {
    menu.hidden = !open;
    tools.setAttribute("aria-expanded", String(open));
  }
  function closeEditor() {
    clearPreview();
    editor.hidden = true;
    host.classList.remove("editing");
    tools.setAttribute("aria-controls", "studio-menu");
    tools.setAttribute("aria-expanded", "false");
    tools.classList.remove("active");
    tools.textContent = "지도 도구";
    painter?.close();
  }
  function applyWorld(input) {
    const next = validateWorld(input);
    world = next;
    if (!editor.hidden) resetDraft(world);
    window.dispatchEvent(new CustomEvent("ornis:world-change", { detail: world }));
  }
  tools.onclick = () => {
    if (!editor.hidden) {
      closeEditor();
      return;
    }
    toggleMenu(menu.hidden);
    if (!menu.hidden) el("edit").focus();
  };
  el("edit").onclick = () => {
    toggleMenu(false);
    resetDraft(window.ORNISPersistent?.current() || world);
    seedInput.disabled=!!window.ORNISPersistent?.current();
    el("random").disabled=seedInput.disabled;
    editor.hidden = false;
    host.classList.add("editing");
    tools.setAttribute("aria-controls", "studio-editor");
    tools.setAttribute("aria-expanded", "true");
    tools.classList.add("active");
    tools.textContent = "편집 닫기";
    seedInput.focus();
  };
  el("cancel").onclick = () => {
    closeEditor();
    tools.focus();
  };
  el("random").onclick = () => {
    seedInput.value = String(crypto.getRandomValues(new Uint32Array(1))[0]);
  };
  el("default").onclick = () => {
    resetDraft(defaultWorld);
    clearPreview();
  };
  birdSelect.onchange = refreshHabitat;
  habitatSelect.onchange = () => {
    if (habitatSelect.value) draftOverrides[birdSelect.value] = habitatSelect.value;
    else delete draftOverrides[birdSelect.value];
  };
  editor.onsubmit = async (e) => {
    e.preventDefault();
    const edit={seed:seedInput.valueAsNumber,overrides:draftOverrides,stamps:painter?.draft()};
    if (window.ORNISPersistent?.current()) {
      try { await window.ORNISPersistent.save(edit);closeEditor();tools.focus(); }
      catch(err){window.ORNISPersistent.report(err);}
      return;
    }
    applyWorld(edit);
    if (!window.ORNISAtlas.dailySnapshot().archived) {
      try {
        localStorage.setItem(storageKey, JSON.stringify(world));
      } catch {
        /* Keep session state. */
      }
    }
    closeEditor();
    tools.focus();
  };
  function pickTerritory(key) {
    if (editor.hidden) return false;
    if (speciesKeys.has(key)) {
      birdSelect.value = key;
      refreshHabitat();
    }
    return true;
  }
  document.addEventListener("click", (e) => {
    if (!menu.hidden && !host.contains(e.target)) toggleMenu(false);
  });

  let mode = null,
    marker,
    fullScreenRequested = false,
    entry = 0;
  let locked = [],
    priorOverflow;
  const server = !!document.querySelector(".dashboard-link");
  const atlasTitle = document.title;
  function updateDate() {
    const day = window.ORNISAtlas.dailySnapshot(),
      time = el("date");
    time.dateTime = day.date;
    time.textContent = day.date + " · " + (day.source === "observed" ? "실제 관측" : "시뮬레이션");
  }
  window.addEventListener("ornis:history", () => {
    if (mode === "terrarium") updateDate();
  });
  function enter(nextMode) {
    if (!mode) {
      toggleMenu(false);
      closeEditor();
      marker = document.createComment("ORNIS map");
      canvas.replaceWith(marker);
      stage.prepend(canvas);
      priorOverflow = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      for (
        let current = stage;
        current.parentElement && current !== document.body;
        current = current.parentElement
      ) {
        for (const sibling of current.parentElement.children) {
          if (sibling !== current && !sibling.inert) {
            sibling.inert = true;
            locked.push(sibling);
          }
        }
      }
    }
    mode = nextMode;
    stage.dataset.mode = mode;
    stage.hidden = false;
    const saver = mode === "screensaver";
    if (mode === "diorama") {
      hud.hidden = true;
      stage.setAttribute("aria-label", "테라리움");
      document.title = "ORNIS · Terrarium";
      if (server && location.pathname === "/atlas/") history.replaceState(history.state,"","/terrarium/");
      window.OrnisTerrarium.open(stage,canvas,leave);
      return;
    }
    if (mode === "lab") {
      hud.hidden=true;
      stage.setAttribute("aria-label","테라리움 2.5D 비교");
      window.DioramaLab.open(stage,canvas,leave);
      return;
    }
    stage.setAttribute("aria-label", saver ? "화면보호기" : "테라리움");
    hud.hidden = saver;
    if (!saver) {
      updateDate();
      el("exit").focus();
      return;
    }
    stage.focus();
    const token = ++entry;
    if (stage.requestFullscreen && !document.fullscreenElement) {
      fullScreenRequested = true;
      stage
        .requestFullscreen()
        .then(() => {
          if (entry !== token && !mode && document.fullscreenElement === stage)
            document.exitFullscreen().catch(() => {});
        })
        .catch(() => {}); // The window-sized view also works when fullscreen is unavailable.
    }
  }
  function leave() {
    if (!mode) return;
    if (mode === "diorama") {
      window.OrnisTerrarium.close();
      document.title = atlasTitle;
      if (server && location.pathname === "/terrarium/") history.replaceState(history.state,"","/atlas/");
    }
    if (mode === "lab") window.DioramaLab.close();
    ++entry;
    mode = null;
    if (fullScreenRequested && document.fullscreenElement === stage)
      document.exitFullscreen().catch(() => {});
    fullScreenRequested = false;
    stage.hidden = true;
    delete stage.dataset.mode;
    marker.replaceWith(canvas);
    for (const node of locked) node.inert = false;
    locked = [];
    document.body.style.overflow = priorOverflow;
    tools.focus({ preventScroll: true });
  }
  el("terrarium").onclick = () => enter(window.OrnisTerrarium ? "diorama" : "terrarium");
  if (el("original")) el("original").onclick = () => enter("terrarium");
  if (el("lab")) el("lab").onclick = () => enter("lab");
  el("saver").onclick = el("stage-saver").onclick = () => enter("screensaver");
  el("exit").onclick = leave;
  document.addEventListener("fullscreenchange", () => {
    if (mode === "screensaver" && fullScreenRequested && !document.fullscreenElement) leave();
  });
  window.addEventListener(
    "keydown",
    (e) => {
      if (mode === "diorama" && window.OrnisTerrarium.keydown(e)) {
        e.preventDefault();
        e.stopImmediatePropagation();
        return;
      }
      if (mode === "lab" && window.DioramaLab.keydown(e)) return;
      if (mode === "terrarium" && e.key === "Tab") {
        e.preventDefault();
        (document.activeElement === el("exit") ? el("stage-saver") : el("exit")).focus();
        return;
      }
      if (mode === "screensaver" || (e.key === "Escape" && mode)) {
        e.preventDefault();
        e.stopImmediatePropagation();
        leave();
        return;
      }
      if (e.key === "Escape" && (!editor.hidden || !menu.hidden)) {
        e.preventDefault();
        e.stopImmediatePropagation();
        closeEditor();
        toggleMenu(false);
        tools.focus();
      }
    },
    true,
  );
  function exitOnInput(e) {
    if (mode !== "screensaver") return;
    if (e.type === "pointermove" && !e.movementX && !e.movementY) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    leave();
  }
  window.addEventListener("pointermove", exitOnInput, true);
  window.addEventListener("pointerdown", exitOnInput, true);
  window.addEventListener("wheel", exitOnInput, { capture: true, passive: false });
  window.ORNISWorldEditor = Object.freeze({
    snapshot: () => ({
      seed: world.seed,
      overrides: { ...world.overrides },
      ...painter?.stateFields(world.stamps),
    }),
    restore: (state) => {
      applyWorld(state);
      clearPreview();
    },
  });
  window.AtlasStudio = Object.freeze({
    openTerrarium: () => { if (!mode && window.OrnisTerrarium) enter("diorama"); },
    world: () => world,
    closeEditor,
    pickTerritory,
    environmentPreview: () => preview,
  });
})();
