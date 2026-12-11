/* ORNIS-Atlas, adapted from the supplied BirdCAM Atlas basin prototype. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const canvas = $("map"),
    ctx = canvas.getContext("2d");
  const W = 1000,
    H = 720,
    cx = 500,
    cy = 355,
    step = 8;
  const dayMs = 86400000,
    kst = 9 * 3600000;
  const dayOf = (ms) => Math.floor((ms + kst) / dayMs);
  const dayLabel = (day) => new Date(day * dayMs).toISOString().slice(0, 10).replaceAll("-", ".");
  const timeLabel = (visit) => new Date(visit.start + kst).toISOString().slice(11, 16);
  const pct = (value) => (100 * value).toFixed(1) + "%";
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
  const randBetween = (lo, hi) => lo + Math.random() * (hi - lo);
  function rng(seed) {
    return () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  }
  const seedKeys = [
    "tree_sparrow",
    "brown_eared_bulbul",
    "japanese_tit",
    "varied_tit",
    "daurian_redstart",
  ];
  const seedColors = ["#c5a26a", "#7c9c75", "#82a4b8", "#ba8878", "#d1a06b"];
  const species = ORNIS.manifest.species.map((item, i) => ({
    ...item,
    color: seedColors[seedKeys.indexOf(item.key)] || `hsl(${(i * 137.508) % 360} 24% 63%)`,
  }));
  const byKey = new Map(species.map((s, i) => [s.key, i]));
  const byId = new Map(
    species.flatMap((s, i) => [
      [s.key, i],
      [s.species_id, i],
    ]),
  );
  const neutral = species.length;
  const demoDay = dayOf(Date.parse("2026-11-12T12:00:00+09:00"));
  function seedDemo() {
    const rr = rng(96),
      visits = [];
    for (let d = 0; d < 28; d++) {
      [2.4, 1.45, 0.86, 0.48, 0].forEach((rate, j) => {
        if (d < [0, 2, 5, 12, 99][j] || !byKey.has(seedKeys[j])) return;
        const n = Math.floor(rate) + Number(rr() < rate % 1);
        for (let k = 0; k < n; k++) {
          const day = demoDay + d,
            minute = 420 + Math.floor(rr() * 550);
          const start = day * dayMs - kst + minute * 60000;
          visits.push({
            id: "sim-" + visits.length,
            i: byKey.get(seedKeys[j]),
            day,
            start,
            end: start + (8 + Math.floor(rr() * 68)) * 1000,
            source: "demo",
          });
        }
      });
    }
    return { visits, first: demoDay, last: demoDay + 27, skips: [] };
  }
  let demo = seedDemo(),
    real = { visits: [], first: dayOf(Date.now()), last: dayOf(Date.now()), skips: [] };
  let source = "demo",
    day = demo.last,
    snapshot,
    target,
    shown,
    owners,
    homeCells;
  let hover = -1,
    zoom = 1,
    selected = null,
    focusBefore,
    playTimer,
    replayQueue = [];
  let residents = [],
    visitors = [],
    nextSpawn = 0,
    drawOrder = [],
    dirty = true;
  let simCount = 0,
    toastTimer,
    previous = 0,
    artReady = false;
  let atlasPixels;
  const liveStarts = new Map(),
    knownIds = new Set();
  let archive = null,
    previousEditor,
    historyPlayback = false,
    playbackBook,
    historyView;
  const isoDay = (d) => new Date(d * dayMs).toISOString().slice(0, 10);
  let persistentFrame = null, worldRequest = 0, worldInfo;
  const persistentBook = {first:0,last:0,visits:[],skips:[]};
  const persistent = () => source === "persistent" && !archive;
  const world = () => playbackBook ?? archive?.book ?? (persistent() ? persistentBook : source === "demo" ? demo : real);
  // Historical frames use the selected calendar date, independent of wall-clock playback.
  function historyFrameTime(now) {
    return historyPlayback ? (day - world().first) * 1000 : now;
  }
  function historyEnvironmentDate() {
    if (persistent()) return new Date(isoDay(day)+"T12:00:00");
    if (
      !archive &&
      !historyPlayback &&
      day === world().last &&
      (source === "demo" || day === dayOf(Date.now()))
    )
      return null;
    const [y, m, d] = isoDay(day).split("-").map(Number);
    return new Date(y, m - 1, d, 12);
  }
  const chronological = (a, b) => a.start - b.start || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  const ease = (t) => t * t * (3 - 2 * t);
  const recordsThrough = (book, upto) => book.visits.filter((v) => v.day <= upto);
  function makeSnapshot() {
    const visits = recordsThrough(world(), day).sort(chronological),
      groups = species.map(() => []);
    const power = species.map(() => 0);
    for (const v of visits) {
      groups[v.i].push(v);
      power[v.i] += 2 ** (-(day - v.day) / 7);
    }
    const total = 9 + power.reduce((a, b) => a + b, 0);
    if (persistent() && persistentFrame) {
      const shares=species.map(b=>(persistentFrame.species[b.key]?.actual || 0)/persistentFrame.habitats.length);
      return {visits,groups,shares:[...shares,1-shares.reduce((a,b)=>a+b,0)]};
    }
    return { visits, groups, shares: [...power.map((p) => p / total), 9 / total] };
  }
  function dailySnapshot() {
    return {
      date: isoDay(day),
      source,
      archived: !!archive,
      visits: snapshot.visits
        .filter((v) => v.day === day)
        .map((v) => ({ id: v.id, key: species[v.i].key, start: v.start, end: v.end })),
      shares: Object.fromEntries(species.map((s, i) => [s.key, target[i]])),
    };
  }
  function historicalEvents() {
    const days = new Map(),
      seen = new Map(),
      powers = species.map(() => 0),
      log = [];
    for (const v of snapshot.visits) {
      if (!days.has(v.day)) days.set(v.day, []);
      days.get(v.day).push(v);
    }
    // The rank of two species cannot reverse on an empty day: both decay at the same rate.
    // Include the selected day to report changes in the unoccupied share after a gap.
    if (!days.has(day)) days.set(day, []);
    let previousDay = world().first,
      previousLeader = null;
    for (const [d, visits] of days) {
      const before = powers.map((p) => p * 2 ** (-Math.max(0, d - previousDay - 1) / 7));
      const priorTotal = 9 + before.reduce((a, b) => a + b, 0);
      const decay = 2 ** (-(d - previousDay) / 7);
      for (let i = 0; i < powers.length; i++) powers[i] *= decay;
      const emit = (type, i, text) => log.push({ day: isoDay(d), type, key: species[i].key, text });
      for (const v of visits) {
        const prior = seen.get(v.i),
          name = species[v.i].ko;
        if (prior === undefined) emit("discovery", v.i, name + " 첫 방문");
        else if (d - prior >= 7) emit("return", v.i, name + " " + (d - prior) + "일 만에 재방문");
        seen.set(v.i, d);
        powers[v.i]++;
      }
      const total = 9 + powers.reduce((a, b) => a + b, 0);
      const ranks = species
        .map((s, i) => i)
        .filter((i) => seen.has(i))
        .sort((a, b) => powers[b] - powers[a] || a - b);
      const leader =
        ranks.length &&
        powers[ranks[0]] > 0 &&
        (ranks.length === 1 || powers[ranks[0]] - powers[ranks[1]] > 1e-10)
          ? ranks[0]
          : null;
      if (leader !== null && previousLeader !== null && leader !== previousLeader)
        emit(
          "leadership",
          leader,
          "영토 1위 " + species[previousLeader].ko + " → " + species[leader].ko,
        );
      if (leader !== null) previousLeader = leader;
      if (d !== world().first && ranks.length) {
        const changes = ranks
          .map((i) => ({ i, delta: powers[i] / total - before[i] / priorTotal }))
          .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta) || a.i - b.i);
        const { i, delta } = changes[0];
        if (Math.abs(delta) >= 0.03)
          emit(
            "territory",
            i,
            species[i].ko +
              " 영토 " +
              (delta > 0 ? "+" : "−") +
              (Math.abs(delta) * 100).toFixed(1) +
              "%p",
          );
      }
      previousDay = d;
    }
    return log;
  }
  function publishHistory() {
    const daily = dailySnapshot(),
      log = persistent() ? (persistentFrame?.milestones || []) : historicalEvents();
    const counts = new Map();
    for (const v of daily.visits) counts.set(v.key, (counts.get(v.key) || 0) + 1);
    const summary = daily.visits.length
      ? `방문 ${daily.visits.length}회 · ${counts.size}종`
      : "이날 방문 기록 없음";
    const today = log.filter((e) => e.day === daily.date);
    $("history-summary").textContent = summary + (today.length ? " · " + today[0].text : "");
    const list = $("milestones");
    list.replaceChildren();
    for (const e of log.slice(-15).reverse()) {
      const li = document.createElement("li");
      li.textContent = e.day + " · " + e.text;
      list.append(li);
    }
    historyView = {
      source,
      archived: !!archive,
      day: daily.date,
      firstDay: isoDay(world().first),
      lastDay: isoDay(world().last),
      visitCount: daily.visits.length,
      summary,
      events: today,
      milestones: log,
      species: species.map((s, i) => ({ key: s.key, visits: counts.get(s.key) || 0, share: target[i] })),
      shares: daily.shares,
      neutralShare: target[neutral],
    };
    window.dispatchEvent(new CustomEvent("ornis:history", { detail: structuredClone(historyView) }));
  }
  const archiveKey = "ornis.atlas.history.v1";
  function checkpoint() {
    return {
      format: "ornis-atlas-world",
      version: 1,
      source,
      firstDay: isoDay(world().first),
      day: isoDay(day),
      visits: snapshot.visits.map((v) => ({
        observation_id: v.id,
        species_id: species[v.i].species_id,
        started_at: new Date(v.start).toISOString(),
        ended_at: new Date(v.end).toISOString(),
      })),
      skippedDays: world()
        .skips.filter((d) => d <= day)
        .map(isoDay),
      editor: window.ORNISWorldEditor?.snapshot() ?? archive?.editor ?? null,
    };
  }
  function readDay(s) {
    if (typeof s !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(s)) throw Error("날짜 형식 오류");
    const d = Date.parse(s + "T00:00:00Z") / dayMs;
    if (!Number.isInteger(d) || isoDay(d) !== s) throw Error("유효하지 않은 날짜");
    return d;
  }
  function restoreCheckpoint(raw) {
    if (
      raw?.format !== "ornis-atlas-world" ||
      raw.version !== 1 ||
      !["observed", "demo"].includes(raw.source) ||
      !Array.isArray(raw.visits) ||
      !Array.isArray(raw.skippedDays)
    )
      throw Error("지원하지 않는 스냅샷");
    const first = readDay(raw.firstDay),
      last = readDay(raw.day),
      ids = new Set();
    if (first > last) throw Error("스냅샷 기간 오류");
    const visits = raw.visits
      .map((row) => {
        const v = normalize(row);
        if (!v || v.day < first || v.day > last || ids.has(v.id)) throw Error("스냅샷 방문 기록 오류");
        ids.add(v.id);
        return { ...v, source: raw.source };
      })
      .sort(chronological);
    const skips = raw.skippedDays.map(readDay);
    if (skips.some((d) => d < first || d > last)) throw Error("스냅샷 기간 오류");
    const editor = raw.editor ?? null;
    if (editor && !window.ORNISWorldEditor) throw Error("지도 편집기를 준비 중입니다.");
    const previous = archive ? previousEditor : window.ORNISWorldEditor?.snapshot();
    if (editor) window.ORNISWorldEditor.restore(structuredClone(editor));
    stopPlay();
    closeDetail();
    previousEditor = previous;
    archive = { book: { first, last, visits, skips }, editor: structuredClone(editor) };
    source = raw.source;
    shown = null;
    owners = null;
    dirty = true;
    let option = $("source").querySelector('[value="snapshot"]');
    if (!option) {
      option = new Option("", "snapshot");
      $("source").append(option);
    }
    option.textContent = "스냅샷 · " + (source === "demo" ? "시뮬레이션" : "실제 관측");
    showDay(last);
    return structuredClone(historyView);
  }
  function localArchives() {
    const raw = JSON.parse(localStorage.getItem(archiveKey) || "[]");
    if (!Array.isArray(raw)) throw Error("저장된 목록을 읽을 수 없습니다.");
    return raw;
  }
  function refreshArchiveList(wanted) {
    const select = $("archive-list");
    select.replaceChildren();
    try {
      const rows = localArchives();
      for (const [i, s] of rows.entries()) {
        select.append(
          new Option(
            s.day + " · " + (s.source === "demo" ? "모의" : "관측") + " · " + s.visits.length + "회",
            String(i),
          ),
        );
      }
      if (rows.length) select.value = String(wanted ?? rows.length - 1);
    } catch (err) {
      $("archive-status").textContent = "로컬 저장소 사용 불가 · JSON으로 내보낼 수 있습니다.";
    }
    if (!select.length) select.append(new Option("저장된 스냅샷 없음", ""));
    $("archive-open").disabled = select.value === "";
  }
  $("archive-save").onclick = () => {
    try {
      const all = localArchives(),
        current = checkpoint(),
        bytes = JSON.stringify(current);
      let i = all.findIndex((s) => JSON.stringify(s) === bytes);
      if (i < 0) {
        i = all.length;
        all.push(current);
        localStorage.setItem(archiveKey, JSON.stringify(all));
      }
      refreshArchiveList(i);
      $("archive-status").textContent = "이 브라우저에 저장했습니다.";
    } catch (err) {
      $("archive-status").textContent = "저장 실패 · JSON 내보내기를 이용하세요.";
    }
  };
  $("archive-open").onclick = () => {
    try {
      restoreCheckpoint(localArchives()[Number($("archive-list").value)]);
      $("archive-status").textContent = "복원했습니다.";
    } catch (err) {
      $("archive-status").textContent = "복원 실패 · " + err.message;
    }
  };
  $("archive-import").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      restoreCheckpoint(JSON.parse(await file.text()));
      $("archive-status").textContent = "복원했습니다.";
    } catch (err) {
      $("archive-status").textContent = "복원 실패 · " + err.message;
    }
    e.target.value = "";
  };
  $("archive-export").onclick = () => {
    const a = document.createElement("a"),
      blob = new Blob([JSON.stringify(checkpoint(), null, 2)], { type: "application/json" });
    const href = URL.createObjectURL(blob);
    a.href = href;
    a.download = "ornis-" + source + "-" + isoDay(day) + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  };
  function toast(message) {
    $("toast").textContent = message;
    $("toast").classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $("toast").classList.remove("show"), 2300);
  }
  const icon = (i, size) =>
    `<canvas class="bird-icon" data-icon="${i}" width="${size}" height="${size}" aria-hidden="true"></canvas>`;
  function paintIcons() {
    if (!artReady) return;
    document.querySelectorAll("[data-icon]").forEach((c) => {
      const context = c.getContext("2d"),
        i = Number(c.dataset.icon);
      context.clearRect(0, 0, c.width, c.height);
      BirdArt.draw(context, species[i].key, "portrait", 0, c.width / 2, c.height / 2, c.width / 64);
    });
  }
  function showDay(value, loaded=false) {
    if (persistent() && !loaded) { loadWorld(value).catch(worldError); return; }
    day = clamp(value, world().first, world().last);
    visitors = [];
    residents = [];
    replayQueue = [];
    drawOrder = [];
    nextSpawn = 0;
    refresh();
    shown=[...target]; owners=null; dirty=true;
    if (!archive && !historyPlayback && source === "observed" && day === real.last) {
      for (const v of liveStarts.values()) animateVisit(v, performance.now(), Infinity);
    }
  }
  function refresh() {
    snapshot = makeSnapshot();
    target = snapshot.shares;
    if (!shown) shown = [...target];
    const book = world(),
      latest = day === book.last;
    $("source").value = archive ? "snapshot" : source;
    $("date").textContent = dayLabel(day);
    $("date").dateTime = new Date(day * dayMs).toISOString().slice(0, 10);
    $("slider").setAttribute("aria-valuetext", dayLabel(day));
    $("slider").max = book.last - book.first;
    $("slider").value = day - book.first;
    $("live").classList.toggle("active", latest);
    $("sim").hidden = !!archive || source !== "demo";
    const found = species
      .map((b, i) => ({ b, i, n: snapshot.groups[i].length, p: target[i] }))
      .filter((row) => row.n || (persistent() && persistentFrame?.species[row.b.key]))
      .sort((a, b) => b.p - a.p);
    $("count").textContent = found.length + "종";
    $("factions").innerHTML =
      found
        .map(
          ({ b, i, n, p }) =>
            `<button class="faction" data-i="${i}"><span class="sigil" style="color:${b.color}">${icon(i, 32)}</span><span><strong>${b.ko}</strong><small>방문 ${n}회</small><span class="bar"><i style="width:${p * 100}%;background:${b.color}"></i></span></span><span class="pct" style="color:${b.color}">${pct(p)}</span></button>`,
        )
        .join("") +
      `<div class="visit"><span>미점유 지역</span><span>${pct(target[neutral])}</span></div>`;
    const chronicle = snapshot.visits.map((v) => ({
      time: v.start,
      day: v.day,
      minute: timeLabel(v),
      message:
        species[v.i].ko +
        (snapshot.groups[v.i][0] === v ? " · 첫 방문" : ""),
    }));
    for (const d of book.skips)
      if (d <= day)
        chronicle.push({
          time: d * dayMs - kst + 12 * 3600000,
          day: d,
          minute: "12:00",
          message: "1일 경과",
        });
    chronicle.sort((a, b) => b.time - a.time);
    $("events").innerHTML =
      chronicle
        .slice(0, 4)
        .map(
          (e) =>
            `<div class="event"><time>${e.day === day ? e.minute : dayLabel(e.day).slice(5)}</time><span>${e.message}</span></div>`,
        )
        .join("") || '<p class="record-empty">방문 기록 없음</p>';
    const discovered = new Set(demo.visits.map((v) => v.i));
    $("visitbuttons").innerHTML = [...discovered]
      .map(
        (i) =>
          `<button data-visit="${i}" aria-label="${species[i].ko} 모의 방문"><i class="swatch" style="background:${species[i].color}"></i>${species[i].ko}</button>`,
      )
      .join("");
    $("newbird").disabled = discovered.size === species.length;
    $("replay").disabled = !snapshot.visits.some((v) => v.day === day);
    if (selected !== null) renderDetail(selected);
    paintIcons();
    publishHistory();
  }
  function stopPlay() {
    clearInterval(playTimer);
    playTimer = null;
    historyPlayback = false;
    playbackBook = undefined;
    $("play").textContent = "날짜별 재생";
  }
  function setSource(next) {
    stopPlay();
    closeDetail();
    if(archive) {
      if(previousEditor)window.ORNISWorldEditor?.restore(previousEditor);
      archive=null;previousEditor=undefined;
      $("source").querySelector('[value="snapshot"]')?.remove();
    }
    source = next;
    worldChanged = true;
    if (!persistent()) { ++worldRequest; persistentFrame=null; }
    syncWorldControls();
    shown = null;
    owners = null;
    dirty = true;
    showDay(world().last);
  }
  function simulate(i) {
    if (archive || source !== "demo") return;
    stopPlay();
    if (day !== demo.last) showDay(demo.last);
    const start = day * dayMs - kst + (720 + Math.floor(Math.random() * 300)) * 60000;
    const v = {
      id: "demo-add-" + ++simCount,
      source: "demo",
      i,
      day,
      start,
      end: start + Math.round(randBetween(10, 75)) * 1000,
    };
    demo.visits.push(v);
    refresh();
    animateVisit(v, performance.now(), 6500);
  }
  function skip(n) {
    stopPlay();
    for (let j = 0; j < n; j++) demo.skips.push(++demo.last);
    showDay(demo.last);
  }
  function chart(i) {
    if (persistent()) {
      const st=persistentFrame.species[species[i].key];
      return st ? "<p>목표 "+st.target+"타일 · 실제 "+st.actual+"타일 · 면적 오차 "+st.area_error+"타일</p>" : "";
    }
    const book = world(),
      counts = new Map(),
      values = [];
    for (const v of snapshot.visits) {
      if (!counts.has(v.day)) counts.set(v.day, [0, 0]);
      const p = counts.get(v.day);
      p[0] += Number(v.i === i);
      p[1]++;
    }
    let numerator = 0,
      denominator = 0,
      fall = 2 ** (-1 / 7);
    const interval = Math.max(1, Math.ceil((day - book.first + 1) / 560));
    for (let d = book.first; d <= day; d++) {
      const [mine, total] = counts.get(d) || [0, 0];
      numerator = numerator * fall + mine;
      denominator = denominator * fall + total;
      if ((d - book.first) % interval === 0 || d === day)
        values.push([d, numerator / (denominator + 9)]);
    }
    const max = Math.max(0.2, ...values.map((p) => p[1])) * 1.08;
    const points = values.map(
      ([d, p]) =>
        `${20 + ((d - book.first) * 560) / Math.max(1, day - book.first)},${90 - (p / max) * 75}`,
    );
    return `<svg aria-label="날짜별 영토 점유율" viewBox="0 0 600 113" style="width:100%;background:#142020;border-radius:8px"><path d="M20 90H580 M20 52H580 M20 15H580" stroke="#405150" stroke-dasharray="4 5" fill="none"/><polygon points="20,90 ${points.join(" ")} ${points.at(-1).split(",")[0]},90" fill="${species[i].color}" opacity=".16"/><polyline points="${points.join(" ")}" stroke="${species[i].color}" stroke-width="2.5" fill="none"/><text x="20" y="105" fill="#9aa99b" font-size="10">${dayLabel(book.first)}</text><text x="580" y="105" text-anchor="end" fill="#9aa99b" font-size="10">${dayLabel(day)}</text></svg>`;
  }
  function renderDetail(i) {
    const b = species[i],
      list = snapshot.groups[i],
      ordered = [...list].sort((a, b) => b.start - a.start);
    const longest = list.reduce((n, v) => Math.max(n, (v.end - v.start) / 1000), 0);
    const metric = (name, value) => `<div class="metric"><small>${name}</small><b>${value}</b></div>`;
    $("detail").innerHTML =
      `<div class="detailtop"><h2 id="detailtitle" style="color:${b.color}">${b.ko}</h2><button id="close" aria-label="닫기">✕</button></div><div class="latin">${b.scientific}</div><div class="detailhero"><div class="portrait">${icon(i, 192)}</div><div class="metrics">${metric("선택일 영토", pct(target[i]))}${metric("누적 방문", list.length + "회")}${metric("최장 체류", Math.round(longest) + "초")}${metric("최초 발견", list.length ? dayLabel(ordered.at(-1).day).slice(5) : "—")}</div></div><h3>영토 변화</h3>${chart(i)}<h3>방문 기록 <small style="font:11px system-ui;color:var(--muted)">${source === "demo" ? "시뮬레이션" : "실제 관측"}</small></h3>${ordered
        .slice(0, 20)
        .map(
          (v, j) =>
            `<div class="visit"><span>${dayLabel(v.day)} ${timeLabel(v)}</span><span>${Math.round((v.end - v.start) / 1000)}초</span><button data-watch="${j}">재생</button></div>`,
        )
        .join("")}`;
    $("close").onclick = closeDetail;
    for (const button of $("detail").querySelectorAll("[data-watch]"))
      button.onclick = () => {
        const v = ordered[Number(button.dataset.watch)];
        closeDetail();
        stopPlay();
        showDay(v.day);
        animateVisit(v, performance.now(), clamp(v.end - v.start, 3500, 15000));
        toast(species[v.i].ko + " 방문 재생");
      };
    paintIcons();
  }
  function openDetail(i) {
    if (historyPlayback) {
      stopPlay();
      showDay(day);
    }
    focusBefore = document.activeElement;
    selected = i;
    renderDetail(i);
    $("overlay").classList.add("show");
    $("close").focus();
  }
  function closeDetail() {
    if (selected === null) return;
    selected = null;
    $("overlay").classList.remove("show");
    focusBefore?.focus();
  }
  function scheduleReplay() {
    stopPlay();
    visitors = [];
    replayQueue = [];
    const sorted = snapshot.visits.filter((v) => v.day === day).sort(chronological);
    let lastRaw = 0,
      lastDisplay = 0,
      now = performance.now();
    for (const v of sorted) {
      const start = lastRaw ? lastDisplay + clamp((v.start - lastRaw) * 0.2, 0, 1200) : now;
      replayQueue.push({ v, at: start, dwell: clamp((v.end - v.start) * 0.2, 1500, 15000) });
      lastRaw = v.start;
      lastDisplay = start;
    }
    toast("방문 " + sorted.length + "건 · 시간 간격을 줄여 재생");
  }
  function normalize(raw) {
    if (!raw || typeof raw !== "object") return null;
    if (["non_bird", "misclassified"].includes(raw.review?.status ?? raw.review_status)) return null;
    const key =
      raw.review?.status === "corrected" && raw.review.species_id
        ? raw.review.species_id
        : (raw.species_id ?? raw.predicted_species_id);
    const start = Date.parse(raw.started_at),
      end = Date.parse(raw.ended_at);
    if (
      !byId.has(key) ||
      typeof raw.observation_id !== "string" ||
      !raw.observation_id.trim() ||
      !Number.isFinite(start) ||
      !Number.isFinite(end) ||
      end < start
    )
      return null;
    return {
      id: raw.observation_id,
      i: byId.get(key),
      start,
      end,
      day: dayOf(start),
      source: "observed",
    };
  }
  function extendObservedTimeline(d) {
    if (!real.visits.length && !liveStarts.size) real.first = real.last = d;
    else {
      real.first = Math.min(real.first, d);
      real.last = Math.max(real.last, d);
    }
  }
  function insertReal(v) {
    if (knownIds.has(v.id)) return false;
    knownIds.add(v.id);
    extendObservedTimeline(v.day);
    real.visits.push(v);
    return true;
  }
  $("import").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text()),
        rows = Array.isArray(data) ? data : data.items;
      if (!Array.isArray(rows)) throw Error("관측 배열 또는 items 배열이 필요합니다.");
      if (worldInfo?.world_id) await sendVisits(rows.map(normalize).filter(Boolean));
      let added = 0,
        duplicates = 0,
        skipped = 0;
      for (const raw of rows) {
        const v = normalize(raw);
        if (!v) skipped++;
        else if (insertReal(v)) added++;
        else duplicates++;
      }
      real.visits.sort((a, b) => a.start - b.start);
      if (!persistent()) setSource("observed");
      $("import-status").textContent =
        `추가 ${added}건 · 중복 ${duplicates}건 · 대상 외/형식 오류 ${skipped}건`;
    } catch (err) {
      $("import-status").textContent = "불러오기 실패 · " + err.message;
    }
    e.target.value = "";
  };

  // Original island geometry, winding footpaths, shoreline and seven-day allocation model.
  let coastPhase = 0;
  function noise(x, y) {
    x += 31 * coastPhase;
    y -= 19 * coastPhase;
    return (
      Math.sin(x * 0.018 + y * 0.013) * 0.6 +
      Math.sin(x * 0.041 - y * 0.032) * 0.23 +
      Math.cos(y * 0.062 + x * 0.011) * 0.17
    );
  }
  function radius(a) {
    return 1 + 0.055 * Math.sin(a * 3 + 1 + coastPhase) + 0.035 * Math.cos(a * 5 - 1 - coastPhase) + 0.022 * Math.sin(a * 9 + 2 * coastPhase);
  }
  function norm(x, y) {
    let a = Math.atan2((y - cy) / 299, (x - cx) / 435);
    return Math.hypot((x - cx) / 435, (y - cy) / 299) / radius(a);
  }
  const cells = [];
  const cellIndex = new Map();
  let angleOrder, outerOrder, clearances;
  function rebuildIsland(seed) {
    coastPhase = seed ? rng(seed)() * 2 * Math.PI : 0;
    cells.length = 0;
    cellIndex.clear();
    for (let y = 8; y < H; y += step)
      for (let x = 8; x < W; x += step) {
        let r = norm(x, y);
        if (r < 1 && Math.hypot((x - cx) / 1.16, (y - cy) / 0.9) > 113) {
          let a = Math.atan2(y - cy, x - cx) + Math.PI / 2;
          let ang = (a + Math.PI * 2 + noise(x, y) * 0.2 + 0.045 * Math.sin(r * 15)) % (Math.PI * 2);
          let c = { x, y, r, ang, n: noise(x, y), owner: -1 };
          cellIndex.set(`${x},${y}`, cells.length);
          cells.push(c);
        }
      }
    outerOrder = cells
      .map((c, i) => i)
      .sort((a, b) => cells[b].r + cells[b].n * 0.13 - (cells[a].r + cells[a].n * 0.13));
    angleOrder = cells.map((c, i) => i).sort((a, b) => cells[a].ang - cells[b].ang);
    clearances = new Int8Array(cells.length);
  }

  const terrain = document.createElement("canvas");
  terrain.width = W;
  terrain.height = H;
  let habitatScene, sceneOwners, sceneStyle, sceneProps=[], stampedLand;
  const footpaths = [0.4, 2.2, 3.7, 5.2].map(a => [
    [cx + Math.cos(a) * 120, cy + Math.sin(a) * 101],
    [cx + Math.cos(a + .16) * 235, cy + Math.sin(a + .16) * 165],
    [cx + Math.cos(a) * 408, cy + Math.sin(a) * 276],
  ]);
  const pathSamples = footpaths.flatMap(([p,c,q]) =>
    Array.from({length:25},(_,i) => {
      const t=i/24, s=1-t;
      return [s*s*p[0]+2*s*t*c[0]+t*t*q[0], s*s*p[1]+2*s*t*c[1]+t*t*q[1]];
    }));
  function blockedProp(p,art) {
    const [,,w,h] = art.frames.summer, [ax,ay] = art.anchor;
    const x = p.x-ax, y = p.y-ay;
    // Reserve the bowl, paths, and coastline before placing a full-size sprite.
    const dx = cx-clamp(cx,x,x+w), dy = cy-clamp(cy,y,y+h);
    if ((dx/140)**2+(dy/109)**2 < 1) return true;
    if ([[x,y],[x+w,y],[x,y+h],[x+w,y+h]].some(([a,b])=>norm(a,b)>.99)) return true;
    return pathSamples.some(([a,b])=>(a-p.x)**2+(b-p.y)**2<13**2);
  }
  function drawTerrain() {
    const ctx = terrain.getContext("2d");
    function pathIsland() {
      ctx.beginPath();
      for (let j = 0; j <= 180; j++) {
        let a = (j / 180) * Math.PI * 2,
          r = radius(a),
          x = cx + 435 * r * Math.cos(a),
          y = cy + 299 * r * Math.sin(a);
        j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.closePath();
    }
    let bg = ctx.createRadialGradient(cx, cy, 90, cx, cy, 570);
    bg.addColorStop(0, "#3d5150");
    bg.addColorStop(1, "#1d302f");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    ctx.save();
    ctx.translate(0, 9);
    pathIsland();
    ctx.shadowColor = "#07161699";
    ctx.shadowBlur = 30;
    ctx.fillStyle = "#0b1a1a";
    ctx.fill();
    ctx.restore();
    pathIsland();
    ctx.fillStyle = "#a4a987";
    ctx.fill();
    ctx.save();
    pathIsland();
    ctx.clip();
    let colors = species.map((s) => s.color).concat("#a7aa88");
    for (let i = 0; i < cells.length; i++) {
      let c = cells[i],
        o = owners[i];
      ctx.fillStyle = colors[o] || colors[neutral];
      ctx.fillRect(c.x - step / 2, c.y - step / 2, step + 1, step + 1);
      if (hover === o) {
        ctx.fillStyle = "#ffffff13";
        ctx.fillRect(c.x - step / 2, c.y - step / 2, step, step);
      }
      ctx.fillStyle =
        c.n > 0 ? `rgba(255,248,214,${Math.abs(c.n) * 0.09})` : `rgba(33,48,31,${Math.abs(c.n) * 0.09})`;
      ctx.fillRect(c.x - step / 2, c.y - step / 2, step, step);
    }
    if (sceneOwners !== owners || sceneStyle !== worldStyle) {
      const habitats = species.map(b=>AtlasEnvironment.habitatFor(b.key,worldStyle.overrides,worldStyle.seed));
      habitatScene = OrnisTerrain.makeScene({cells,owners,species,habitats,step,seed:worldStyle.seed,blocked:blockedProp,frame:persistent()?persistentFrame:null});
      sceneOwners = owners;
      sceneStyle = worldStyle;
    }
    OrnisTerrain.paintGround(ctx,habitatScene,env);
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i < cells.length; i++) {
      let c = cells[i],
        o = owners[i],
        right = cellIndex.get(`${c.x + step},${c.y}`),
        down = cellIndex.get(`${c.x},${c.y + step}`);
      if (right !== undefined && owners[right] !== o) {
        ctx.moveTo(c.x + step / 2, c.y - step / 2);
        ctx.lineTo(c.x + step / 2, c.y + step / 2);
      }
      if (down !== undefined && owners[down] !== o) {
        ctx.moveTo(c.x - step / 2, c.y + step / 2);
        ctx.lineTo(c.x + step / 2, c.y + step / 2);
      }
    }
    ctx.strokeStyle = "#4b544b88";
    ctx.lineWidth = 3.5;
    ctx.stroke();
    ctx.strokeStyle = "#f8e9c9c9";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // permanent footpaths to the basin
    for (const [start,bend,end] of footpaths) {
      ctx.beginPath();
      ctx.moveTo(...start);
      ctx.quadraticCurveTo(...bend,...end);
      ctx.strokeStyle = "#e8d4aa65";
      ctx.lineWidth = 9;
      ctx.stroke();
      ctx.strokeStyle = "#74694b48";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 7]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const placed=window.AtlasPainter?.draw(ctx,worldStyle,env,habitatScene) || [];
    sceneProps=placed.length ? [...habitatScene.props,...placed].sort((a,b)=>a.y-b.y) : habitatScene.props;
    if(placed.length) {
      stampedLand=new Path2D();
      for(let j=0;j<180;j++) {
        const a=j*Math.PI/90,r=radius(a),x=cx+435*r*Math.cos(a),y=cy+299*r*Math.sin(a);
        if(j) stampedLand.lineTo(x,y); else stampedLand.moveTo(x,y);
      }
      stampedLand.closePath();
      stampedLand.moveTo(cx+137,cy);
      stampedLand.ellipse(cx,cy,137,106,0,0,Math.PI*2);
    }
    ctx.restore();
    pathIsland();
    ctx.strokeStyle = "#d1cba5";
    ctx.lineWidth = 3;
    ctx.stroke();

    // basin: per-pixel stone ring and seasonal water, then a few seasonal floaters
    ctx.drawImage(basinArt(env), cx - BASIN.ox, cy - BASIN.oy);
    basinFloaters(ctx, env);
  }
  // Central basin, drawn per pixel so it has the same hard 1px edges, outlines, shading and
  // seasonal touches as the world assets. Birds land on the ring at 123 × 93 around (cx, cy - 7).
  const RIM = { y: -7, rx: 132, ry: 101 }, // top face of the stone ring, outer edge
    LIP = { y: -7, rx: 114, ry: 84 }, // inner edge of the ring
    POOL = { y: -3, rx: 111, ry: 79 }, // water surface, a little below the ring
    WALL = 10, // visible height of the outer wall
    BASIN = { ox: 146, oy: 110, w: 292, h: 234 };
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const STONE = {
    top: rgb("#cfc5a7"), light: rgb("#e7dec4"), speck: rgb("#bcb295"), seam: rgb("#aba186"),
    lip: rgb("#978e75"), outline: rgb("#4c4a40"),
    wallTop: rgb("#aca389"), wallLow: rgb("#7d7866"), wallSeam: rgb("#696555"),
    innerTop: rgb("#99937f"), innerLow: rgb("#6c6f63"), wet: rgb("#4b6663"),
  };
  const SKY = rgb("#b4d3cf"), SHALLOW = rgb("#7aa9ab"), SNOW = [rgb("#ecf1f2"), rgb("#d0d9de")], SHADOW = [18, 30, 28];
  // Moss on the ring follows the season like the moss on the world's rocks and ledges.
  const MOSS = {
    spring: ["#93a666", "#718b53", "#5d7647"],
    summer: ["#62875a", "#4b6f4c", "#3d5c43"],
    autumn: ["#b9693f", "#cf8c4b", "#8b5a3c"],
    winter: ["#8a8a76", "#74755f", "#62604f"],
  };
  const MOSS_AT = [0.3, 2.8, 3.4, 4.05, 4.95, 5.75];
  const SEAMS = Array.from({ length: 14 }, (_, k) => (k + 0.5) * (Math.PI / 7));
  const SEAM_DIRS = SEAMS.map((a) => Math.atan2(RIM.ry * Math.sin(a), RIM.rx * Math.cos(a)));
  function basinNoise(x, y, s) {
    let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ Math.imul(s, 2246822519);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }
  // Value noise on a coarse grid, blended so snow settles in soft-edged drifts, not speckle.
  function smoothNoise(x, y, cell, s) {
    const gx = x / cell, gy = y / cell, x0 = Math.floor(gx), y0 = Math.floor(gy);
    const fx = gx - x0, fy = gy - y0, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const top = basinNoise(x0, y0, s) * (1 - sx) + basinNoise(x0 + 1, y0, s) * sx;
    const bottom = basinNoise(x0, y0 + 1, s) * (1 - sx) + basinNoise(x0 + 1, y0 + 1, s) * sx;
    return top * (1 - sy) + bottom * sy;
  }
  const inside = (x, y, E) => (x / E.rx) ** 2 + ((y - E.y) / E.ry) ** 2;
  const halfHeight = (x, E) => E.ry * Math.sqrt(Math.max(0, 1 - (x / E.rx) ** 2));
  const basinCache = new Map(),
    scratch = document.createElement("canvas").getContext("2d");
  function basinArt(env) {
    const waterTexture = OrnisTerrain.texture(scratch, "open_water", env.season);
    const key = [env.season, env.snowStage, waterTexture ? 1 : 0].join("|");
    if (basinCache.has(key)) return basinCache.get(key);
    const out = document.createElement("canvas");
    out.width = BASIN.w;
    out.height = BASIN.h;
    const g = out.getContext("2d", { willReadFrequently: true });
    g.fillStyle = waterTexture || "#467680";
    g.fillRect(0, 0, BASIN.w, BASIN.h);
    const src = g.getImageData(0, 0, BASIN.w, BASIN.h).data,
      img = g.createImageData(BASIN.w, BASIN.h),
      px = img.data;
    const moss = MOSS[env.season].map(rgb);
    const snowCover = env.snow ? ({ thin: 0.4, deep: 0.85, thaw: 0.2 }[env.snowStage] ?? 0.85) : 0;
    for (let j = 0; j < BASIN.h; j++) {
      for (let i = 0; i < BASIN.w; i++) {
        const x = i - BASIN.ox + 0.5,
          y = j - BASIN.oy + 0.5,
          o = (j * BASIN.w + i) * 4;
        const dither = (BAYER[(j & 3) * 4 + (i & 3)] + 0.5) / 16,
          n = basinNoise(i, j, 7);
        const eRim = inside(x, y, RIM),
          eLip = inside(x, y, LIP),
          ePool = inside(x, y, POOL);
        let c = null,
          alpha = 255;
        if (ePool <= 1) {
          // Water: the seasonal open-water texture, lifted toward shallow basin water, with the
          // sky reflected in stepped bands on the far half and the ring's shadow along the back.
          c = mix([src[o], src[o + 1], src[o + 2]], SHALLOW, 0.35);
          const fromBack = y - (POOL.y - halfHeight(x, POOL));
          if (fromBack < 6 || (fromBack < 8 && dither < 0.5)) c = c.map((v) => v * 0.8);
          else {
            // Band edges are dithered over about two pixels so the steps read as light, not as a disc.
            const sky = Math.hypot(x / (POOL.rx * 0.86), (y - POOL.y + 22) / (POOL.ry * 0.56)),
              edge = (dither - 0.5) * 0.06;
            if (sky + edge < 0.55) c = mix(c, SKY, 0.22);
            else if (sky + edge * 1.6 < 1) c = mix(c, SKY, 0.11);
          }
          if ((1 - Math.sqrt(ePool)) * 90 < 2) c = c.map((v) => v * 0.84);
        } else if (eLip <= 1) {
          // Inner wall: visible on the far side, in shadow under the near lip.
          if (y > POOL.y) c = STONE.wet;
          else {
            const top = LIP.y - halfHeight(x, LIP),
              bottom = Math.abs(x) < POOL.rx ? POOL.y - halfHeight(x, POOL) : POOL.y;
            c = mix(STONE.innerTop, STONE.innerLow, Math.min(1, Math.max(0, (y - top) / Math.max(1, bottom - top))));
            if ((Math.sqrt(ePool) - 1) * 80 < 1.5) c = STONE.wet;
            else if (n < 0.06) c = c.map((v) => v * 0.92);
          }
        } else if (eRim <= 1) {
          // Top of the ring: outline and highlight on the outer edge, a darker lip inside,
          // carved block seams, speckle, seasonal moss and snow.
          const dOut = (1 - Math.sqrt(eRim)) * 105,
            dIn = (Math.sqrt(eLip) - 1) * 95,
            back = y < RIM.y;
          const dir = Math.atan2(y - RIM.y, x),
            ring = ((Math.atan2((y - RIM.y) / RIM.ry, x / RIM.rx) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
          c = STONE.top;
          if (dOut < 1 && back) c = STONE.outline;
          else if (dOut < 2) c = STONE.light;
          else if (dIn < 1) c = STONE.lip;
          else if (SEAM_DIRS.some((d) => Math.abs(x * Math.sin(d) - (y - RIM.y) * Math.cos(d)) < 0.55 && Math.cos(dir - d) > 0)) c = STONE.seam;
          else if (n < 0.07) c = STONE.speck;
          else if (n > 0.965) c = STONE.light;
          const mossy = MOSS_AT.some((m) => Math.abs(((ring - m + 3 * Math.PI) % (2 * Math.PI)) - Math.PI) < 0.11 * (0.6 + basinNoise(Math.round(m * 10), 0, 3)));
          if (mossy && dOut < 6 && dOut >= (back ? 1 : 0) && basinNoise(i >> 1, j >> 1, 11) < 0.62) c = moss[Math.floor(n * 3)];
          if (snowCover && smoothNoise(i, j, 9, 5) + (n - 0.5) * 0.08 < snowCover && !(dOut < 1 && back))
            c = !back && dOut < 2 ? SNOW[1] : SNOW[0];
        } else if (Math.abs(x) < RIM.rx && y > RIM.y && y <= RIM.y + halfHeight(x, RIM) + WALL) {
          // Outer wall seen from the front: lit from the upper left, block seams, outlined base.
          const top = RIM.y + halfHeight(x, RIM),
            t = (y - top) / WALL;
          c = mix(STONE.wallTop, STONE.wallLow, t).map((v) => v * (1.04 - 0.08 * (x / RIM.rx + 1) / 2));
          if (SEAMS.some((a) => Math.sin(a) > 0 && Math.abs(x - RIM.rx * Math.cos(a)) < 0.5)) c = STONE.wallSeam;
          if (y > top + WALL - 1 || Math.abs(x) > RIM.rx - 1.2) c = STONE.outline;
          else if (n < 0.05) c = c.map((v) => v * 0.9);
        } else if (inside(x - 5, y - 13, { y: 0, rx: 138, ry: 103 }) <= 1) {
          // Contact shadow with a dithered edge, like the world props' shadows.
          if (inside(x - 5, y - 13, { y: 0, rx: 138, ry: 103 }) > 0.9 && dither >= 0.5) continue;
          c = SHADOW;
          alpha = 105;
        }
        if (!c) continue;
        px[o] = c[0];
        px[o + 1] = c[1];
        px[o + 2] = c[2];
        px[o + 3] = alpha;
      }
    }
    g.putImageData(img, 0, 0);
    basinCache.set(key, out);
    return out;
  }
  // Seasonal floaters from the world catalogue: petals while the cherries shed, then leaves.
  function basinFloaters(g, env) {
    const shedding = env.season === "spring" && (!env.bloomStage || ["full", "falling"].includes(env.bloomStage));
    const key = shedding ? "floating_petals" : ["autumn", "winter"].includes(env.season) ? "floating_leaves" : null;
    if (!key) return;
    const spots = [[-64, -40], [52, -52], [-18, -60]].slice(0, env.season === "winter" ? 1 : env.season === "autumn" ? 2 : 3);
    for (const [x, y] of spots) OrnisTerrain.draw(g, key, cx + x, cy + y, env);
  }
  // Small drip rings on the water, plotted pixel by pixel.
  function basinRipples(time) {
    if (reducedMotion.matches) return;
    for (let j = 0; j < 3; j++) {
      const phase = time / 4200 + j / 3,
        cycle = Math.floor(phase),
        t = phase - cycle;
      const u = basinNoise(cycle, j, 31) * Math.PI * 2,
        r = Math.sqrt(basinNoise(cycle, j, 47)) * 0.62;
      const x = Math.round(cx + Math.cos(u) * POOL.rx * r),
        y = Math.round(cy + POOL.y + Math.sin(u) * POOL.ry * r);
      const rx = 2 + t * 13,
        ry = rx * 0.5,
        steps = Math.max(10, Math.round(rx * 3.2));
      ctx.fillStyle = `rgba(226,240,234,${((1 - t) * 0.5).toFixed(3)})`;
      for (let s = 0; s < steps; s++) {
        const a = (s / steps) * Math.PI * 2;
        ctx.fillRect(Math.round(x + Math.cos(a) * rx), Math.round(y + Math.sin(a) * ry), 1, 1);
      }
    }
  }
  function pixelEllipse(x, y, rx, ry) {
    for (let dy = -ry; dy <= ry; dy++) {
      const w = Math.round(rx * Math.sqrt(Math.max(0, 1 - (dy / (ry + 0.5)) ** 2)));
      ctx.fillRect(x - w, y + dy, w * 2 + 1, 1);
    }
  }
  // Sun or moon reflected in the basin. With north up it rises on the east (right) rim,
  // passes the south (front) side at midday and sets on the west (left) rim.
  const overcast = { cloudy: 0.35, fog: 0.25, wet: 0.5, rain: 0.2, sleet: 0.2, snow: 0.25 };
  function skyReflection(time) {
    const sun = env?.sunPath ?? null, moon = env?.moonPath ?? null;
    const path = sun ?? moon;
    if (path === null) return;
    const strength = (sun !== null ? env.sunlight : 1) * (overcast[env.weather] ?? 1);
    if (strength < 0.02) return;
    const a = Math.PI * path,
      reach = 0.78 - 0.3 * Math.sin(a),
      x = Math.round(cx + Math.cos(a) * POOL.rx * reach),
      y = Math.round(cy + POOL.y + Math.sin(a) * POOL.ry * reach);
    const warm = sun !== null && env.phase !== "day";
    const core = sun === null ? "236,242,240" : warm ? "255,206,150" : "255,247,222";
    const k = sun === null ? 0.8 : 1;
    const shimmer = reducedMotion.matches ? 0 : time * 0.004;
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(cx, cy + POOL.y, POOL.rx - 2, POOL.ry - 2, 0, 0, Math.PI * 2);
    ctx.clip();
    ctx.globalCompositeOperation = "screen";
    // Stepped pixel halo and disc, the way the world art draws glows.
    ctx.fillStyle = `rgba(${core},${0.13 * strength})`;
    pixelEllipse(x, y, Math.round(24 * k), Math.round(9 * k));
    ctx.fillStyle = `rgba(${core},${0.2 * strength})`;
    pixelEllipse(x, y, Math.round(14 * k), Math.round(5 * k));
    ctx.fillStyle = `rgba(${core},${0.95 * strength})`;
    pixelEllipse(x, y, Math.round(6 * k), Math.round(2 * k));
    // Broken horizontal glints, like the disc caught on small ripples.
    for (let i = 0; i < 4; i++) {
      const w = (7 + 5 * Math.sin(shimmer + i * 1.7)) * k,
        gy = y + (i - 1.5) * 6 * k;
      ctx.fillStyle = `rgba(${core},${(0.35 + 0.25 * Math.sin(shimmer * 1.3 + i)) * strength})`;
      ctx.fillRect(Math.round(x - w / 2 + (i % 2 ? 6 : -6) * k), Math.round(gy), Math.round(w), 1);
    }
    ctx.restore();
  }
  function compass() {
    ctx.save();
    ctx.translate(933, 635);
    ctx.strokeStyle = "#d1c6a7";
    ctx.fillStyle = "#d1c6a7";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, -27);
    ctx.lineTo(-7, 9);
    ctx.lineTo(0, 4);
    ctx.lineTo(7, 9);
    ctx.closePath();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, -27);
    ctx.lineTo(0, 4);
    ctx.lineTo(-7, 9);
    ctx.closePath();
    ctx.fill();
    ctx.font = "12px Georgia";
    ctx.textAlign = "center";
    ctx.restore();
  }
  const allocationOrder = [
    ...new Set([
      ...seedKeys.filter((key) => byKey.has(key)).map((key) => byKey.get(key)),
      ...species.map((_, i) => i),
    ]),
  ];
  const cellAt = (x, y) =>
    cellIndex.get(Math.round(x / step) * step + "," + Math.round(y / step) * step);
  const owned = (i, x, y) => owners?.[cellAt(x, y)] === i;
  let footprints = [];
  function buildFootprints() {
    return species.map((b) => {
      let left = 0,
        right = 0,
        top = 0,
        bottom = 0;
      for (const action of ["idle", "move", "sleep", "peck", "preen"]) {
        const [ax, ay] = ORNIS.manifest.animations[action].anchor;
        for (const [ox, oy, w, h] of b.frames[action]) {
          const scale = Math.max(1, Math.floor(64 / w));
          for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) {
              if (!atlasPixels.data[((oy + y) * atlasPixels.width + ox + x) * 4 + 3]) continue;
              left = Math.min(left, (x - ax) * scale);
              right = Math.max(right, (x + 1 - ax) * scale);
              top = Math.min(top, (y - ay) * scale);
              bottom = Math.max(bottom, (y + 1 - ay) * scale);
            }
        }
      }
      const width = Math.max(-left, right);
      return {
        x: Math.ceil((width + step / 2) / step),
        up: Math.ceil((-top + 3 + step / 2) / step),
        down: Math.ceil((bottom + step / 2) / step),
      };
    });
  }
  function canStand(i, x, y) {
    const index = cellAt(x, y);
    if (index === undefined || owners[index] !== i || !footprints.length) return false;
    if (clearances[index]) return clearances[index] > 0;
    const c = cells[index],
      f = footprints[i];
    for (let row = -f.up; row <= f.down; row++)
      for (let col = -f.x; col <= f.x; col++) {
        if (!owned(i, c.x + col * step, c.y + row * step)) {
          clearances[index] = -1;
          return false;
        }
      }
    clearances[index] = 1;
    return true;
  }
  function allocate() {
    owners = new Int16Array(cells.length).fill(neutral);
    clearances.fill(0);
    if (persistent() && persistentFrame) {
      homeCells=species.map(()=>[]);
      for (const [index,[key]] of Object.entries(persistentFrame.territory)) {
        if (!byKey.has(key)) continue;
        const i=byKey.get(key); owners[index]=i;homeCells[i].push(cells[index]);
      }
      dirty=true; return;
    }
    const neutralCount = Math.round(shown[neutral] * cells.length);
    const outer = new Set(outerOrder.slice(0, neutralCount));
    const rest = angleOrder.filter((i) => !outer.has(i));
    const den = Math.max(1e-12, 1 - shown[neutral]);
    homeCells = species.map(() => []);
    let start = 0,
      cumulative = 0;
    allocationOrder.forEach((i, k) => {
      cumulative += shown[i];
      const end =
        k === allocationOrder.length - 1 ? rest.length : Math.round((cumulative / den) * rest.length);
      for (let j = start; j < end; j++) {
        const index = rest[j];
        owners[index] = i;
        homeCells[i].push(cells[index]);
      }
      start = end;
    });
    dirty = true;
  }
  function labelPosition(i) {
    const land = homeCells[i];
    if (land.length < 40) return null;
    let x = 0,
      y = 0;
    for (const c of land) {
      x += c.x;
      y += c.y;
    }
    x /= land.length;
    y /= land.length;
    let dx = x - cx,
      dy = y - cy,
      dist = Math.hypot(dx, dy);
    if (dist < 175) {
      x = cx + (dx * 175) / Math.max(1, dist);
      y = cy + (dy * 175) / Math.max(1, dist);
    }
    if (!owned(i, x, y)) {
      const cell = land.reduce((best, c) =>
        (c.x - x) ** 2 + (c.y - y) ** 2 < (best.x - x) ** 2 + (best.y - y) ** 2 ? c : best,
      );
      x = cell.x;
      y = cell.y;
    }
    return { x, y };
  }
  let labels = [];
  function drawLabels() {
    labels = [];
    const sorted = species.map((_, i) => i).sort((a, b) => shown[b] - shown[a]);
    for (const i of sorted) {
      const point = labelPosition(i);
      if (!point || labels.some((l) => Math.abs(l.x - point.x) < 115 && Math.abs(l.y - point.y) < 34))
        continue;
      const { x, y } = point;
      labels.push({ i, x, y });
      ctx.save();
      ctx.translate(x, y);
      ctx.fillStyle = "#1c2b2bdc";
      ctx.beginPath();
      ctx.roundRect(-57, -15, 114, 30, 7);
      ctx.fill();
      ctx.strokeStyle = hover === i ? "#fff1c8" : species[i].color;
      ctx.lineWidth = hover === i ? 2.4 : 1;
      ctx.stroke();
      ctx.fillStyle = species[i].color;
      ctx.font = "600 16px system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(species[i].ko, 0, 0);
      ctx.restore();
    }
  }
  // Per-state dwell range in seconds, followed by weighted next-state transitions.
  const behaviors = {
    idle: { seconds: [1.4, 4], next: { move: 38, preen: 24, peck: 27, sleep: 11 } },
    move: { seconds: [0.65, 1.35], next: { idle: 52, peck: 33, preen: 15 } },
    sleep: { seconds: [3.2, 7], next: { idle: 75, preen: 25 } },
    peck: { seconds: [0.9, 2], next: { idle: 48, move: 33, peck: 19 } },
    preen: { seconds: [1.2, 3.2], next: { idle: 48, sleep: 16, move: 36 } },
  };
  function choose(rows) {
    let r = Math.random() * rows.reduce((a, b) => a + b[1], 0);
    for (const [value, weight] of rows) {
      r -= weight;
      if (r < 0) return value;
    }
    return rows.at(-1)?.[0];
  }
  const CAP = 18,
    RIM_SLOTS = 12;
  function setBehavior(a, action, now) {
    a.action = action;
    a.since = now;
    a.until = now + 1000 * randBetween(...behaviors[action].seconds);
    if (action !== "move") return;
    a.fromX = a.x;
    a.fromY = a.y;
    a.toX = a.x;
    a.toY = a.y;
    for (let attempt = 0; attempt < 12; attempt++) {
      const angle = randBetween(0, Math.PI * 2),
        length = randBetween(8, 24);
      const dx = Math.cos(angle) * length,
        dy = Math.sin(angle) * length * 0.65;
      if (![0.2, 0.4, 0.6, 0.8, 1].every((t) => canStand(a.i, a.x + dx * t, a.y + dy * t))) continue;
      a.toX += dx;
      a.toY += dy;
      a.flip = dx < 0;
      break;
    }
  }
  function updateResidents(now) {
    const keep = [];
    for (const a of residents) {
      if (now > a.expires || !homeCells[a.i].length) continue;
      if (!canStand(a.i, a.x, a.y)) {
        const land = homeCells[a.i].filter((c) => canStand(a.i, c.x, c.y));
        if (!land.length) continue;
        const near = land.reduce((best, c) =>
          (c.x - a.x) ** 2 + (c.y - a.y) ** 2 < (best.x - a.x) ** 2 + (best.y - a.y) ** 2 ? c : best,
        );
        a.x = near.x;
        a.y = near.y;
        a.born = now;
        setBehavior(a, "idle", now);
      }
      if (now >= a.until) setBehavior(a, choose(Object.entries(behaviors[a.action].next)), now);
      if (a.action === "move") {
        const t = ease(clamp((now - a.since) / (a.until - a.since), 0, 1));
        const x = a.fromX + (a.toX - a.fromX) * t,
          y = a.fromY + (a.toY - a.fromY) * t;
        if (canStand(a.i, x, y)) {
          a.x = x;
          a.y = y;
        } else setBehavior(a, "idle", now);
      }
      a.alpha = clamp(Math.min(now - a.born, a.expires - now) / 450, 0, 1);
      keep.push(a);
    }
    residents = keep.slice(0, Math.max(0, CAP - visitors.length));
    if (now < nextSpawn) return;
    const landFraction = 1 - shown[neutral];
    nextSpawn = now + randBetween(650, 1350) / Math.max(0.13, landFraction);
    const capacity = Math.min(12, Math.ceil(landFraction * 14), CAP - visitors.length);
    if (residents.length >= capacity) return;
    const counts = species.map(() => 0);
    for (const a of residents) counts[a.i]++;
    const weights = homeCells
      .map((cells, i) => [
        i,
        cells.length >= 8 && counts[i] < Math.ceil(shown[i] * 14) ? cells.length : 0,
      ])
      .filter((row) => row[1]);
    if (!weights.length) return;
    const i = choose(weights),
      land = homeCells[i];
    let c;
    for (let attempt = 0; attempt < 32; attempt++) {
      const candidate = land[Math.floor(Math.random() * land.length)];
      if (canStand(i, candidate.x, candidate.y)) {
        c = candidate;
        break;
      }
    }
    if (!c) return;
    const a = {
      kind: "ambient",
      i,
      x: c.x,
      y: c.y,
      flip: Math.random() < 0.5,
      born: now,
      expires: now + randBetween(14000, 34000),
      alpha: 0,
    };
    setBehavior(a, "idle", now);
    residents.push(a);
  }
  function animateVisit(v, now, dwell) {
    if (visitors.some((a) => a.id === v.id)) return false;
    const taken = new Set(visitors.map((a) => a.slot));
    let slot = 0;
    while (taken.has(slot) && slot < RIM_SLOTS) slot++;
    if (slot === RIM_SLOTS) return false;
    const angle = -Math.PI * 0.7 + (2 * Math.PI * ((slot * 5) % RIM_SLOTS)) / RIM_SLOTS;
    const x = cx + 123 * Math.cos(angle),
      y = cy - 7 + 93 * Math.sin(angle);
    const side = x >= cx ? 1 : -1;
    const a = {
      id: v.id,
      i: v.i,
      kind: v.source,
      slot,
      landX: x,
      landY: y,
      side,
      x: x + side * randBetween(175, 290),
      y: y - randBetween(80, 150),
      arrived: now + 1000,
      departure: now + 1000 + dwell,
      born: now,
      since: now,
      action: "fly",
      flip: side > 0,
      alpha: 1,
    };
    a.fromX = a.x;
    a.fromY = a.y;
    if (residents.length + visitors.length >= CAP) residents.pop();
    visitors.push(a);
    return true;
  }
  function updateVisitors(now) {
    while (replayQueue.length && replayQueue[0].at <= now && visitors.length < RIM_SLOTS) {
      const r = replayQueue.shift();
      animateVisit(r.v, now, r.dwell);
    }
    visitors = visitors.filter((a) => now < a.departure + 1100);
    for (const a of visitors) {
      if (now < a.arrived) {
        const t = ease(clamp((now - a.born) / (a.arrived - a.born), 0, 1));
        a.x = a.fromX + (a.landX - a.fromX) * t;
        a.y = a.fromY + (a.landY - a.fromY) * t;
        a.lift = Math.sin(t * Math.PI) * 22 + (1 - t) * 16;
        a.alpha = Math.min(1, t * 4);
        a.action = "fly";
      } else if (now < a.departure) {
        a.lift = 0;
        a.alpha = 1;
        a.x = a.landX;
        a.y = a.landY;
        a.flip = a.x > cx;
        const t = (now - a.arrived) % 4100,
          next = t < 1700 ? "idle" : "drink";
        if (next !== a.action) {
          a.action = next;
          a.since = now;
        }
      } else {
        if (a.action !== "fly") {
          a.action = "fly";
          a.since = now;
        }
        const t = ease(clamp((now - a.departure) / 1100, 0, 1));
        a.x = a.landX + a.side * 220 * t;
        a.y = a.landY - 75 * t;
        a.lift = 42 * t;
        a.flip = a.side < 0;
        a.alpha = Math.min(1, (1 - t) * 4);
      }
    }
  }
  function paintBird(a, now) {
    const b = species[a.i],
      action = a.action,
      len = b.frames[action].length;
    const fps = ORNIS.manifest.animations[action].fps;
    const f = Math.floor((Math.max(0, now - a.since) * fps) / 1000) % len;
    let lift = a.lift || 0;
    if (action === "move") lift += Math.abs(Math.sin((Math.PI * (now - a.since)) / 250)) * 2;
    const rect = b.frames[action][f],
      [, , width, height] = rect;
    const [ax, ay] = ORNIS.manifest.animations[action].anchor;
    const scale = Math.max(1, Math.floor(64 / width)),
      x = Math.round(a.x),
      ground = Math.round(a.y);
    const airborneOffset =
      action === "fly" ? (ORNIS.manifest.animations.idle.anchor[1] - ay) * scale : 0;
    const anchorY = Math.round(ground - lift - airborneOffset);
    ctx.save();
    ctx.globalAlpha = a.alpha;
    const shadow = Math.max(0.4, 1 - lift / 85);
    ctx.beginPath();
    ctx.ellipse(x + 2, ground + 1, 12 * shadow, 4 * shadow, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(32,45,28," + 0.27 * shadow + ")";
    ctx.fill();
    // Project the world point before drawing so a fractional map zoom cannot split the anchor pixel.
    const sx = Math.round((x - cx) * zoom + cx),
      sy = Math.round((anchorY - cy) * zoom + cy);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    BirdArt.draw(ctx, b.key, action, f, sx, sy, scale * zoom, a.flip);
    ctx.restore();
    const pixelScale = scale * zoom;
    const left = sx + (a.flip ? -Math.round((width - ax) * pixelScale) : Math.round(-ax * pixelScale));
    a.bound = {
      left,
      top: sy + Math.round(-ay * pixelScale),
      w: Math.round(width * pixelScale),
      h: Math.round(height * pixelScale),
      rect,
    };
  }
  function hitSprite(a, sx, sy) {
    const p = a.bound;
    if (!p || a.alpha <= 0.2 || sx < p.left || sx >= p.left + p.w || sy < p.top || sy >= p.top + p.h)
      return false;
    const [ox, oy, w, h] = p.rect;
    const px = Math.floor(((sx - p.left) * w) / p.w),
      py = Math.floor(((sy - p.top) * h) / p.h);
    return (
      atlasPixels.data[4 * ((oy + py) * atlasPixels.width + ox + (a.flip ? w - 1 - px : px)) + 3] > 0
    );
  }
  let worldStyle, env, nextClockCheck = 0, lastDayKey, worldChanged = true;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  window.addEventListener("ornis:world-change", () => { worldChanged = true; dirty = true; });
  window.addEventListener("ornis:weather", () => {
    nextClockCheck=0;
    if (!persistent() || historyPlayback || day!==persistentBook.last) return;
    const weather=AtlasWeather.current();
    if (weather && dayOf(weather.observedAt)>day) api("conditions",{day:ordinalEpoch+dayOf(weather.observedAt),weather}).catch(worldError);
  });
  window.addEventListener("ornis:environment-preview", () => { nextClockCheck = 0; });
  window.addEventListener("ornis:painter-change", () => { dirty = true; });
  OrnisTerrain.ready.then(()=>{ dirty = true; }).catch(()=>toast("환경 아틀라스를 불러올 수 없습니다."));
  function animationLoop(now) {
    const elapsed = previous ? Math.min(150, now - previous) : 16;
    previous = now;
    if (worldChanged) {
      const next = (persistent() && persistentFrame?.manual) || window.AtlasStudio?.world() || {seed: 0, overrides: {}};
      if (!worldStyle || next.seed !== worldStyle.seed) {
        rebuildIsland(next.seed);
        owners = null;
      }
      worldStyle = next;
      worldChanged = false;
    }
    const dayKey = day + "/" + historyPlayback + "/" + Boolean(archive) + "/" + world().last;
    if (!env || now >= nextClockCheck || lastDayKey !== dayKey) {
      const historical = historyEnvironmentDate();
      const state = AtlasEnvironment.state(historical || new Date(), persistent() ? (day===persistentBook.last && !historyPlayback && AtlasWeather.current() || persistentFrame?.environment) : historical ? null : AtlasWeather.current(), persistent() && day < persistentBook.last ? {} : window.AtlasStudio?.environmentPreview());
      if (!env || env.signature !== state.signature) dirty = true;
      env = state;
      $("environment-label").textContent = state.seasonLabel + " · " + state.phaseLabel;
      nextClockCheck = now + 10000;
      lastDayKey = dayKey;
    }
    if (persistent() && !persistentFrame) { requestAnimationFrame(animationLoop);return; }
    let changed = !owners;
    for (let i = 0; !persistent() && i < target.length; i++) {
      const delta = target[i] - shown[i];
      if (delta === 0) continue;
      shown[i] =
        Math.abs(delta) < 0.00008 ? target[i] : shown[i] + delta * (1 - Math.exp(-elapsed / 140));
      changed = true;
    }
    if (changed) allocate();
    if (dirty) {
      drawTerrain();
      dirty = false;
    }
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#203332";
    ctx.fillRect(0, 0, W, H);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(zoom, zoom);
    ctx.translate(-cx, -cy);
    ctx.drawImage(terrain, 0, 0);
    const sceneTime = historyFrameTime(now);
    basinRipples(sceneTime);
    skyReflection(sceneTime);
    if (historyPlayback) {
      drawOrder = [];
    } else {
      updateVisitors(now);
      updateResidents(now);
      drawOrder = [...residents, ...visitors].sort((a, b) => a.y - b.y);
    }
    // Props and birds share their world-space foot Y. A bird can walk behind
    // a trunk and in front of the next shrub without changing sprite scale.
    let birdIndex = 0;
    for (const prop of sceneProps) {
      while (artReady && birdIndex < drawOrder.length && drawOrder[birdIndex].y < prop.y)
        paintBird(drawOrder[birdIndex++],now);
      if (prop.manual) { ctx.save(); ctx.clip(stampedLand,"evenodd"); }
      if (prop.image) ctx.drawImage(prop.image,prop.left,prop.top);
      else OrnisTerrain.paintProp(ctx,prop,env);
      if (prop.manual) ctx.restore();
    }
    if (artReady) while (birdIndex < drawOrder.length) paintBird(drawOrder[birdIndex++],now);
    ctx.restore();
    AtlasEnvironment.drawAtmosphere(ctx,{width:W,height:H,env,time:sceneTime,seed:worldStyle.seed,reducedMotion:reducedMotion.matches});
    ctx.save();
    ctx.translate(cx,cy);
    ctx.scale(zoom,zoom);
    ctx.translate(-cx,-cy);
    drawLabels();
    window.AtlasPainter?.guide(ctx,env);
    ctx.restore();
    compass();
    const counts =
      "가상 주민 " +
      residents.length +
      " · " +
      (source === "demo" ? "모의 방문 " : "관측 방문 ") +
      visitors.length;
    if ($("population").textContent !== counts) $("population").textContent = counts;
    requestAnimationFrame(animationLoop);
  }
  function point(e) {
    const b = canvas.getBoundingClientRect(),
      scale = Math.min(b.width / W, b.height / H);
    const sx = (e.clientX - b.left - (b.width - W * scale) / 2) / scale;
    const sy = (e.clientY - b.top - (b.height - H * scale) / 2) / scale;
    const x = (sx - cx) / zoom + cx,
      y = (sy - cy) / zoom + cy;
    return {x,y,sx,sy};
  }
  function hit({x,y,sx,sy}) {
    for (let j = drawOrder.length - 1; j >= 0; j--) {
      const a = drawOrder[j];
      if (hitSprite(a, sx, sy)) return a.i;
    }
    const l = labels.find((l) => Math.abs(x - l.x) < 57 && Math.abs(y - l.y) < 15);
    if (l) return l.i;
    const i = owners?.[cellAt(x, y)];
    return i === undefined || i === neutral ? -1 : i;
  }
  function highlight(i) {
    if (hover !== i) {
      hover = i;
      dirty = true;
    }
  }
  canvas.onpointermove = (e) => {
    const p = point(e), i = hit(p);
    window.AtlasPainter?.hover(p.x,p.y,cellAt(p.x,p.y)!==undefined);
    highlight(i);
    canvas.style.cursor = i < 0 ? "default" : "pointer";
  };
  canvas.onpointerleave = () => { window.AtlasPainter?.hover(null,null,false); highlight(-1); };
  canvas.onclick = (e) => {
    const p = point(e);
    if (window.AtlasPainter?.click(p.x,p.y,cellAt(p.x,p.y)!==undefined)) return;
    const i = hit(p);
    if (window.AtlasStudio?.pickTerritory(species[i]?.key)) return;
    if (i >= 0) openDetail(i);
  };
  $("plus").onclick = () => {
    zoom = clamp(zoom + 0.25, 0.75, 2);
  };
  $("minus").onclick = () => {
    zoom = clamp(zoom - 0.25, 0.75, 2);
  };
  $("source").onchange = (e) => setSource(e.target.value);
  $("factions").onclick = (e) => {
    const b = e.target.closest("button[data-i]");
    if (b) openDetail(+b.dataset.i);
  };
  $("factions").onpointerover = (e) => {
    const b = e.target.closest("button[data-i]");
    highlight(b ? +b.dataset.i : -1);
  };
  $("factions").onpointerleave = () => highlight(-1);
  $("visitbuttons").onclick = (e) => {
    const b = e.target.closest("[data-visit]");
    if (b) simulate(+b.dataset.visit);
  };
  $("newbird").onclick = () => {
    const known = new Set(demo.visits.map((v) => v.i));
    const i = allocationOrder.find((i) => !known.has(i));
    if (i !== undefined) simulate(i);
  };
  $("skip").onclick = () => skip(1);
  $("skip7").onclick = () => skip(7);
  $("reset").onclick = () => {
    demo = seedDemo();
    zoom = 1;
    setSource("demo");
    toast("초기 시뮬레이션으로 복원");
  };
  $("slider").oninput = (e) => {
    stopPlay();
    showDay(world().first + Number(e.target.value));
  };
  $("live").onclick = () => {
    if(archive){setSource(source);return;}
    stopPlay();
    showDay(world().last);
  };
  $("play").onclick = () => {
    if (playTimer) {
      stopPlay();
      showDay(day);
      return;
    }
    playbackBook=structuredClone(world());
    historyPlayback=true;
    showDay(day===world().last ? world().first : day);
    $("play").textContent = "일시 정지";
    playTimer = setInterval(() => {
      if(day < world().last)showDay(day+1);
      else {stopPlay();showDay(day);}
    },430);
  };
  $("overlay").onclick = (e) => {
    if (e.target === $("overlay")) closeDetail();
  };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDetail();
  });
  $("replay").onclick = scheduleReplay;
  window.ORNISAtlas = Object.freeze({
    dailySnapshot,
    history:Object.freeze({current:()=>structuredClone(historyView),snapshot:checkpoint,restore:restoreCheckpoint}),
    startVisit(raw) {
      const v = normalize({ ...raw, ended_at: raw?.started_at });
      if (!v || knownIds.has(v.id) || liveStarts.has(v.id)) return false;
      extendObservedTimeline(v.day);
      liveStarts.set(v.id, v);
      if(archive || historyPlayback || persistent())return true;
      if (source !== "observed") setSource("observed");
      if (day !== v.day) showDay(v.day);
      if (day === v.day) animateVisit(v, performance.now(), Infinity);
      return true;
    },
    endVisit(raw) {
      const pending = liveStarts.get(raw?.observation_id);
      if (!pending) return false;
      const end = Date.parse(raw.ended_at);
      if (!Number.isFinite(end) || end < pending.start) return false;
      liveStarts.delete(pending.id);
      const saved = insertReal({ ...pending, end });
      if (worldInfo?.world_id && saved) sendVisits([{...pending,end}]).catch(worldError);
      const a = !archive && visitors.find((a) => a.id === pending.id);
      if (a) a.departure = Math.max(a.arrived + 750, performance.now());
      if (!archive && !historyPlayback && source === "observed") refresh();
      return saved;
    },
  });
  const ordinalEpoch=719163;
  let settingsSchema={}, visitRows=[];
  function worldError(err) {
    $("world-message").textContent=err.message;
    toast(err.message);
  }
  async function api(action,data) {
    const options=data===undefined ? {} : {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)};
    const response=await fetch("/api/world/"+action,options);
    if (!response.ok) throw Error((await response.json()).error || "월드 서버 요청 실패");
    return response.json();
  }
  function sendVisits(list) {
    return api("observations",list.map(v=>({id:v.id,species:species[v.i].key,day:v.day+ordinalEpoch,start:v.start,end:v.end})));
  }
  function syncWorldControls() {
    const active=persistent(), readonly=active && (day!==persistentBook.last || !persistentFrame);
    $("world-settings").hidden=!active || readonly;
    $("world-coverage").hidden=!active || readonly;
    $("world-zone").hidden=!active || readonly;
    $("world-object").hidden=!active || readonly || !Object.keys(persistentFrame?.artifacts || {}).length;
    for (const id of ["archive-save","archive-export","archive-open","archive-import","studio-edit"]) {
      const node=$(id);
      if (node && (id!=="archive-open" || active || $("archive-list").value)) node.disabled=id==="studio-edit"?readonly:active;
    }
  }
  function selectParam() {
    const key=$("world-param").value;
    if (!settingsSchema[key] || !persistentFrame) return;
    const [base,min,max,help]=settingsSchema[key], input=$("world-value");
    input.min=min;input.max=max;input.step="any";input.value=persistentFrame.config[key];
    $("world-help").textContent=help+" ("+min+" ~ "+max+", 기본 "+base+")";
  }
  async function loadWorld(value) {
    const request=++worldRequest;
    const frame=await api(value===persistentBook.last && !historyPlayback ? "state" : "state?day="+(value+ordinalEpoch));
    if (request!==worldRequest || !persistent()) return;
    if (value!==day && !$("studio-editor")?.hidden) window.AtlasStudio?.closeEditor();
    persistentFrame=frame;
    persistentBook.visits=visitRows.filter(v=>v.effective<=frame.day && v.start!=null).map(v=>({
      ...v,i:byKey.get(v.species),day:v.day-ordinalEpoch,source:"observed"
    }));
    worldChanged=true;sceneOwners=null;owners=null;nextClockCheck=0;
    showDay(value,true);syncWorldControls();selectParam();selectObject();
    $("world-message").textContent=isoDay(day)+" · "+frame.coverage+" · 설정 v"+frame.config_version;
  }
  async function connectWorld(choose=true) {
    worldInfo=await api("info");$("world-panel").hidden=false;
    $("world-create").hidden=!!worldInfo.world_id;
    if (!worldInfo.world_id) return;
    persistentBook.first=worldInfo.first-ordinalEpoch;persistentBook.last=worldInfo.day-ordinalEpoch;
    $("world-coverage-day").min=isoDay(persistentBook.last+1);
    if ($("world-coverage-day").value<$("world-coverage-day").min) $("world-coverage-day").value=$("world-coverage-day").min;
    visitRows=await api("visits");
    if (!$("source").querySelector('[value="persistent"]')) {
      $("source").add(new Option("영속 월드","persistent"));
      settingsSchema=await api("settings");
      for (const [key,type] of Object.entries(ORNIS.habitats.types)) $("zone-kind").add(new Option(type.label,key));
      for (const key of Object.keys(settingsSchema)) $("world-param").add(new Option(key,key));
    }
    if (choose) setSource("persistent");
  }
  function createWorld(migrate) {
    const seed=worldStyle?.seed ?? AtlasStudio.world().seed;
    const data={seed};
    if (migrate) {
      if (!habitatScene || !owners) throw Error("지도 표시 후 이관하세요.");
      data.legacy={manual:worldStyle,source,visits:snapshot.visits.map(v=>({id:v.id,species:species[v.i].key,day:v.day+ordinalEpoch,start:v.start,end:v.end})),cells:cells.map(({x,y},i)=>{
        const p=habitatScene.at(x,y);return [x,y,species[owners[i]]?.key ?? null,p.habitat,p.floor];
      }),props:habitatScene.props.map(({x,y,key,v,accessory})=>({x,y,key,v,accessory})),
      power:Object.fromEntries(species.map((b,i)=>[b.key,9*target[i]/Math.max(.000001,target[neutral])]))};
    }
    return api("create",data).then(()=>connectWorld());
  }
  $("world-new").onclick=()=>createWorld(false).catch(worldError);
  $("world-migrate").onclick=()=>Promise.resolve().then(()=>createWorld(true)).catch(worldError);
  function selectObject() {
    const list=$("object-id"), previous=list.value;
    list.replaceChildren();
    for (const a of Object.values(persistentFrame.artifacts)) {
      if (a.lifecycle_state!=="removed") list.add(new Option(a.asset_variant+" · "+a.artifact_id,a.artifact_id));
    }
    if (persistentFrame.artifacts[previous]) list.value=previous;
    if (!$("object-param").length) for (const k of ["enabled","decay","growth","grace","recovery","remnant","suitability"])
      $("object-param").add(new Option(k,k));
    objectParam();
  }
  function objectParam() {
    const a=persistentFrame?.artifacts[$("object-id").value], key=$("object-param").value;
    if (!a) return;
    const name=a.artifact_type+"."+key,[,min,max,help]=settingsSchema[name];
    $("object-help").textContent=help+" ("+min+" ~ "+max+")";
    const input=$("object-value");input.min=min;input.max=max;input.value=a.overrides[key] ?? persistentFrame.config[name];
  }
  $("object-id").onchange=$("object-param").onchange=objectParam;
  async function saveObject(inherit) {
    const a=persistentFrame.artifacts[$("object-id").value],key=$("object-param").value,overrides={...a.overrides};
    if (inherit) delete overrides[key];else overrides[key]=$("object-value").valueAsNumber;
    await api("object",{id:a.artifact_id,overrides});await loadWorld(day);
  }
  $("world-object").onsubmit=e=>{e.preventDefault();saveObject(false).catch(worldError);};
  $("object-inherit").onclick=()=>saveObject(true).catch(worldError);
  $("world-zone").onsubmit=async e=>{
    e.preventDefault();
    try {
      const x=$("zone-x").valueAsNumber,y=$("zone-y").valueAsNumber,pos=x+","+y;
      if (!cellIndex.has(pos)) throw Error("섬의 점유 가능 영역을 선택하세요.");
      const zones={...persistentFrame.manual.zones};
      if ($("zone-kind").value) zones[pos]=$("zone-kind").value;else delete zones[pos];
      await api("manual",{...persistentFrame.manual,zones});await loadWorld(day);
    } catch(err){worldError(err);}
  };
  $("world-param").onchange=selectParam;
  $("world-settings").onsubmit=async e=>{
    e.preventDefault();
    try { await api("config",{[$("world-param").value]:$("world-value").valueAsNumber}); await loadWorld(day); }
    catch(err){worldError(err);}
  };
  $("world-default").onclick=()=>{
    $("world-value").value=settingsSchema[$("world-param").value][0];
    $("world-settings").requestSubmit();
  };
  $("world-coverage-day").value=isoDay(dayOf(Date.now()));
  $("world-coverage").onsubmit=async e=>{
    e.preventDefault();
    try {
      await api("conditions",{day:ordinalEpoch+readDay($("world-coverage-day").value),coverage:$("world-status").value});
      $("world-message").textContent="관측 상태 저장됨";
    } catch(err){worldError(err);}
  };
  window.ORNISPersistent=Object.freeze({
    current:()=>persistent()?persistentFrame?.manual:null,
    async save(edit) {
      if (!persistent()) return false;
      if (day!==persistentBook.last) throw Error("과거 지도는 읽기 전용입니다.");
      await api("manual",{...persistentFrame.manual,...edit});await loadWorld(day);return true;
    },
    report:worldError
  });
  if (["http:","https:"].includes(location.protocol)) {
    connectWorld().catch(()=>{});
    setInterval(async()=>{
      if (!persistent() || day!==persistentBook.last || historyPlayback || !$("studio-editor")?.hidden) return;
      try { const info=await api("info"); if(info.day!==worldInfo.day) await connectWorld(); } catch(err){worldError(err);}
    },60000);
  }
  refreshArchiveList();
  refresh();
  BirdArt.ready
    .then(() => {
      const sheet = document.createElement("canvas");
      sheet.width = BirdArt.image.naturalWidth;
      sheet.height = BirdArt.image.naturalHeight;
      const data = sheet.getContext("2d");
      data.drawImage(BirdArt.image, 0, 0);
      atlasPixels = data.getImageData(0, 0, sheet.width, sheet.height);
      footprints = buildFootprints();
      artReady = true;
      paintIcons();
    })
    .catch(() => toast("새 아틀라스를 불러올 수 없습니다."));
  requestAnimationFrame(animationLoop);
})();
