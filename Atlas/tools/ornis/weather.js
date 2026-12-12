/* KMA ultra-short observations. The standalone file can use a session-only key. */
(() => {
  "use strict";
  const endpoint = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst";
  const hour = 3600000, minute = 60000;
  const kinds = {0:"dry", 1:"rain", 2:"sleet", 3:"snow", 5:"rain", 6:"sleet", 7:"snow"};
  const names = {dry:"강수 없음", wet:"강수", rain:"비", sleet:"비·눈", snow:"눈"};
  const keyName = "ornis-kma-grid-v1";
  const el = id => document.getElementById(id);
  let grid, key = "", latest = null, revision = 0, timer, request;
  const sharedServer = !!document.querySelector(".dashboard-link");
  const localServer = sharedServer || location.protocol === "http:" && ["localhost","127.0.0.1","[::1]"].includes(location.hostname);
  const status = text => { el("kma-status").textContent = text; };
  const mode = el("kma-mode"), lat = el("kma-lat"), lon = el("kma-lon");
  const x = el("kma-x"), y = el("kma-y"), info = el("kma-grid-info");

  function validGrid(nx, ny) {
    return Number.isInteger(nx) && Number.isInteger(ny) && nx >= 1 && nx <= 149 && ny >= 1 && ny <= 253;
  }
  // KMA's 5 km DFS Lambert projection, paired with serve_ornis_atlas.grid_center.
  function project(latitude, longitude) {
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude) ||
        Math.abs(latitude) >= 90 || Math.abs(longitude) > 180)
      throw Error("위도와 경도를 확인하세요.");
    const rad = Math.PI / 180;
    const tangent = degrees => Math.tan(Math.PI / 4 + degrees * rad / 2);
    const n = Math.log(Math.cos(30 * rad) / Math.cos(60 * rad)) / Math.log(tangent(60) / tangent(30));
    const scale = (6371.00877 / 5) * Math.cos(30 * rad) * tangent(30) ** n / n;
    const radius = scale / tangent(latitude) ** n;
    const angle = n * (longitude - 126) * rad;
    const nx = Math.round(43 + radius * Math.sin(angle));
    const ny = Math.round(136 + scale / tangent(38) ** n - radius * Math.cos(angle));
    if (!validGrid(nx, ny)) throw Error("기상청 격자 범위를 벗어났습니다. 위도와 경도를 확인하세요.");
    return {nx, ny};
  }
  function readLocation() {
    if (mode.value === "gps") return project(lat.valueAsNumber, lon.valueAsNumber);
    const nx = x.valueAsNumber, ny = y.valueAsNumber;
    if (!validGrid(nx, ny))
      throw Error("관측 지점의 격자 X(1–149)와 Y(1–253)를 입력하세요.");
    return {nx,ny};
  }
  function previewGrid() {
    if (!lat.value || !lon.value) {
      info.textContent = "기상청 5 km 격자로 자동 변환됩니다.";
      return;
    }
    try {
      const {nx, ny} = project(lat.valueAsNumber, lon.valueAsNumber);
      info.textContent = "기상청 5 km 격자 · X " + nx + " · Y " + ny;
      x.value = nx;
      y.value = ny;
    } catch (err) {
      info.textContent = err.message;
    }
  }
  function showMode() {
    const gps = mode.value === "gps";
    el("kma-gps").hidden = info.hidden = !gps;
    el("kma-grid").hidden = gps;
    lat.disabled = lon.disabled = !gps;
    x.disabled = y.disabled = gps;
    if (gps) previewGrid();
  }
  function slot(t) {
    const kst = new Date(t + 9 * hour).toISOString();
    return {base_date:kst.slice(0,10).replaceAll("-",""), base_time:kst.slice(11,13)+"00"};
  }
  function parse(json, stamp, where) {
    const response = json?.response;
    const code = String(response?.header?.resultCode ?? "");
    if (code === "03") return null;
    if (code !== "00") throw Error("기상청 요청 실패"+(code ? " ("+code+")" : "")+". 인증키와 이용 권한을 확인하세요.");
    const data = {};
    for (const row of response.body?.items?.item || []) {
      if (row.baseDate !== stamp.base_date || row.baseTime !== stamp.base_time ||
          Number(row.nx) !== where.nx || Number(row.ny) !== where.ny) continue;
      if (row.obsrValue !== null && String(row.obsrValue).trim() !== "") data[row.category] = Number(row.obsrValue);
    }
    if (!kinds[data.PTY] || !Number.isFinite(data.T1H) || data.T1H < -80 || data.T1H > 65) return null;
    const d = stamp.base_date, h = stamp.base_time.slice(0,2);
    const observedAt = Date.parse(d.slice(0,4)+"-"+d.slice(4,6)+"-"+d.slice(6,8)+"T"+h+":00:00+09:00");
    return {kind:kinds[data.PTY],tempC:data.T1H, windMps:Number.isFinite(data.WSD)&&data.WSD>=0?data.WSD:0,
            observedAt, nx:where.nx, ny:where.ny};
  }
  function current() {
    return latest && Date.now()-latest.observedAt<3*hour ? latest : null;
  }
  function observedTime(w) {
    const time=new Date(w.observedAt+9*hour).toISOString();
    return time.slice(5,10)+" "+time.slice(11,16)+" KST";
  }
  function paint(message) {
    const w = current();
    el("kma-label").textContent = w ? "기상청 · "+names[w.kind]+" "+w.tempC+"°" : "날씨";
    status(message);
    window.dispatchEvent(new Event("ornis:weather"));
  }
  async function sync() {
    clearTimeout(timer);
    request?.abort();
    const version=++revision, controller=new AbortController();
    request=controller;
    const timeout=setTimeout(()=>controller.abort(),22000);
    try {
      const now=Date.now();
      status("실황 확인 중…");
      for (const t of [now,now-hour,now-2*hour]) {
        const stamp=slot(t), proxy=localServer && !key;
        const url=new URL(proxy ? (sharedServer ? "/atlas/api/ornis/kma" : "/api/ornis/kma") : endpoint, location.href);
        const params={...grid,...stamp};
        if (!proxy) Object.assign(params,{serviceKey:key,dataType:"JSON",numOfRows:50,pageNo:1});
        url.search=new URLSearchParams(params);
        const r=await fetch(url,{cache:"no-store",signal:controller.signal,referrerPolicy:"no-referrer",credentials:"omit"});
        if (!r.ok) throw Error(proxy && r.status===503 ? "서버의 기상청 키 설정을 확인하세요." : "실황 조회 실패 (HTTP "+r.status+")");
        const body=await r.json();
        if (version!==revision) return;
        let w;
        if (proxy && Object.hasOwn(body,"observation")) {
          w=body.observation;
          if (!w) continue;
          if (!(w.kind in names) || !Number.isFinite(w.tempC) || !Number.isFinite(w.observedAt) ||
              w.nx!==grid.nx || w.ny!==grid.ny || now-w.observedAt>=3*hour || w.observedAt>now+minute)
            throw Error("관측 시각 또는 지점이 일치하지 않습니다.");
        } else w=parse(body,stamp,grid);
        if (!w) continue;
        latest=w;
        paint("기상청 "+observedTime(w));
        return;
      }
      throw Error("최근 실황 자료 없음");
    } catch(e) {
      if (version===revision) paint((current()?"이전 실황 "+observedTime(current())+" · ":"")+
        (e.name==="AbortError"?"응답 시간 초과":e instanceof TypeError?"연결 실패 · 네트워크 또는 로컬 서버를 확인하세요.":e instanceof SyntaxError?"실황 응답을 읽을 수 없습니다. 인증키를 확인하세요.":e.message));
    } finally {
      clearTimeout(timeout);
      if (version===revision) timer=setTimeout(sync,10*minute);
    }
  }
  function disconnect() {
    ++revision;request?.abort();clearTimeout(timer);grid=null;key="";latest=null;
    el("kma-key").value="";
    lat.value=lon.value=x.value=y.value="";
    mode.value="gps";
    showMode();
    try{localStorage.removeItem(keyName);}catch{}
    paint("연결 해제");
  }
  el("kma-form").onsubmit = e => {
    e.preventDefault();
    try {
      const next=readLocation();
      let secret=el("kma-key").value.trim() || key;
      if (/%[\da-f]{2}/i.test(secret)) secret=decodeURIComponent(secret);
      if (!secret && !localServer) throw Error("공공데이터포털 인증키를 입력하세요.");
      if (!grid || grid.nx!==next.nx || grid.ny!==next.ny) latest=null;
      grid=next; key=secret;el("kma-key").value="";
      // Keep precise coordinates in this browser only. Requests contain the grid alone.
      const saved=mode.value==="gps" ? {...grid,lat:lat.valueAsNumber,lon:lon.valueAsNumber} : grid;
      try{localStorage.setItem(keyName,JSON.stringify(saved));}catch{}
      sync();
    } catch(err){status(err.message);}
  };
  el("kma-stop").onclick=disconnect;
  mode.onchange=showMode;
  lat.oninput=lon.oninput=previewGrid;
  if (localServer) el("kma-key").placeholder="서버 키 사용 시 비워 두세요";
  try {
    const saved=JSON.parse(localStorage.getItem(keyName));
    if (saved && validGrid(saved.nx, saved.ny)) {
      if ("lat" in saved || "lon" in saved) {
        const projected = project(saved.lat, saved.lon);
        if (projected.nx !== saved.nx || projected.ny !== saved.ny) throw Error("Invalid saved location");
        lat.value = saved.lat;
        lon.value = saved.lon;
      } else {
        // Existing installations saved grid numbers without the original GPS point.
        mode.value = "grid";
        x.value = saved.nx;
        y.value = saved.ny;
      }
      grid = {nx:saved.nx, ny:saved.ny};
    }
  } catch{}
  showMode();
  if (grid && localServer) sync();
  window.AtlasWeather=Object.freeze({current});
})();
