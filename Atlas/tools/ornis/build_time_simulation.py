"""Build a time-of-day simulation page from the built offline atlas.

The page is the same ornis_atlas.html with a controllable clock and weather in front of it,
so the basin's sun/moon reflection, lighting and weather effects can be checked at any hour.
Run after pack_sprite_atlas.py.
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CLOCK = """<script>
/* Simulated clock and weather. Installed before the atlas scripts run. */
(() => {
  "use strict";
  const RealDate = Date;
  let sim = null, weather = null, realWeather;
  class SimDate extends RealDate {
    constructor(...a) { super(...(a.length ? a : [sim ?? RealDate.now()])); }
    static now() { return sim ?? RealDate.now(); }
  }
  globalThis.Date = SimDate;
  const reading = () => weather && {kind: weather, tempC: weather === "snow" ? -2 : 8, windMps: 2,
    observedAt: new RealDate(sim ?? RealDate.now()).toISOString()};
  Object.defineProperty(window, "AtlasWeather", {
    configurable: true,
    get: () => realWeather && Object.freeze({...realWeather, current: () => reading() || realWeather.current()}),
    set: (v) => { realWeather = v; },
  });
  const refresh = () => dispatchEvent(new CustomEvent("ornis:environment-preview"));
  window.ORNISClock = Object.freeze({
    set(ms, advancing=false) {
      const minuteOf = v => new RealDate(v).getHours()*60+new RealDate(v).getMinutes();
      const previous = sim==null ? -1 : minuteOf(sim), minute = minuteOf(ms);
      sim = ms; refresh();
      if(previous!==minute)
        dispatchEvent(new CustomEvent("ornis:clock",{detail:{minute,previous,advancing}}));
    },
    get: () => sim,
    weather(kind) { weather = kind || null; refresh(); },
  });
})();
</script>"""

PANEL = """<style>
#sim-clock{grid-column:1/-1;background:var(--panel);border-bottom:1px solid var(--line);padding-bottom:16px;font-size:12px}
#sim-clock h2{margin:0 0 2px;font:18px var(--serif);font-weight:normal}
#sim-clock .row{display:flex;gap:5px;flex-wrap:wrap;margin:7px 0}
#sim-clock button{padding:5px 9px;font-size:12px}
#sim-clock .time{display:flex;align-items:center;gap:10px}
#sim-clock output{font:22px var(--serif);color:var(--gold);min-width:62px;font-variant-numeric:tabular-nums}
#sim-clock input[type=range]{flex:1}
#sim-clock select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px}
#sim-clock #sim-next{border:1px solid var(--line);width:100%;font-variant-numeric:tabular-nums}
#sim-clock #sim-play{background:var(--ink);color:var(--panel)}
#sim-clock input{accent-color:var(--ink)}
#sim-state{color:var(--muted);margin-top:8px}
#sim-clock.min > :not(h2){display:none}
#sim-clock h2 button{float:right;padding:1px 8px;font:12px system-ui}
</style>
<section id="sim-clock" aria-label="시간 시뮬레이션">
  <h2>시간 시뮬레이션 <button type="button" id="sim-min" aria-expanded="true">접기</button></h2>
  <div class="row" id="sim-season"></div>
  <div class="time"><output id="sim-out">--:--</output><input id="sim-time" type="range" min="0" max="1439" step="1" aria-label="시각"></div>
  <div class="row" id="sim-jump"></div>
  <div class="row"><button type="button" id="sim-play">▶ 하루 재생</button>
    <label>날씨 <select id="sim-weather"><option value="">연동값</option><option value="clear">맑음</option>
    <option value="cloudy">흐림</option><option value="rain">비</option><option value="snow">눈</option></select></label></div>
  <button id="sim-next" type="button" hidden></button>
  <div id="sim-state" role="status"></div>
</section>
<script>
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  document.querySelector(".side")?.prepend($("sim-clock"));
  const seasons = [["봄", 3], ["여름", 6], ["가을", 9], ["겨울", 0]];
  let month = new Date().getMonth(), minutes = 12 * 60, timer = null;
  const pad = (n) => String(n).padStart(2, "0");
  const at = (m) => new Date(2026, month, 15, Math.floor(m / 60), m % 60).getTime();
  // Probe the atlas's own lighting table so the shortcuts follow it.
  function marks() {
    const s = [];
    for (let m = 0; m < 1440; m += 5) s.push(AtlasEnvironment.state(new Date(at(m))));
    const pick = (f) => { let best = 0, d = 9; s.forEach((e, i) => { const v = f(e); if (v !== null && Math.abs(v) < d) { d = Math.abs(v); best = i; } }); return best * 5; };
    const first = (f) => s.findIndex(f) * 5;
    return [["새벽", first((e) => e.phase === "dawn") + 30], ["오전", pick((e) => e.sunPath === null ? null : e.sunPath - 0.25)],
      ["한낮", pick((e) => e.sunPath === null ? null : e.sunPath - 0.5)], ["오후", pick((e) => e.sunPath === null ? null : e.sunPath - 0.75)],
      ["해질녘", first((e) => e.phase === "dusk") + 30], ["밤", pick((e) => e.moonPath === null ? null : e.moonPath - 0.5)]];
  }
  const next = $("sim-next");
  let schedule = [];
  function nextVisit() {
    next.hidden = !schedule.length;
    if (next.hidden) return;
    const v=schedule.find(v=>v.minute>minutes) || schedule[0];
    next.dataset.minute=v.minute;
    next.textContent="다음 방문　"+pad(Math.floor(v.minute/60))+":"+pad(v.minute%60)+
      (v.estimated?" (임의 시각)":"")+"　"+v.name+"　→";
  }
  function readSchedule() {
    schedule=window.ORNISAtlas?.visitSchedule?.() || [];
    nextVisit();
  }
  addEventListener("ornis:history",readSchedule);
  readSchedule();
  function apply(advancing=false) {
    ORNISClock.set(at(minutes),advancing);
    nextVisit();
    $("sim-time").value = minutes;
    $("sim-out").textContent = pad(Math.floor(minutes / 60)) + ":" + pad(minutes % 60);
    [...$("sim-season").children].forEach((b) => b.classList.toggle("active", +b.dataset.month === month));
    const e = AtlasEnvironment.state(new Date(at(minutes)), AtlasWeather.current());
    const where = e.sunPath !== null ? "해 " + Math.round(e.sunPath * 100) + "%" : "달 " + Math.round(e.moonPath * 100) + "%";
    $("sim-state").textContent = e.seasonLabel + " · " + e.phaseLabel + " · " + where + " · 날씨 " + e.weatherLabel;
  }
  function renderJumps() {
    $("sim-jump").replaceChildren(...marks().map(([label, m]) => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = label;
      b.onclick = () => { stop(); minutes = m; apply(); }; return b;
    }));
  }
  for (const [label, m] of seasons) {
    const b = document.createElement("button"); b.type = "button"; b.textContent = label; b.dataset.month = m;
    b.onclick = () => { month = m; renderJumps(); apply(); };
    $("sim-season").append(b);
  }
  const stop = () => { clearInterval(timer); timer = null; $("sim-play").textContent = "▶ 하루 재생"; };
  $("sim-play").onclick = () => {
    if (timer) return stop();
    $("sim-play").textContent = "❚❚ 정지";
    timer = setInterval(() => { minutes = (minutes + 5) % 1440; apply(true); }, 85);
  };
  next.onclick = () => {
    stop();
    const wanted=Number(next.dataset.minute);
    if (minutes===wanted) ORNISClock.set(at((minutes+1439)%1440));
    minutes=wanted; apply();
  };
  $("sim-time").oninput = (e) => { stop(); minutes = +e.target.value; apply(); };
  $("sim-weather").onchange = (e) => { ORNISClock.weather(e.target.value); apply(); };
  $("sim-min").onclick = () => {
    const min = $("sim-clock").classList.toggle("min");
    $("sim-min").textContent = min ? "펼치기" : "접기"; $("sim-min").setAttribute("aria-expanded", !min);
  };
  // #t=2026-01-15T09:00&w=rain opens a fixed scene (used for review screenshots).
  const q = new URLSearchParams(location.hash.slice(1));
  if (q.get("t")) { const d = new Date(q.get("t")); month = d.getMonth(); minutes = d.getHours() * 60 + d.getMinutes(); }
  if (q.get("w")) { $("sim-weather").value = q.get("w"); ORNISClock.weather(q.get("w")); }
  if (q.has("hide")) $("sim-clock").hidden = true;
  renderJumps();
  apply();
})();
</script>"""


def build(source, output):
    html = source.read_text(encoding="utf-8")
    if "<head>" not in html or "</body>" not in html or "window.AtlasEnvironment" not in html:
        raise ValueError(f"{source} is not a built ORNIS atlas")
    html = html.replace("<title>ORNIS-Atlas", "<title>ORNIS-Atlas 시간 시뮬레이션", 1)
    html = html.replace("<head>", "<head>\n" + CLOCK, 1).replace("</body>", PANEL + "\n</body>", 1)
    output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=ROOT / "previews/ornis_atlas.html")
    parser.add_argument("--output", type=Path, default=ROOT / "previews/ornis_time_simulation.html")
    args = parser.parse_args()
    build(args.atlas, args.output)
