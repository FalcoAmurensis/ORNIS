/* Local-clock daylight and visual habitats for the observation map. */
window.AtlasEnvironment = (() => {
  "use strict";
  const seasons = ["spring", "summer", "autumn", "winter"];
  const seasonLabels = ["봄", "여름", "가을", "겨울"];
  const phaseLabels = { dawn: "새벽", day: "낮", dusk: "해질녘", night: "밤" };
  const weatherLabels = { unknown: "미연동", dry: "강수 없음", wet: "강수 감지", clear: "맑음", cloudy: "흐림", fog: "안개", rain: "비", snow: "눈", sleet: "비 또는 눈" };
  // A stylized local-time daylight cycle for Korea's four seasons, expressed in hours.
  const daylight = [[5.4, 18.4], [4.8, 19.5], [6.0, 17.8], [6.9, 16.9]];
  const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
  const number = (v) => v != null && v !== "" && Number.isFinite(Number(v)) ? Number(v) : null;
  const db = () => window.ORNIS?.habitats;

  function state(date = new Date(), weather = null, preview = {}) {
    const local = date instanceof Date ? date : new Date(date);
    const month = local.getMonth();
    const calendarSeason = Math.floor(((month + 10) % 12) / 3);
    const selected = seasons.indexOf(preview?.season);
    const seasonIndex = selected < 0 ? calendarSeason : selected;
    const [rise, set] = daylight[calendarSeason];
    const hour = local.getHours() + local.getMinutes() / 60;
    const twilight = 1.15;
    const phase = hour < rise || hour >= set + twilight ? "night" :
      hour < rise + twilight ? "dawn" : hour >= set ? "dusk" : "day";
    // Twilight begins/ends at exactly the same light level as the adjacent phase.
    const sunlight = phase === "day" ? 1 : phase === "night" ? 0 :
      phase === "dawn" ? (hour - rise) / twilight : 1 - (hour - set) / twilight;
    // 0 → 1 across the lit hours (dawn to the end of dusk), and across the night for the moon.
    // Both come from the same table as the phase, so the basin reflection always agrees with it.
    const litHours = set + twilight - rise;
    const sunPath = phase === "night" ? null : clamp((hour - rise) / litHours, 0, 1);
    const moonPath = phase === "night" ? ((hour - rise - litHours) % 24 + 24) % 24 / (24 - litHours) : null;
    const kind = Object.hasOwn(weatherLabels, weather?.kind) ? weather.kind : "unknown";
    const temperature = number(weather?.tempC);
    const snowPreview = ["none","thin","deep","thaw"].includes(preview?.snowStage) ? preview.snowStage : null;
    const accumulation = typeof preview?.snow === "boolean" ? preview.snow :
      kind === "snow" || (kind === "sleet" && temperature !== null && temperature <= 0);
    const snowStage = snowPreview || (accumulation ? (preview?.snow ? "deep" : "thin") : "none");
    const snow = snowStage !== "none";
    const bloomStage = seasonIndex === 0
      ? (["buds","early","full","falling"].includes(preview?.bloomStage) ? preview.bloomStage : "full") : null;
    const wind = Math.max(0, number(weather?.windMps) ?? 0);
    return {
      season: seasons[seasonIndex], seasonLabel: seasonLabels[seasonIndex], seasonIndex,
      phase, phaseLabel: phaseLabels[phase], sunlight: clamp(sunlight, 0, 1), sunPath, moonPath,
      weather: kind, weatherLabel: weatherLabels[kind], temperature, wind, snow, snowStage, bloomStage,
      signature: [seasons[seasonIndex], phase, kind, snowStage, bloomStage, Math.round(sunlight * 30), temperature, Math.round(wind)].join("|"),
    };
  }

  function seedNumber(seed) {
    if (typeof seed === "number" && Number.isFinite(seed)) return seed | 0;
    let h = 2166136261;
    for (const c of String(seed ?? "")) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
    return h | 0;
  }
  function hash(x, y, seed) {
    let z = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ (seed | 0);
    z = Math.imul(z ^ (z >>> 13), 1274126177);
    return ((z ^ (z >>> 16)) >>> 0) / 4294967296;
  }
  function habitatFor(key, overrides = {}, seed = 0) {
    const config = db();
    const requested = overrides?.[key];
    if (config && Object.hasOwn(config.types, requested)) return requested;
    const record = config?.species[key];
    if (!record) return "meadow";
    const s = seedNumber(seed);
    if (!s || !record.alternatives.length) return record.primary;
    const choice = hash(seedNumber(key), 67, s);
    if (choice < 0.68) return record.primary;
    return record.alternatives[Math.min(record.alternatives.length - 1, Math.floor((choice - .68) / .32 * record.alternatives.length))];
  }

  function drawAtmosphere(ctx, {width, height, env=state(), time=0, seed=0, reducedMotion=false}) {
    ctx.save();
    ctx.setTransform(1,0,0,1,0,0);
    const level = 1 - env.sunlight;
    if (level > 0) {
      ctx.fillStyle = `rgba(22,36,69,${(level*.49).toFixed(3)})`;
      ctx.fillRect(0,0,width,height);
      if (env.phase === "dawn" || env.phase === "dusk") {
        const d = env.phase === "dawn", warm = 4 * env.sunlight * level;
        const wash = ctx.createLinearGradient(d ? 0 : width,0,d ? width : 0,height*.55);
        wash.addColorStop(0,`rgba(227,158,109,${(warm*.27).toFixed(3)})`);
        wash.addColorStop(.65,"rgba(196,134,123,0)");
        ctx.fillStyle = wash; ctx.fillRect(0,0,width,height);
      }
    }
    const wash = {cloudy:"#526d811d",fog:"#dbe3df3b",wet:"#6077832a",rain:"#466b802d",sleet:"#67818c2c",snow:"#dce4e525"}[env.weather];
    if (wash) { ctx.fillStyle = wash; ctx.fillRect(0,0,width,height); }
    if (!["rain","sleet","snow","fog"].includes(env.weather)) { ctx.restore(); return; }
    const seconds = reducedMotion ? 0 : Math.max(0,time)/1000;
    const s = seedNumber(seed), wind = Math.min(env.wind, 18);
    if (env.weather === "fog") {
      for (let j=0;j<3;j++) {
        const y = height * (.19+j*.27) + Math.sin(seconds*.12+j)*height*.025;
        const mist = ctx.createLinearGradient(0,y-height*.1,0,y+height*.1);
        mist.addColorStop(0,"#e6ebe500"); mist.addColorStop(.5,"#e6ebe529"); mist.addColorStop(1,"#e6ebe500");
        ctx.fillStyle=mist; ctx.fillRect(0,Math.floor(y-height*.1),width,Math.ceil(height*.2));
      }
    } else {
      const count = Math.ceil(width*height/11000);
      for (let i=0;i<count;i++) {
        const a = hash(i,92,s), b = hash(i,717,s);
        const snow = env.weather === "snow" || (env.weather === "sleet" && i%2);
        const distance = seconds * (snow ? 13+b*15 : 135+b*80);
        const horizontal = snow ? Math.sin(seconds*.53+i)*6+distance*wind*.022 : distance*(.12+wind*.015);
        const x = Math.floor(((a*width+horizontal)%width+width)%width);
        const y = Math.floor((b*(height+14)+distance)%(height+14))-7;
        ctx.fillStyle=snow ? "#ecf1ebad" : "#d0e3e985";
        if (snow) ctx.fillRect(x,y,i%3===0?2:1,i%3===0?2:1);
        else { ctx.fillRect(x,y,1,3); ctx.fillRect(x+1,y+3,1,i%3===0?4:2); }
      }
    }
    ctx.restore();
  }
  return Object.freeze({state, habitatFor, drawAtmosphere, hash});
})();
