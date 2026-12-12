(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("world-data").textContent);
  const seasons = ["spring", "summer", "autumn", "winter"];
  const names = ["봄", "여름", "가을", "겨울"];
  const entries = new Map(data.entries.map((item) => [item.key, item]));
  const categories = [...new Set(data.entries.map((item) => item.category))];
  const hasTreeVariants = Object.keys(data.treeVariants ?? {}).length > 0;
  const byId = (id) => document.getElementById(id);
  const make = (tag, cls) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    return el;
  };
  const write = (tag, text, cls) => {
    const el = make(tag, cls);
    el.textContent = text;
    return el;
  };
  const canvas = (width, height) => {
    const el = make("canvas");
    el.width = width;
    el.height = height;
    return el;
  };
  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("내장 이미지를 읽지 못했습니다."));
      image.src = url;
    });
  }
  let atlas,
    bloomPlate,
    birds,
    selected = "spring",
    zoom = 1;
  const crops = new Map();
  function frame(key, season) {
    const cacheKey = key + "/" + season;
    if (crops.has(cacheKey)) return crops.get(cacheKey);
    const rect = entries.get(key)?.frames?.[season];
    if (!rect) return null;
    const [x, y, width, height] = rect,
      out = canvas(width, height);
    out.getContext("2d").drawImage(atlas, x, y, width, height, 0, 0, width, height);
    crops.set(cacheKey, out);
    return out;
  }
  function indicator(key, season) {
    const out = canvas(32, 32),
      ctx = out.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    if (key === "palette_thumbnail") {
      const art = frame("cherry_tree", season);
      if (art) {
        const scale = Math.min(30 / art.width, 30 / art.height);
        const width = Math.round(art.width * scale),
          height = Math.round(art.height * scale);
        ctx.drawImage(art, (32 - width) >> 1, (32 - height) >> 1, width, height);
      }
      return out;
    }
    const ground = frame("short_grass", season);
    if (ground) {
      ctx.fillStyle = ctx.createPattern(ground, "repeat");
      ctx.globalAlpha = 0.5;
      ctx.fillRect(0, 0, 32, 32);
      ctx.globalAlpha = 1;
    }
    if (key === "brush_outline") {
      ctx.strokeStyle = "#f5e9bd";
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.strokeRect(4.5, 4.5, 23, 23);
      ctx.fillStyle = "#f5e9bd";
      ctx.fillRect(13, 15, 5, 1);
      ctx.fillRect(15, 13, 1, 5);
    } else {
      ctx.strokeStyle = "#f5e9bd";
      ctx.setLineDash([2, 2]);
      ctx.strokeRect(2.5, 6.5, 14, 18);
      ctx.fillStyle = "#f5e9bd";
      ctx.fillRect(6, 21, 7, 1);
      ctx.fillRect(9, 18, 1, 7);
      ctx.strokeStyle = "#e48677";
      ctx.strokeRect(18.5, 10.5, 11, 14);
      ctx.fillStyle = "#e48677";
      ctx.fillRect(21, 21, 5, 1);
      ctx.fillRect(23, 19, 1, 5);
    }
    return out;
  }
  function sample(art, magnify) {
    const cell = make("div", "sample");
    if (!art) {
      cell.append(write("span", "이 계절에는 숨김", "absent"));
      return cell;
    }
    const out = canvas(art.width, art.height);
    out.getContext("2d").drawImage(art, 0, 0);
    out.style.width = art.width * magnify + "px";
    out.style.height = art.height * magnify + "px";
    out.setAttribute("aria-hidden", "true");
    cell.append(out);
    return cell;
  }
  function specimen(item, season, magnify) {
    return sample(item.frames ? frame(item.key, season) : indicator(item.key, season), magnify);
  }

  const width = 352,
    height = 148;
  const shore = (x) => Math.round(82 + 14 * Math.sin(x / 53 + 0.2) + 7 * Math.sin(x / 101) + x * 0.035);
  const palette = {
    spring: ["#9aad7d", "#b1aa89", "#8baea0", "#668e8c"],
    summer: ["#839866", "#a69a72", "#749e84", "#558483"],
    autumn: ["#ae9c70", "#b8a27f", "#8a9f90", "#668b86"],
    winter: ["#b0b5a2", "#a3aeac", "#91aeb1", "#6d929c"],
  };
  const masks = [new Path2D(), new Path2D(), new Path2D(), new Path2D()];
  const snowDrifts = new Path2D();
  const perchPixels = new WeakMap();
  const cappedObjects = new WeakMap();
  function withSnow(art) {
    const snow = frame("object_snow", "winter");
    if (!snow) return art;
    if (cappedObjects.has(art)) return cappedObjects.get(art);
    const out = canvas(art.width, art.height),
      ctx = out.getContext("2d");
    ctx.drawImage(art, 0, 0);
    const original = ctx.getImageData(0, 0, art.width, art.height).data;
    const texture = snow.getContext("2d").getImageData(0, 0, snow.width, snow.height).data;
    // Lay strips of the snow asset on the existing upper edges of branches and rocks.
    ctx.globalCompositeOperation = "source-atop";
    ctx.imageSmoothingEnabled = false;
    for (let x = 1; x < art.width - 1; x++) {
      const sx = Math.round((x * (snow.width - 1)) / (art.width - 1));
      let start = -1,
        end = -1;
      for (let y = 0; y < snow.height; y++) {
        if (texture[(y * snow.width + sx) * 4 + 3] > 128) {
          if (start < 0) start = y;
          end = y;
        }
      }
      if (start < 0) continue;
      for (let y = 0; y < art.height - 1; y++) {
        const i = (y * art.width + x) * 4 + 3;
        if (original[i] < 160 || (y > 0 && original[i - art.width * 4] > 100)) continue;
        if (original[i - 4] < 100 && original[i + 4] < 100) continue;
        ctx.drawImage(snow, sx, start, 1, end - start + 1, x, y, 1, x % 8 < 5 ? 2 : 1);
      }
    }
    cappedObjects.set(art, out);
    return out;
  }
  function perchPixel(branch) {
    if (perchPixels.has(branch)) return perchPixels.get(branch);
    const pixels = branch.getContext("2d").getImageData(0, 0, branch.width, branch.height).data;
    let point = [Math.floor(branch.width / 2), Math.floor(branch.height / 2)];
    for (let px = Math.floor(branch.width * 0.8); px >= Math.floor(branch.width * 0.45); px--) {
      let found = false;
      for (let py = 0; py < branch.height; py++) {
        if (pixels[(py * branch.width + px) * 4 + 3] > 200) {
          point = [px, py];
          found = true;
          break;
        }
      }
      if (found) break;
    }
    perchPixels.set(branch, point);
    return point;
  }
  for (let x = 0; x < width; x++) {
    const bank = shore(x),
      gravel = bank - Math.round(3 + 3 * (1 + Math.sin(x / 35))),
      deep = bank + 8 + Math.round(3 * Math.sin(x / 41));
    masks[0].rect(x, 0, 1, gravel);
    masks[1].rect(x, gravel, 1, bank - gravel);
    masks[2].rect(x, bank, 1, deep - bank);
    masks[3].rect(x, deep, 1, height - deep);
    let start = -1;
    for (let y = 0; y <= gravel; y++) {
      const drift =
        Math.sin(x * 0.054 + y * 0.087) +
        0.6 * Math.sin(x * 0.122 - y * 0.041) +
        0.37 * Math.cos(y * 0.19 - x * 0.086) +
        0.23 * Math.sin(x * 0.27 + y * 0.22);
      if (y < gravel - 2 - Math.floor(2 * (1 + Math.sin(x / 7))) && drift > 0.62) {
        if (start === -1) start = y;
      } else if (start !== -1) {
        snowDrifts.rect(x, start, 1, y - start);
        start = -1;
      }
    }
  }
  function paintScene(target, season, drift = 0) {
    const ctx = target.getContext("2d"),
      colors = palette[season];
    ctx.imageSmoothingEnabled = false;
    const patterns = ["short_grass", "gravel_bar", "shallow_water", "open_water"].map((key) => {
      const tile = frame(key, season);
      return tile && ctx.createPattern(tile, "repeat");
    });
    for (let i = 0; i < masks.length; i++) {
      ctx.fillStyle = colors[i];
      ctx.fill(masks[i]);
      if (patterns[i]) {
        ctx.globalAlpha = [0.22, 0.68, 0.34, 0.23][i];
        ctx.fillStyle = patterns[i];
        ctx.fill(masks[i]);
        ctx.globalAlpha = 1;
      }
    }
    function place(key, x, y, scale = 1) {
      const art = frame(key, season);
      if (!art) return;
      const [ax, ay] = entries.get(key).anchor;
      const cap = season === "winter" && (key.endsWith("_tree") || key === "crevice_rock");
      ctx.drawImage(
        cap ? withSnow(art) : art,
        Math.round(x - ax * scale),
        Math.round(y - ay * scale),
        art.width * scale,
        art.height * scale,
      );
    }
    function centered(key, x, y) {
      const art = frame(key, season);
      if (art) ctx.drawImage(art, x - Math.floor(art.width / 2), y - Math.floor(art.height / 2));
    }
    function bird(key, x, y, flipped = false) {
      const { image, anchor } = birds.get(key);
      ctx.save();
      ctx.translate(x, y);
      if (flipped) ctx.scale(-1, 1);
      ctx.drawImage(image, -anchor[0], -anchor[1]);
      ctx.restore();
    }
    // Keep all anchors and bird pixel sizes identical across the four seasons.
    if (season === "winter") {
      const snow = frame("ground_snow", season);
      if (snow) {
        ctx.fillStyle = "#dce5dfc7";
        ctx.fill(snowDrifts);
        ctx.fillStyle = ctx.createPattern(snow, "repeat");
        ctx.globalAlpha = 0.42;
        ctx.fill(snowDrifts);
        ctx.globalAlpha = 1;
      }
    }
    if (season === "autumn" || season === "spring") {
      ctx.save();
      ctx.clip(masks[0]);
      [
        [70, 60],
        [88, 64],
        [93, 59],
        [211, 47],
      ].forEach(([x, y]) => centered("fallen_leaves", x, y));
      ctx.restore();
    }
    if (season === "spring" || season === "autumn") {
      const layer = season === "spring" ? "floating_petals" : "floating_leaves";
      const offset = Math.round(2 * Math.sin(drift));
      [
        [76, 6],
        [93, 10],
        [109, 5],
        [130, 17],
      ].forEach(([x, dy]) => centered(layer, x + offset, shore(x) + dy));
    }
    place("broadleaf_tree", 3, 45, 2);
    place(entries.has("red_pine_tree") ? "red_pine_tree" : "conifer_tree", 178, 39);
    if (entries.has("willow_tree")) place("willow_tree", 310, 65, 2);
    else place("broadleaf_tree", 318, 47, 2);
    place("dense_scrub", 148, 46);
    if (entries.has("maple_tree")) place("maple_tree", 127, 60);
    else place("cherry_tree", 122, 54);
    place("cherry_tree", 64, 94, 2);
    place("fern_patch", 28, 81);
    place("reed_clump", 222, shore(222) + 4);
    place("aquatic_plants", 226, shore(226) + 10);
    place("crevice_rock", 263, shore(263));
    place("reed_clump", 337, shore(337) + 1);
    ctx.fillStyle = "#26372738";
    ctx.fillRect(163, shore(169) - 2, 14, 2);
    ctx.fillRect(165, shore(169), 10, 1);
    bird("white_wagtail", 169, shore(169) - 2);
    // Preserve the native upper body; the waterline occludes the belly and both feet.
    const duck = birds.get("mallard").image,
      duckX = 107,
      waterY = 132,
      cut = 32;
    ctx.fillStyle = "#bcd1bf";
    ctx.fillRect(duckX - 19, waterY + 1, 5, 1);
    ctx.fillRect(duckX + 11, waterY, 8, 1);
    ctx.fillStyle = "#527d7c";
    ctx.fillRect(duckX - 15, waterY, 26, 1);
    ctx.drawImage(duck, 0, 0, duck.width, cut, duckX - 24, waterY - cut, duck.width, cut);
    ctx.fillStyle = "#b0cbbf";
    ctx.fillRect(duckX - 11, waterY + 2, 19, 1);
    const branch = frame("overwater_perch", season);
    if (branch) {
      const [ax, ay] = entries.get("overwater_perch").anchor;
      const baseX = 314,
        baseY = shore(baseX) - 2,
        scale = 2;
      const [px, py] = perchPixel(branch);
      const [refX, refY] = perchPixel(frame("overwater_perch", "spring") || branch);
      // Lean the branch out from its land anchor in whole-pixel vertical steps.
      const tipWeight = (col) => Math.max(0, Math.min(1, (col - ax) / (px - ax || 1)));
      const xAt = (col) => baseX - (col - ax) * scale + Math.round((px - refX) * scale * tipWeight(col));
      const bend = (col) =>
        Math.floor((col - ax) * 0.35) * scale + Math.round((refY - py) * scale * tipWeight(col));
      for (let col = 0; col < branch.width; col++) {
        ctx.drawImage(
          branch,
          col,
          0,
          1,
          branch.height,
          xAt(col),
          baseY - ay * scale + bend(col),
          scale,
          branch.height * scale,
        );
      }
      bird("common_kingfisher", xAt(px), baseY + (py - ay) * scale + bend(px) + 1, true);
    }
  }
  const detail = byId("detail");
  function showDetail(item) {
    byId("detail-title").textContent = item.label;
    byId("detail-meta").textContent = [item.category, item.placement, item.size].join(" · ");
    byId("detail-note").textContent = item.birds.length ? "배치 예시 · " + item.birds.join(", ") : "";
    const grid = byId("details");
    grid.replaceChildren();
    grid.classList.toggle("zoomed", zoom === 4);
    for (const [i, season] of seasons.entries()) {
      const figure = make("figure"),
        caption = make("figcaption");
      caption.append(write("strong", names[i]));
      figure.append(specimen(item, season, zoom), caption);
      grid.append(figure);
    }
    byId("bloom-section").hidden = item.key !== "cherry_tree";
    const bloomFrames = byId("bloom-frames");
    bloomFrames.replaceChildren();
    if (item.key === "cherry_tree") {
      const { width: w, height: h } = data.bloom;
      bloomFrames.classList.toggle("zoomed", zoom === 4);
      ["꽃눈", "피기 시작", "만개", "낙화"].forEach((label, index) => {
        const frame = canvas(w, h),
          figure = make("figure");
        frame
          .getContext("2d")
          .drawImage(bloomPlate, (index % 2) * w, Math.floor(index / 2) * h, w, h, 0, 0, w, h);
        figure.append(sample(frame, zoom), write("figcaption", label));
        bloomFrames.append(figure);
      });
    }
    detail.showModal();
  }
  function renderCards() {
    const grid = byId("catalogue"),
      category = byId("category").value,
      treesOnly = category === "나무";
    const query = byId("filter").value.trim().toLowerCase();
    grid.replaceChildren();
    document.documentElement.style.setProperty("--min-card", zoom === 4 ? "238px" : "162px");
    let count = 0,
      tools = 0;
    for (const group of categories) {
      if (category && !treesOnly && category !== group) continue;
      const items = data.entries.filter(
        (item) =>
          item.category === group &&
          (!treesOnly || item.key.endsWith("_tree")) &&
          [item.label, item.key, item.category, item.placement, ...item.birds]
            .join(" ")
            .toLowerCase()
            .includes(query),
      );
      if (!items.length) continue;
      const section = make("section", "group"),
        title = write("h2", treesOnly ? "나무" : group),
        tiles = make("div", "tiles");
      title.append(write("span", String(items.length)));
      for (const item of items) {
        const card = make("button", "card"),
          caption = make("div", "caption");
        card.type = "button";
        card.dataset.key = item.key;
        caption.append(write("strong", item.label), write("small", item.size));
        card.append(specimen(item, selected, zoom), caption);
        card.addEventListener("click", () => showDetail(item));
        tiles.append(card);
        if (item.frames) count++;
        else tools++;
      }
      section.append(title, tiles);
      grid.append(section);
    }
    byId("count").textContent = treesOnly ? `나무 ${count}종` : `월드 ${count} · 편집 도구 ${tools}`;
    byId("empty").hidden = count + tools > 0;
    document.querySelectorAll("[data-zoom]").forEach((button) => {
      const active = Number(button.dataset.zoom) === zoom;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }
  function setSeason(season) {
    selected = season;
    byId("scene-title").textContent = names[seasons.indexOf(season)] + " 강변";
    byId("main-scene").setAttribute("aria-label", byId("scene-title").textContent);
    document.querySelectorAll("[data-season]").forEach((button) => {
      const active = button.dataset.season === season;
      button.setAttribute("aria-pressed", String(active));
      button.classList.toggle("active", active);
    });
    paintScene(byId("main-scene"), season);
    renderCards();
  }
  async function start() {
    [atlas, bloomPlate, birds] = await Promise.all([
      loadImage(data.atlas),
      loadImage(data.bloom.image),
      Promise.all(
        data.birds.map(async (bird) => [bird.key, { ...bird, image: await loadImage(bird.image) }]),
      ).then((rows) => new Map(rows)),
    ]);
    for (let i = 0; i < seasons.length; i++) {
      const season = seasons[i],
        button = make("button", "season"),
        preview = canvas(width, height);
      button.type = "button";
      button.dataset.season = season;
      preview.setAttribute("aria-hidden", "true");
      paintScene(preview, season);
      button.append(preview, write("span", names[i]));
      button.addEventListener("click", () => setSeason(season));
      byId("seasons").append(button);
    }
    if (hasTreeVariants) {
      byId("category").add(new Option("나무", "나무"));
      if (location.hash === "#trees") byId("category").value = "나무";
    }
    categories.forEach((name) => byId("category").add(new Option(name, name)));
    byId("filter").addEventListener("input", renderCards);
    byId("category").addEventListener("change", renderCards);
    document.querySelectorAll("[data-zoom]").forEach((button) =>
      button.addEventListener("click", () => {
        zoom = Number(button.dataset.zoom);
        renderCards();
      }),
    );
    byId("close").addEventListener("click", () => detail.close());
    detail.addEventListener("click", (e) => {
      if (e.target === detail) {
        const b = detail.getBoundingClientRect();
        if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)
          detail.close();
      }
    });
    setSeason(selected);
    const scene = byId("main-scene"),
      reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    let sceneVisible = true;
    new IntersectionObserver(([entry]) => {
      sceneVisible = entry.isIntersecting;
    }).observe(scene);
    window.setInterval(() => {
      if (
        sceneVisible &&
        !document.hidden &&
        !detail.open &&
        !reduced.matches &&
        ["spring", "autumn"].includes(selected)
      ) {
        paintScene(scene, selected, performance.now() / 2200);
      }
    }, 350);
  }
  start().catch((error) => {
    byId("count").textContent = error.message;
  });
})();
