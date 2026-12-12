/* All drawing coordinates denote a point on the ground, or the center in flight. */
window.BirdArt = (() => {
  let image = new Image();
  const species = new Map(ORNIS.manifest.species.map(row => [row.key, row]));
  const ready = new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = () => reject(new Error("아틀라스 PNG를 읽을 수 없습니다."));
  });
  image.src = ORNIS.atlas;
  function draw(ctx, key, action, frame, x, y, scale = 1, flip = false) {
    const frames = species.get(key).frames[action];
    const rect = frames[((Math.floor(frame) % frames.length) + frames.length) % frames.length];
    const [ax, ay] = ORNIS.manifest.animations[action].anchor;
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.translate(Math.round(x), Math.round(y));
    ctx.scale(flip ? -1 : 1, 1);
    ctx.drawImage(image, ...rect, Math.round(-ax * scale), Math.round(-ay * scale),
                  Math.round(rect[2] * scale), Math.round(rect[3] * scale));
    ctx.restore();
  }
  function useSheet(sheet) {
    if (!sheet.complete || !sheet.naturalWidth ||
        sheet.naturalWidth!==image.naturalWidth || sheet.naturalHeight!==image.naturalHeight)
      throw Error("조류 에셋 크기를 확인하세요.");
    image = sheet;
    window.dispatchEvent(new Event("ornis:bird-art"));
  }
  return { ready, draw, get image() { return image; }, useSheet };
})();
