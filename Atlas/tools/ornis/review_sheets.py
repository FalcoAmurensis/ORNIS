"""Make 1x / nearest-neighbour 4x contact sheets from the release PNGs."""

from PIL import Image, ImageDraw, ImageFont

from .package import ANIMATIONS, ASSETS, PREVIEWS, read_json


def render_sheets():
    manifest = read_json(ASSETS / "manifest.json")
    rows = manifest["species"]
    by_index = {row["index"]: row for row in rows}
    pilot = [by_index[i] for i in (0, 2, 7, 1, 3) if i in by_index]
    groups = [("pilot", pilot)]
    for i in range(0, len(rows), 5):
        group = rows[i:i + 5]
        groups.append((f'classes-{group[0]["index"]:02d}-{group[-1]["index"]:02d}', group))
    dest = PREVIEWS / "review"
    dest.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    try:
        names = ImageFont.truetype("malgun.ttf", 14)
    except OSError:
        names = None
    overview = Image.new("RGB", (10 * 138, ((len(rows) + 9) // 10) * 102), "#24352f")
    labels = ImageDraw.Draw(overview)
    for i, row in enumerate(rows):
        x, y = (i % 10) * 138, (i // 10) * 102
        labels.rectangle((x + 2, y + 2, x + 135, y + 99), fill="#394a43")
        for action, dx, dy in (("portrait", 7, 6), ("idle", 76, 19)):
            size = row["frames"][action][0][2]
            with Image.open(ASSETS / row["sheets"][action]) as sheet:
                first = sheet.crop((0, 0, size, size))
                overview.paste(first, (x + dx, y + dy), first)
        caption = row["ko"] if names else row["key"]
        labels.text((x + 7, y + 76), caption, fill="#eff2e9", font=names or font)
    overview.save(dest / "all-species.png")
    actions = ["portrait", *(action for action in ANIMATIONS if action != "portrait")]

    for name, group in groups:
        if not group:
            continue
        col_x = {}
        width = 8
        max_height = 0
        for action in actions:
            frames = group[0]["frames"][action]
            col_x[action] = width
            width += frames[0][2] * len(frames) + 8
            max_height = max(max_height, frames[0][3])
        row_h = max_height + 22
        img = Image.new("RGB", (width, 20 + len(group) * row_h), "#e9e9dc")
        pen = ImageDraw.Draw(img)
        for action in actions:
            pen.text((col_x[action], 4), action, fill="#273a31", font=font)
        for n, row in enumerate(group):
            top = 20 + n * row_h
            pen.rectangle((0, top, width - 1, top + row_h - 1),
                          fill=("#e1e2d2", "#cbd3bd")[n % 2])
            for action in actions:
                with Image.open(ASSETS / row["sheets"][action]) as source:
                    img.paste(source, (col_x[action], top + (max_height - source.height) // 2), source)
            pen.text((8, top + max_height + 3), f'{row["index"]:02d}  {row["key"]}',
                     fill="#273a31", font=font)
        img.save(dest / (name + "-1x.png"))
        img.resize((img.width * 4, img.height * 4), Image.Resampling.NEAREST).save(
            dest / (name + "-4x.png"))


if __name__ == "__main__":
    render_sheets()
