"""Show stored detector predictions and exact 224-pixel classification inputs for selected validation photos."""

import argparse
import json

from audit_detector_crop import DATA, OUT, decode, letterbox
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as tf
from train_baseline import ROOT, WEIGHTS, write_json

OUTPUT = DATA / "diagnostics/checklist"
FONT = "/mnt/c/Windows/Fonts/malgun.ttf"
BOLD = "/mnt/c/Windows/Fonts/malgunbd.ttf"
INK, MUTED, TEAL = "#173632", "#486460", "#00675C"
BOX, REGION = "#FFB331", "#29E6CC"
HEADINGS = ("크게 찍힌 새", "작게 찍힌 새", "여러 개의 검출 박스", "새 미검출")


def label(draw, point, text, size, *, bold=False, color=INK):
    font = ImageFont.truetype(BOLD if bold else FONT, size)
    draw.text(point, text, font=font, fill=color, anchor="lt")


def show_scene(canvas, rgb, prediction, top):
    # Draw on the displayed thumbnail only; the model input is recreated from the original pixels.
    thumb = rgb.copy()
    thumb.thumbnail((425, 224), Image.Resampling.LANCZOS)
    width, height = thumb.size
    left, y = 46 + (425 - width) // 2, top + (224 - height) // 2
    canvas.paste(thumb, (left, y))
    draw = ImageDraw.Draw(canvas)
    boxes = [(b["xyxy"], BOX) for b in prediction["bird_detections"]]
    if prediction["expanded_xyxy"]:
        boxes.insert(0, (prediction["expanded_xyxy"], REGION))
    for coords, color in boxes:
        x0, y0, x1, y1 = coords
        rect = (
            left + min(width - 1, round(x0 * width / rgb.width)),
            y + min(height - 1, round(y0 * height / rgb.height)),
            left + min(width - 1, round(x1 * width / rgb.width)),
            y + min(height - 1, round(y1 * height / rgb.height)),
        )
        draw.rectangle(rect, outline="#263733", width=4)
        draw.rectangle(rect, outline=color, width=2)


def render(ids):
    with (DATA / "dataset/manifest.jsonl").open(encoding="utf-8") as stream:
        manifest = {
            r["photo_id"]: r
            for line in stream
            if (r := json.loads(line))["split"] == "val"
        }
    result = {
        r["photo_id"]: r
        for r in json.loads((OUT / "boxes-and-predictions.json").read_bytes())
    }
    names = {
        r["key"]: r["ko"]
        for r in json.loads((ROOT / "src/bird_data/seed.json").read_bytes())
    }
    policy = WEIGHTS.transforms()
    canvas = Image.new("RGB", (1152, 1232), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    label(draw, (46, 26), "새 검출 후 분류기에 들어간 사진", 37, bold=True)
    label(
        draw,
        (47, 82),
        "iNaturalist 검증 사례 4장  ·  SSDLite320 + MobileNetV2  ·  검출 점수 0.50 이상",
        20,
        color=MUTED,
    )
    label(draw, (47, 144), "원본 사진", 21, bold=True)
    draw.line((156, 157, 184, 157), fill=BOX, width=4)
    label(draw, (192, 146), "검출", 17)
    draw.line((245, 157, 273, 157), fill=REGION, width=4)
    label(draw, (280, 146), "사용 영역", 17)
    label(draw, (506, 144), "실제 입력 224 × 224", 21, bold=True)
    label(draw, (771, 144), "사진 라벨과 1순위 예측", 21, bold=True)
    sources = []
    for position, (photo_id, heading) in enumerate(zip(ids, HEADINGS, strict=True)):
        record = manifest[photo_id]
        pred = result[photo_id]
        if (
            pred["sha256"] != record["sha256"]
            or pred["true_label"] != record["training_label"]
        ):
            raise ValueError(f"Record mismatch: {photo_id}")
        rgb = decode(record)
        top = 201 + 248 * position
        draw.line((46, top - 14, 1107, top - 14), fill="#CBDBD8", width=1)
        show_scene(canvas, rgb, pred, top)
        if pred["expanded_xyxy"]:
            input_rgb = tf.to_pil_image(
                letterbox(rgb.crop(tuple(pred["expanded_xyxy"])))
            )
        else:
            resized = tf.resize(
                rgb,
                policy.resize_size,
                interpolation=policy.interpolation,
                antialias=policy.antialias,
            )
            input_rgb = tf.center_crop(resized, policy.crop_size)
        canvas.paste(input_rgb, (506, top))
        label(draw, (771, top + 9), heading, 23, bold=True)
        hits = pred["bird_detections"]
        if hits:
            x0, y0, x1, y1 = hits[0]["xyxy"]
            area = (x1 - x0) * (y1 - y0) / (rgb.width * rgb.height)
            subtitle = f"최상위 검출 박스 면적 {area:.1%}"
            if len(hits) > 1:
                subtitle += f"  ·  박스 {len(hits)}개"
            prediction_label = "검출 영역"
        else:
            subtitle, prediction_label = (
                "검출 박스 없음  ·  중앙 크롭 적용",
                "중앙 크롭",
            )
        label(draw, (771, top + 52), subtitle, 17, color=MUTED)
        label(
            draw, (771, top + 96), f"사진 라벨   {names[record['training_label']]}", 19
        )
        label(draw, (771, top + 129), f"전체 사진   {names[pred['full']]}", 19)
        label(
            draw,
            (771, top + 162),
            f"{prediction_label}   {names[pred['roi_or_center']]}",
            20,
            bold=True,
            color=TEAL,
        )
        label(draw, (771, top + 202), f"iNaturalist 사진 {photo_id}", 15, color=MUTED)
        sources.append(
            {
                "heading": heading,
                "prediction": pred,
                **{
                    k: record[k]
                    for k in (
                        "photo_page",
                        "source_page",
                        "photo_license",
                        "attribution",
                        "photographer",
                    )
                },
            }
        )
    label(
        draw,
        (47, 1196),
        "검출 영역은 가장 점수가 높은 박스를 각 방향으로 20% 확장했습니다. 사례별 사진 출처와 이용 조건은 함께 제공한 JSON에 있습니다.",
        15,
        color=MUTED,
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    canvas.save(OUTPUT / "detection-examples.png")
    write_json(
        OUTPUT / "detection-examples.json",
        {
            "split": "val",
            "selection": "Illustrative, selected by scene and detection outcome",
            "examples": sources,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ids",
        type=int,
        nargs=4,
        help="Photo IDs, in order: large, small, multiple boxes, missed",
    )
    render(parser.parse_args().ids)
