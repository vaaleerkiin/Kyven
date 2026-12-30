"""Render local, labelled comparison plates from the measured EXRs."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shot import FRAMES, OUT, read, reference, shot, srgb

BG = np.array([0.011, 0.024, 0.042], np.float32)
PAPER = "#10161e"
WHITE = "#f3f6fa"
MUTED = "#b5c3d3"
TEAL = "#60dfcb"
ORANGE = "#ffb673"
NAMES = ("Original", "FBA", "WAFT EdgeExtend")
SUBS = ("Исходный RGB × альфа", "Только некоммерческий тест", "Векторы ±2 кадра  /  край 9 px")
ACCENTS = (WHITE, ORANGE, TEAL)
PREMULT = "premult"


def label(
    im: Image.Image,
    pos: tuple,
    text: str,
    px: int,
    color: str = WHITE,
    bold: bool = False,
    anchor: str = "lt",
) -> None:
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    font = ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), px)
    ImageDraw.Draw(im).text(pos, text, fill=color, font=font, anchor=anchor)


def plates(n: int) -> list:
    rgb, a = shot(n)
    fba = reference(n, a)
    pm = read(OUT / f"{PREMULT}.{n:04}.exr")
    if not np.array_equal(a, pm[..., 3]):
        raise ValueError(f"Different alpha on {n}")
    return [rgb * a[..., None], fba, pm[..., :3], a]


def panel(data: list, k: int, box: tuple, scale: int) -> Image.Image:
    x, y, r, b = box
    v = data[k][y:b, x:r]
    alpha = data[-1][y:b, x:r, None]
    tile = Image.fromarray(np.rint(srgb(v + (1 - alpha) * BG) * 255).astype("uint8"))
    return tile.resize(((r - x) * scale, (b - y) * scale), Image.Resampling.NEAREST)


def header(im: Image.Image, title: str, sub: str, w: int) -> None:
    label(im, (24, 19), title, 28, WHITE, True)
    label(im, (im.width - 24, 26), "KYVEN    /    PF0061-01", 17, TEAL, True, "rt")
    label(im, (24, 63), sub, 18, MUTED)
    for k in range(3):
        x = 24 + k * (w + 12)
        ImageDraw.Draw(im).rectangle((x, 105, x + w - 1, 107), fill=ACCENTS[k])
        label(im, (x, 119), NAMES[k], 23, ACCENTS[k], True)
        label(im, (x, 151), SUBS[k], 16, MUTED)


def still() -> None:
    data = plates(45)
    w = 480
    im = Image.new("RGB", (w * 3 + 72, 604), PAPER)
    header(
        im,
        "Кадр 45    /    Кисть и предплечье",
        "Одна альфа и один фон во всех трёх вариантах. Внизу крупнее показан край под рукой.",
        w,
    )
    for k in range(3):
        x = 24 + k * (w + 12)
        im.paste(panel(data, k, (866, 442, 1026, 524), 3), (x, 182))
        im.paste(panel(data, k, (909, 486, 1005, 514), 5), (x, 440))
    im.save(OUT / "hand-45.png")


def contour() -> None:
    old = BASE / "before/premult.0045.exr"
    if not old.exists():
        return
    pair = [read(old), read(OUT / f"{PREMULT}.0045.exr")]
    assert np.array_equal(pair[0][..., 3], pair[1][..., 3])
    im = Image.new("RGB", (1224, 810), PAPER)
    label(im, (24, 18), "Кадр 45    /    Контур рукава", 27, WHITE, True)
    label(im, (1200, 26), "WAFT    /    6×", 18, TEAL, True, "rt")
    for i, rgba in enumerate(pair):
        x = 24 + i * 594
        label(im, (x, 69), ("До исправления", "После исправления")[i], 22, (ORANGE, TEAL)[i], True)
        patch = rgba[440:512, 871:968]
        comp = patch[..., :3] + BG * (1 - patch[..., 3:])
        for y, gain, roi in [(111, 1, comp), (596, 4, comp[36:68])]:
            tile = Image.fromarray(np.rint(srgb(roi * gain) * 255).astype("uint8"))
            im.paste(tile.resize((582, tile.height * 6), Image.Resampling.NEAREST), (x, y))
    label(
        im,
        (24, 559),
        "Нижняя кромка    /    экспозиция +2 ступени для проверки тёмных участков",
        18,
        MUTED,
    )
    im.save(OUT / "contour-45.png")


# Display windows only. No point here is fed to the reconstruction.
HANDS = [
    (896, 387),
    (916, 338),
    (927, 298),
    (947, 277),
    (951, 321),
    (947, 401),
    (946, 480),
    (909, 533),
    (946, 354),
    (970, 354),
    (997, 354),
    (1016, 364),
    (1037, 398),
]


def edge_sheet() -> None:
    w = 480
    examples = [
        (41, 926, 297, "Кисть"),
        (44, 949, 405, "Смаз"),
        (45, 946, 480, "Рукав"),
        (46, 913, 532, "Рука"),
        (48, 974, 354, "Пальцы"),
        (45, 842, 351, "Волосы"),
    ]
    im = Image.new("RGB", (w * 3 + 72, 190 + len(examples) * 270), PAPER)
    header(
        im,
        "Границы объекта    /    3×",
        "Исходная альфа  •  один фон  •  без повышения резкости",
        w,
    )
    for row, (n, cx, cy, what) in enumerate(examples):
        data = plates(n)
        y = 182 + row * 270
        for k in range(3):
            x = 24 + k * (w + 12)
            im.paste(panel(data, k, (cx - 80, cy - 43, cx + 80, cy + 43), 3), (x, y))
        ImageDraw.Draw(im).rectangle((24, y, 158, y + 30), fill=PAPER)
        label(im, (32, y + 4), f"{n}   /   {what}", 16, WHITE, True)
    im.save(OUT / "edges.png")


def video() -> None:
    frames = []
    for n, (x, y) in zip(FRAMES, HANDS):
        data = plates(n)
        im = Image.new("RGB", (1752, 1080), PAPER)
        label(im, (24, 16), f"PF0061-01     /     Кадр {n}     /     39–51", 25, WHITE, True)
        label(
            im,
            (620, 21),
            "Сверху  1:1      /      Снизу  4×      /      Одна альфа, один фон",
            18,
            MUTED,
        )
        for k in range(3):
            left = 24 + 572 * k
            label(im, (left, 61), NAMES[k], 23, ACCENTS[k], True)
            label(im, (left + 560, 67), SUBS[k], 16, MUTED, False, "rt")
            im.paste(panel(data, k, (552, 234, 1112, 906), 1), (left, 98))
            im.paste(panel(data, k, (x - 70, y - 36, x + 70, y + 36), 4), (left, 782))
        if n == 45:
            im.save(OUT / "overview.png")
        frames.append(im)
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    command = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1752x1080",
        "-framerate",
        "24000/1001",
        "-i",
        "pipe:0",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "13",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "iec61966-2-1",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        str(OUT / "PF0061-01-39-51.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for repeat, title in [(1, "Скорость  1×"), (4, "Замедление  ¼×")]:
            loop = []
            for frame in frames:
                im = frame.copy()
                label(im, (1728, 17), title, 22, TEAL, True, "rt")
                loop.append(im.tobytes())
            for _ in range(4):
                for pixels in loop:
                    for _ in range(repeat):
                        encoder.stdin.write(pixels)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Review encode failed")


BASE = OUT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true", help="Review Nuke renders from nuke_live.py")
    args = parser.parse_args()
    if args.live:
        OUT = args.out or BASE.parent / "waft-roi-rgba"
        PREMULT = "Premult RGBA"
        NAMES = (*NAMES[:2], "Smart Edge Extend")
        SUBS = (*SUBS[:2], "Nuke   /   WAFT с ROI   /   ±2 кадра")
    else:
        OUT = args.out or BASE
        settings = json.loads((OUT / "report.json").read_text())["settings"]
        SUBS = (
            *SUBS[:2],
            f"Векторы ±{settings['temporal_radius']} кадра  /  край {settings['inner_band']} px",
        )
    still()
    contour()
    edge_sheet()
    video()
