"""Stack scan1 over scan2 for local pair verification."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def pair_letter(index: int) -> str:
    """0 -> A, 1 -> B, ... 25 -> Z, 26 -> AA."""
    n = index
    letters = ""
    while True:
        letters = chr(ord("A") + n % 26) + letters
        n = n // 26 - 1
        if n < 0:
            break
    return letters


def stack_filename(letter: str, run1_filename: str, run2_filename: str) -> str:
    r1 = Path(run1_filename).stem
    r2 = Path(run2_filename).stem
    return f"{letter}-scan1-{r1}__scan2-{r2}.jpg"


def _resize_to_width(img: Image.Image, width: int) -> Image.Image:
    w, h = img.size
    if w == width:
        return img
    scale = width / w
    return img.resize((width, int(h * scale)), Image.Resampling.LANCZOS)


def _label_bar(text: str, width: int, bar_h: int = 28) -> Image.Image:
    bar = Image.new("RGB", (width, bar_h), (32, 32, 32))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 6), text, fill=(240, 240, 240), font=font)
    return bar


def render_pair_stack(
    scan1_path: Path,
    scan2_path: Path,
    out_path: Path,
    *,
    panel_width: int = 1024,
    label_scan1: str = "scan1 (earlier)",
    label_scan2: str = "scan2 (later)",
) -> Path:
    """Top = scan1, bottom = scan2. Returns written path."""
    top = Image.open(scan1_path).convert("RGB")
    bottom = Image.open(scan2_path).convert("RGB")
    top = _resize_to_width(top, panel_width)
    bottom = _resize_to_width(bottom, panel_width)

    bar1 = _label_bar(label_scan1, panel_width)
    bar2 = _label_bar(label_scan2, panel_width)
    total_h = bar1.height + top.height + bar2.height + bottom.height
    canvas = Image.new("RGB", (panel_width, total_h), (32, 32, 32))
    y = 0
    for part in (bar1, top, bar2, bottom):
        canvas.paste(part, (0, y))
        y += part.height

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=90)
    return out_path


def render_sampled_pair_stacks(
    sampled_pairs: list[dict],
    output_dir: Path,
    *,
    panel_width: int = 1024,
) -> list[dict]:
    """Write one stacked JPEG per sampled pair. Returns manifest rows with render paths."""
    rows: list[dict] = []
    for i, sp in enumerate(sampled_pairs):
        letter = pair_letter(i)
        name = stack_filename(letter, sp["run1_filename"], sp["run2_filename"])
        out_path = output_dir / name
        render_pair_stack(
            Path(sp["run1_image"]),
            Path(sp["run2_image"]),
            out_path,
            panel_width=panel_width,
            label_scan1=f"{letter} · scan1 (earlier) · {sp['run1_filename']}",
            label_scan2=f"{letter} · scan2 (later) · {sp['run2_filename']}",
        )
        rows.append({**sp, "pair_letter": letter, "render_image": str(out_path.resolve())})
    return rows
