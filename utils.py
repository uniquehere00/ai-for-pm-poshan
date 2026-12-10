"""Image preprocessing, bounding-box coordinate conversion, and drawing helpers."""

from __future__ import annotations

import hashlib
import io
import math
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

MAX_IMAGE_SIDE = 1600

# High-contrast, colourblind-friendly RGB palette for bounding boxes.
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (22, 163, 74),    # green
    (2, 132, 199),    # sky blue
    (217, 119, 6),    # amber
    (220, 38, 38),    # red
    (124, 58, 237),   # violet
    (13, 148, 136),   # teal
    (219, 39, 119),   # pink
    (79, 70, 229),    # indigo
)


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


def load_image(image_bytes: bytes) -> Image.Image:
    """Validate, EXIF-orient, RGB-convert, and downscale an uploaded image.

    Args:
        image_bytes: Raw bytes from an uploaded JPG or PNG file.

    Returns:
        A freshly decoded RGB Pillow Image with its longer side <= MAX_IMAGE_SIDE.

    Raises:
        InvalidImageError: If the bytes are empty or not a valid readable image.
    """
    if not image_bytes:
        raise InvalidImageError("The uploaded file is empty.")

    try:
        # Image.verify() checks file integrity but invalidates the Image instance,
        # so we verify on a first pass and reopen cleanly on a second pass.
        with Image.open(io.BytesIO(image_bytes)) as probe:
            probe.verify()

        with Image.open(io.BytesIO(image_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            rgb_image = oriented.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(
            "Could not read this image. Please upload a valid JPG or PNG photo."
        ) from exc

    width, height = rgb_image.size
    long_side = max(width, height)
    if long_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(long_side)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb_image = rgb_image.resize(new_size, Image.Resampling.LANCZOS)

    return rgb_image


def to_pixels(
    box_2d: Any,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Convert normalized Gemini [ymin, xmin, ymax, xmax] (0-1000) to pixel coords.

    Returns:
        (x1, y1, x2, y2) integer pixel tuple, or None if invalid or zero-area.
    """
    if width <= 0 or height <= 0:
        return None

    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None

    cleaned: list[float] = []
    for value in box_2d:
        # Reject booleans explicitly because isinstance(True, int) is True in Python.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        num = float(value)
        if not math.isfinite(num):
            return None
        cleaned.append(max(0.0, min(1000.0, num)))

    ymin_raw, xmin_raw, ymax_raw, xmax_raw = cleaned
    ymin = min(ymin_raw, ymax_raw)
    ymax = max(ymin_raw, ymax_raw)
    xmin = min(xmin_raw, xmax_raw)
    xmax = max(xmin_raw, xmax_raw)

    x1 = max(0, min(width, round((xmin / 1000.0) * width)))
    x2 = max(0, min(width, round((xmax / 1000.0) * width)))
    y1 = max(0, min(height, round((ymin / 1000.0) * height)))
    y2 = max(0, min(height, round((ymax / 1000.0) * height)))

    if x2 <= x1 or y2 <= y1:
        return None

    return (x1, y1, x2, y2)


def _color_for_label(label: str) -> tuple[int, int, int]:
    """Return a deterministic RGB colour for a given English food label."""
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return _PALETTE[digest[0] % len(_PALETTE)]


def _load_font(font_size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a legible scaled TrueType font on Windows or Linux."""
    candidates = (
        "arialbd.ttf",
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=font_size)
        except OSError:
            continue
    return ImageFont.load_default(size=font_size)


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Return True if two (x1, y1, x2, y2) rectangles overlap."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _choose_tag_rect(
    box: tuple[int, int, int, int],
    tag_w: int,
    tag_h: int,
    width: int,
    height: int,
    placed_tags: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Place a label tag cleanly near its box while avoiding previously drawn tags."""
    x1, y1, x2, y2 = box
    tx1 = max(0, min(x1, max(0, width - tag_w)))
    tx2 = min(width, tx1 + tag_w)

    # Candidate vertical positions: above box, inside top, inside bottom, below box.
    candidates_y = [
        y1 - tag_h,
        y1,
        max(0, y2 - tag_h),
        min(max(0, height - tag_h), y2),
    ]

    best_rect: tuple[int, int, int, int] | None = None
    for raw_y1 in candidates_y:
        ty1 = max(0, min(raw_y1, max(0, height - tag_h)))
        ty2 = min(height, ty1 + tag_h)
        candidate = (tx1, ty1, tx2, ty2)
        if best_rect is None:
            best_rect = candidate
        if not any(_boxes_overlap(candidate, prev) for prev in placed_tags):
            return candidate

    assert best_rect is not None
    return best_rect


def draw_boxes(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Return a copy of `image` with colour-coded English bounding boxes drawn."""
    annotated = image.copy()
    width, height = annotated.size
    if width <= 0 or height <= 0 or not detections:
        return annotated

    draw = ImageDraw.Draw(annotated)
    # Scale relative to image width so mobile screens render consistent, readable tags.
    line_width = max(3, round(width / 220))
    base_font_size = max(24, round(width / 22))
    placed_tags: list[tuple[int, int, int, int]] = []

    for item in detections:
        label = str(item.get("label", "")).strip()
        if not label:
            continue

        pixel_box = to_pixels(item.get("box_2d"), width, height)
        if pixel_box is None:
            continue

        x1, y1, x2, y2 = pixel_box
        color = _color_for_label(label)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Scale down only if a very long label would otherwise overflow image width.
        font_size = base_font_size
        while True:
            font = _load_font(font_size)
            pad_x = max(6, round(font_size * 0.28))
            pad_y = max(4, round(font_size * 0.20))
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            tag_w = text_w + (2 * pad_x)
            tag_h = text_h + (2 * pad_y)
            if tag_w <= width or font_size <= 14:
                break
            font_size = max(14, int(font_size * (width - 8) / max(1, tag_w)))

        tag_x1, tag_y1, tag_x2, tag_y2 = _choose_tag_rect(
            pixel_box, tag_w, tag_h, width, height, placed_tags
        )
        placed_tags.append((tag_x1, tag_y1, tag_x2, tag_y2))

        draw.rectangle([tag_x1, tag_y1, tag_x2, tag_y2], fill=color)
        draw.text(
            (tag_x1 + pad_x - text_bbox[0], tag_y1 + pad_y - text_bbox[1]),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return annotated
