"""Makes one image cheaper: turns it upright, crops plain borders, shrinks it, drops metadata.

JS analogy: an image pipeline built with `sharp`.
"""

import io
from dataclasses import dataclass, field
from typing import Literal

from PIL import ExifTags, Image, ImageChops, ImageCms, ImageOps

from llm_interceptor_proxy.policy import ImageConfig
from llm_interceptor_proxy.tokens import Tier, billed_tokens, fit

# Only the formats the API accepts. Without this list Pillow would try every format it
# knows on bytes sent by a client, including ones that start other programs to read them.
_FORMATS = ("JPEG", "PNG", "GIF", "WEBP")

_CROP_THRESHOLD = 12  # a channel must differ from the corner by more than this to count
_CROP_MAX_AREA_RATIO = 0.95  # not worth cropping if over 95% of the picture would remain
_CROP_MARGIN = 4
_MAX_EDGE = 8000
_MAX_BASE64_BYTES = 10 * 1024 * 1024

# What kinds of picture each kind of colour profile can describe.
_PROFILE_MODES = {
    "RGB": ("RGB", ("RGB", "RGBA", "RGBX", "P", "PA")),
    "GRAY": ("L", ("L", "LA", "1")),
    "CMYK": ("CMYK", ("CMYK",)),
}


@dataclass
class ImageResult:
    data: bytes
    media_type: str
    width: int
    height: int
    bytes_len: int
    est_tokens: int
    action: Literal["optimized", "passthrough"]
    reason: str
    # The upright original, for the Before side of the debug page.
    before_width: int
    before_height: int
    before_est_tokens: int
    steps: list[str] = field(default_factory=list)  # a fresh list for each result


def _is_sixteen_bit(image: Image.Image) -> bool:
    return image.mode == "I" or image.mode.startswith("I;16")


def _to_eight_bit(image: Image.Image) -> Image.Image:
    """Scale 16-bit grey to 8-bit. A plain convert() cuts off at 255: nearly all white."""
    if "transparency" in image.info:
        raise ValueError("16-bit images with a see-through colour are not supported")
    return image.convert("I").point(lambda value: value * (1 / 256)).convert("L")


def _to_srgb(image: Image.Image, icc: bytes, transparent: bool) -> Image.Image:
    """Convert colours from the embedded profile to standard sRGB.

    The profile is removed afterwards, so without this the colours would change. Raises if
    the profile is broken or does not match the picture; the original is then kept.
    """
    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    # Bytes 16-19 of every ICC profile name the kind of colour it describes.
    space = icc[16:20].decode("ascii", errors="replace").strip()
    if space not in _PROFILE_MODES or image.mode not in _PROFILE_MODES[space][1]:
        raise ValueError(f"cannot apply a {space} colour profile to a {image.mode} image")
    alpha = image.convert("RGBA").getchannel("A") if transparent else None
    converted = ImageCms.profileToProfile(
        image.convert(_PROFILE_MODES[space][0]),
        profile,
        ImageCms.createProfile("sRGB"),
        outputMode="RGB",
    )
    assert converted is not None  # None only happens when converting in place
    if alpha is not None:
        converted.putalpha(alpha)
    return converted


def _content_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    """The box around everything that differs from the top-left pixel.

    Every channel is compared, transparency included. A grey version of the difference (the
    spec's method) misses black drawn on a see-through background, and pale colours.
    """
    rgba = image.convert("RGBA")
    corner = Image.new("RGBA", rgba.size, rgba.getpixel((0, 0)))  # type: ignore[arg-type]
    red, green, blue, alpha = ImageChops.difference(rgba, corner).split()
    biggest = ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))
    # A lookup table: each of the 256 possible values becomes black (same) or white (differs).
    mask = biggest.point([255 if value > _CROP_THRESHOLD else 0 for value in range(256)])
    return mask.getbbox()


def _crop_borders(image: Image.Image) -> Image.Image:
    box = _content_box(image)
    if box is None:
        return image
    left, top, right, bottom = box
    if (right - left) * (bottom - top) > _CROP_MAX_AREA_RATIO * image.width * image.height:
        return image
    return image.crop(
        (
            max(0, left - _CROP_MARGIN),
            max(0, top - _CROP_MARGIN),
            min(image.width, right + _CROP_MARGIN),
            min(image.height, bottom + _CROP_MARGIN),
        )
    )


def _encode(image: Image.Image, kind: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, kind, optimize=True, **options)
    return buffer.getvalue()


def optimize_image(
    src: bytes | Image.Image, media_type: str | None, params: ImageConfig, tier: Tier
) -> ImageResult:
    """Slow, CPU-bound work: call it with `asyncio.to_thread`. Raises on unreadable input."""
    if isinstance(src, bytes):
        original_bytes = src
        opened = Image.open(io.BytesIO(src), formats=_FORMATS)
        opened.load()  # for an animation this is the first frame
    else:
        original_bytes, opened = None, src
    source_format = opened.format
    icc = opened.info.get("icc_profile")
    steps: list[str] = []

    # Turn the picture upright first: the instruction for that lives in the metadata.
    orientation = opened.getexif().get(ExifTags.Base.Orientation, 1)
    image = ImageOps.exif_transpose(opened)
    if orientation != 1:
        steps.append("exif_transpose")
    before_width, before_height = image.size

    # Some formats mark see-through areas with one chosen colour instead of an extra channel.
    transparent = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    if _is_sixteen_bit(image):
        image = _to_eight_bit(image)
        steps.append("to_8_bit")
    if icc:
        image = _to_srgb(image, icc, transparent)
        steps.append("convert_srgb")
    image = image.convert("RGBA" if transparent else "RGB")

    if params.crop_borders:
        cropped = _crop_borders(image)
        if cropped.size != image.size:
            image = cropped
            steps.append("crop_borders")

    target = fit(image.width, image.height, params.max_long_edge, params.max_tokens)
    if target[0] * target[1] < image.width * image.height:
        image = image.resize(target, Image.Resampling.LANCZOS)
        steps.append("resize")

    # Pillow copies some metadata (colour profile, comment) into what it saves. Drop it all.
    image.info = {}
    if transparent:
        data, output_type = _encode(image, "PNG"), "image/png"
    else:
        jpeg = _encode(image, "JPEG", quality=params.jpeg_quality, progressive=True)
        data, output_type = jpeg, "image/jpeg"
        if source_format == "PNG":  # flat screenshots are often smaller as PNG
            png = _encode(image, "PNG")
            if len(png) < len(jpeg):
                data, output_type = png, "image/png"
    steps.append("strip_metadata")

    before_tokens = billed_tokens(before_width, before_height, tier)
    after_tokens = billed_tokens(image.width, image.height, tier)
    # No gain: neither cheaper nor smaller, so the original is better than a re-encoded copy.
    if original_bytes is not None and (
        after_tokens >= before_tokens and len(data) >= len(original_bytes)
    ):
        return ImageResult(
            data=original_bytes,
            media_type=media_type or Image.MIME[source_format or "PNG"],
            width=before_width,
            height=before_height,
            bytes_len=len(original_bytes),
            est_tokens=before_tokens,
            action="passthrough",
            reason="no gain",
            before_width=before_width,
            before_height=before_height,
            before_est_tokens=before_tokens,
            steps=steps,
        )

    # The limits the API sets. The size caps make these unreachable in normal use.
    if max(image.size) > _MAX_EDGE or (len(data) + 2) // 3 * 4 > _MAX_BASE64_BYTES:
        raise ValueError("the optimized image is over the API's size limits")
    return ImageResult(
        data=data,
        media_type=output_type,
        width=image.width,
        height=image.height,
        bytes_len=len(data),
        est_tokens=after_tokens,
        action="optimized",
        reason="; ".join(steps),
        before_width=before_width,
        before_height=before_height,
        before_est_tokens=before_tokens,
        steps=steps,
    )
