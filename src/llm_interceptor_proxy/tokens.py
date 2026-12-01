"""Local estimates of what an image costs in input tokens. Real counts come from `count_tokens`.

JS analogy: a small file of pure helper functions, with no side effects.
"""

import math
import re
from typing import Literal

Tier = Literal["standard", "high"]

# (longest edge in pixels, most visual tokens) the API accepts before it shrinks an image.
TIER_CAPS: dict[Tier, tuple[int, int]] = {"standard": (1568, 1568), "high": (2576, 4784)}

_PATCH = 28  # the API charges one token for each 28x28 pixel square
# The minor version is optional ("claude-sonnet-5") and has at most two digits, so the release
# date in a name such as "claude-opus-4-20250514" is not read as one.
_MODEL_VERSION = re.compile(r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2})(?!\d))?")


def model_tier(model: str) -> Tier:
    """High resolution for Claude 4.7 and later; unknown names count as standard."""
    found = _MODEL_VERSION.search(model)
    if found and (int(found[1]), int(found[2] or 0)) >= (4, 7):
        return "high"
    return "standard"


def image_tokens(width: int, height: int) -> int:
    return math.ceil(width / _PATCH) * math.ceil(height / _PATCH)


def fit(width: int, height: int, max_long_edge: int, max_tokens: int) -> tuple[int, int]:
    """The size the proxy shrinks an image to: within both limits, and never larger."""
    scale = min(1.0, max_long_edge / max(width, height))
    while image_tokens(round(width * scale), round(height * scale)) > max_tokens:
        scale *= 0.98
    return max(1, round(width * scale)), max(1, round(height * scale))


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """The size the API itself shrinks an image to.

    This is Anthropic's published rule (Vision docs, "How Claude resizes and pads images").
    It finds the largest size that fits, where `fit` above steps down 2% at a time, so it
    predicts the API's cost more closely. The limits apply to the image after the API pads
    it to a multiple of 28.
    """

    def fits(w: int, h: int) -> bool:
        return (
            math.ceil(w / _PATCH) * _PATCH <= max_edge
            and math.ceil(h / _PATCH) * _PATCH <= max_edge
            and image_tokens(w, h) <= max_tokens
        )

    if fits(width, height):
        return width, height
    if height > width:
        resized_height, resized_width = resized_size(height, width, max_edge, max_tokens)
        return resized_width, resized_height
    ratio = width / height
    low, high = 1, width  # `low` always fits and `high` never does: a binary search
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(middle, max(round(middle / ratio), 1)):
            low = middle
        else:
            high = middle
    return low, max(round(low / ratio), 1)


def billed_tokens(width: int, height: int, tier: Tier) -> int:
    """Estimated tokens charged, after the API's own shrinking."""
    return image_tokens(*resized_size(width, height, *TIER_CAPS[tier]))
