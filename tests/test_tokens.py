"""Tests for the model tier and the local image token math.

JS analogy: unit tests for pure helper functions.
"""

import pytest

from llm_interceptor_proxy.tokens import (
    TIER_CAPS,
    billed_tokens,
    fit,
    image_tokens,
    model_tier,
    resized_size,
)


def test_image_tokens() -> None:
    assert image_tokens(1000, 1000) == 1296
    assert image_tokens(28, 28) == 1
    assert image_tokens(29, 28) == 2


@pytest.mark.parametrize(
    ("model", "tier"),
    [
        ("claude-sonnet-5-5", "high"),
        ("claude-haiku-5-5", "high"),
        ("claude-opus-4-7", "high"),
        ("us.anthropic.claude-opus-5-5", "high"),
        ("claude-sonnet-4-5", "standard"),
        ("claude-haiku-4-5-20251001", "standard"),
        ("some-other-model", "standard"),
        ("", "standard"),
        # Names with one version number: 5 is later than 4.7.
        ("claude-sonnet-5", "high"),
        ("claude-opus-5", "high"),
        ("claude-fable-5", "high"),
        # Version 4.0: the long number is a release date, not a minor version.
        ("claude-opus-4-20250514", "standard"),
        ("claude-sonnet-4-20250514", "standard"),
    ],
)
def test_model_tier(model: str, tier: str) -> None:
    assert model_tier(model) == tier


@pytest.mark.parametrize("caps", [(1568, 1568), (1024, 1024), (2576, 4784)])
@pytest.mark.parametrize(
    "size", [(1, 1), (100, 80), (6000, 4000), (4000, 6000), (8000, 300), (1, 8000), (1569, 20)]
)
def test_fit_never_upscales_and_respects_both_caps(
    size: tuple[int, int], caps: tuple[int, int]
) -> None:
    width, height = fit(*size, *caps)
    assert 1 <= width <= size[0] and 1 <= height <= size[1]
    assert max(width, height) <= caps[0]
    assert image_tokens(width, height) <= caps[1]


def test_fit_keeps_an_image_that_already_fits() -> None:
    assert fit(800, 600, 1568, 1568) == (800, 600)


# The table in Anthropic's Vision docs, plus the A4 example from its resizing guide.
@pytest.mark.parametrize(
    ("size", "tier", "resized", "tokens"),
    [
        ((200, 200), "standard", (200, 200), 64),
        ((1000, 1000), "high", (1000, 1000), 1296),
        ((1092, 1092), "standard", (1092, 1092), 1521),
        ((1920, 1080), "standard", (1456, 819), 1560),
        ((1920, 1080), "high", (1920, 1080), 2691),
        ((2000, 1500), "standard", (1269, 952), 1564),
        ((2000, 1500), "high", (2000, 1500), 3888),
        ((3840, 2160), "standard", (1456, 819), 1560),
        ((3840, 2160), "high", (2576, 1449), 4784),
        ((1075, 1520), "standard", (924, 1307), 1551),
    ],
)
def test_billed_size_matches_anthropics_published_examples(
    size: tuple[int, int], tier, resized: tuple[int, int], tokens: int
) -> None:
    width, height = resized_size(*size, *TIER_CAPS[tier])
    # The docs table gives 1269 px where their own reference code gives 1270.
    assert (width, height) == pytest.approx(resized, abs=1)
    assert billed_tokens(*size, tier) == tokens


def test_a_tall_image_is_handled_like_a_wide_one() -> None:
    wide = resized_size(3000, 1000, 1568, 1568)
    assert resized_size(1000, 3000, 1568, 1568) == wide[::-1]
