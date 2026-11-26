"""Tests for config loading, header validation and the page-range parser.

JS analogy: unit tests for a Zod schema.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_interceptor_proxy.policy import (
    AppConfig,
    HeaderError,
    build_policy,
    load_config,
    parse_page_ranges,
)


@pytest.mark.parametrize(
    ("text", "pages"),
    [
        ("3,7-9", {3, 7, 8, 9}),
        (" 3, 3 , 7 - 9 ", {3, 7, 8, 9}),
        ("5-5", {5}),
        ("1", {1}),
        ("600", {600}),
    ],
)
def test_page_ranges_valid(text: str, pages: set[int]) -> None:
    assert parse_page_ranges(text) == pages


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  ",
        "a-",
        "3,",
        ",3",
        "3,,4",
        "0",
        "0-2",
        "9-7",
        "601",
        "1-1000000000",
        "-3",
        "3-",
        "1-2-3",
        "1.5",
        "3 4",
        "٣",  # a non-Latin digit
        "9" * 5000,
    ],
)
def test_page_ranges_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        parse_page_ranges(text)


def test_shipped_toml_matches_built_in_defaults() -> None:
    assert load_config(Path("optimizer.toml")) == AppConfig()


def test_missing_file_uses_defaults(tmp_path: Path) -> None:
    assert load_config(tmp_path / "absent.toml") == AppConfig()


def test_partial_level_keeps_that_levels_defaults(tmp_path: Path) -> None:
    path = tmp_path / "optimizer.toml"
    path.write_text("[levels.aggressive.image]\njpeg_quality = 60\n")
    image = load_config(path).levels.aggressive.image
    assert (image.jpeg_quality, image.max_long_edge, image.max_tokens) == (60, 1024, 1024)


@pytest.mark.parametrize(
    "toml",
    [
        '[general]\ndefault_level = "turbo"\n',
        "[pdf]\ntable_validaton = false\n",  # misspelled key
        "[pdf]\nforce_image_pages = [0]\n",
    ],
)
def test_bad_toml_is_rejected(tmp_path: Path, toml: str) -> None:
    path = tmp_path / "optimizer.toml"
    path.write_text(toml)
    with pytest.raises(ValidationError):
        load_config(path)


def test_default_policy() -> None:
    policy = build_policy({}, AppConfig())
    assert policy.level == "balanced"
    assert policy.pdf is not None and policy.pdf.complex_page_strategy == "image+text"
    assert (policy.web_enabled, policy.count_only, policy.tag) == (False, False, None)


def test_headers_override_config_in_any_letter_case() -> None:
    policy = build_policy(
        {
            "X-OPTIMIZE-LEVEL": "aggressive",
            "x-pdf-mode": "text-only",
            "X-Pdf-Complex-Strategy": "image+text",
            "X-PDF-Force-Image-Pages": "7-9,3",
            "X-Optimize-Web": "true",
            "X-Proxy-Count-Only": "true",
            "X-Proxy-Tag": "bench-1",
        },
        AppConfig(),
    )
    assert policy.level == "aggressive"
    assert policy.image is not None and policy.image.max_long_edge == 1024
    assert policy.pdf is not None
    assert (policy.pdf.mode, policy.pdf.complex_page_strategy) == ("text-only", "image+text")
    assert policy.pdf_rules.force_image_pages == (3, 7, 8, 9)
    assert (policy.web_enabled, policy.count_only, policy.tag) == (True, True, "bench-1")


def test_level_off_has_no_optimizer_settings() -> None:
    policy = build_policy({"x-optimize-level": "off"}, AppConfig())
    assert (policy.image, policy.pdf, policy.web) == (None, None, None)


def test_policy_is_immutable() -> None:
    policy = build_policy({}, AppConfig())
    with pytest.raises(ValidationError):
        policy.level = "off"


@pytest.mark.parametrize(
    ("header", "value"),
    [
        ("X-Optimize-Level", "turbo"),
        ("X-PDF-Mode", "fast"),
        ("X-PDF-Complex-Strategy", "text"),
        ("X-PDF-Force-Image-Pages", "a-"),
        ("X-Optimize-Web", "yes"),
        ("X-Proxy-Count-Only", "1"),
        ("X-Proxy-Count-Only", "false,true"),  # the same header sent twice
        ("X-Proxy-Tag", "x" * 65),
    ],
)
def test_invalid_header(header: str, value: str) -> None:
    with pytest.raises(HeaderError, match=f"^{header}: "):
        build_policy({header.lower(): value}, AppConfig())
