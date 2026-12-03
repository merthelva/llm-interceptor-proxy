"""Turns `optimizer.toml` plus request headers into one immutable `EffectivePolicy`.

Precedence: header > `optimizer.toml` > built-in defaults.

JS analogy: merging default props, a config file and per-request overrides, validated by Zod.
"""

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Level = Literal["off", "balanced", "aggressive"]
PdfMode = Literal["passthrough", "hybrid", "text-only"]
ComplexStrategy = Literal["image-only", "image+text"]

MAX_PAGE = 600  # the most pages the API accepts in one PDF
MAX_TAG_LENGTH = 64
PageNumber = Annotated[int, Field(ge=1, le=MAX_PAGE)]

# One part of a page list: "3" or "7-9". [0-9] excludes non-Latin digits.
_PAGE_PART = re.compile(r"\s*([0-9]{1,4})\s*(?:-\s*([0-9]{1,4})\s*)?")


class _Frozen(BaseModel):
    # frozen: read-only after creation. forbid: a misspelled toml key is an error.
    model_config = ConfigDict(frozen=True, extra="forbid")


class GeneralConfig(_Frozen):
    default_level: Level = "balanced"
    count_tokens: bool = True
    debug_artifacts: bool = True
    upstream_base_url: str = "https://api.anthropic.com"
    default_anthropic_version: str = "2023-06-01"


class ImageConfig(_Frozen):
    max_long_edge: int = 1568
    max_tokens: int = 1568
    jpeg_quality: int = 85
    crop_borders: bool = True


class PdfLevelConfig(_Frozen):
    mode: PdfMode = "hybrid"
    complex_page_strategy: ComplexStrategy = "image+text"


class WebLevelConfig(_Frozen):
    max_urls: int = 3
    max_page_tokens: int = 20000
    max_images: int = 2
    # Pages from earlier user messages added again on a follow-up, newest first. 0: none.
    max_earlier_pages: int = Field(default=5, ge=0)


class LevelConfig(_Frozen):
    image: ImageConfig = ImageConfig()
    pdf: PdfLevelConfig = PdfLevelConfig()
    web: WebLevelConfig = WebLevelConfig()


_AGGRESSIVE = LevelConfig(
    image=ImageConfig(max_long_edge=1024, max_tokens=1024, jpeg_quality=75),
    pdf=PdfLevelConfig(complex_page_strategy="image-only"),
    web=WebLevelConfig(max_page_tokens=8000, max_images=0),
)


class LevelsConfig(_Frozen):
    balanced: LevelConfig = LevelConfig()
    aggressive: LevelConfig = _AGGRESSIVE


class PdfRules(_Frozen):
    force_image_pages: tuple[PageNumber, ...] = ()
    table_validation: bool = True
    table_max_none_ratio: float = 0.10
    table_max_empty_ratio: float = 0.30
    table_search_max_grid: int = 5000  # horizontal x vertical line positions
    time_limit_s: float = Field(default=120, gt=0, allow_inf_nan=False)  # running time per PDF
    min_text_coverage: float = 0.90
    two_column_detection: bool = True
    row_order_check: bool = True  # keep the original if page text splits a row apart
    vector_object_threshold: int = 200
    figure_min_area_ratio: float = 0.02
    max_figures_per_page: int = 4
    figure_render_dpi: int = 150
    header_footer_zone: float = 0.08
    header_footer_min_page_ratio: float = 0.5
    blank_max_alnum: int = 5


class WebFetchConfig(_Frozen):
    fetch_timeout_s: float = 15
    max_fetch_bytes: int = 5_000_000
    # For reading one downloaded page (not for web PDFs, which use the [pdf] limit).
    time_limit_s: float = Field(default=60, gt=0, allow_inf_nan=False)  # running time
    memory_limit_mb: int = Field(default=1500, gt=0)  # per process; checked about every 0.1 s
    # How long a page added to a message is kept for later turns, after its last use. 0: off.
    page_memory_s: float = Field(default=3600, ge=0, allow_inf_nan=False)


class AppConfig(_Frozen):
    general: GeneralConfig = GeneralConfig()
    levels: LevelsConfig = LevelsConfig()
    pdf: PdfRules = PdfRules()
    web: WebFetchConfig = WebFetchConfig()


class EffectivePolicy(_Frozen):
    """The settings that apply to one request. The optimizer sections are None when off."""

    level: Level
    image: ImageConfig | None
    pdf: PdfLevelConfig | None
    web: WebLevelConfig | None
    pdf_rules: PdfRules
    web_enabled: bool
    count_only: bool
    count_simple: bool  # also count web pages as simple whole-page Markdown
    tag: str | None


class HeaderError(ValueError):
    """A proxy request header has an invalid value."""

    def __init__(self, header: str, problem: str) -> None:
        super().__init__(f"{header}: {problem}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path = Path("optimizer.toml")) -> AppConfig:
    """Read the toml file on top of the built-in defaults. A missing file means all defaults."""
    if not path.exists():
        return AppConfig()
    with path.open("rb") as file:
        from_file = tomllib.load(file)
    # Merge key by key, so a partly filled [levels.aggressive.*] keeps the aggressive defaults.
    return AppConfig.model_validate(_deep_merge(AppConfig().model_dump(), from_file))


def parse_page_ranges(text: str) -> set[int]:
    """Parse "3,7-9" into {3, 7, 8, 9}. Raises ValueError on anything unclear."""
    pages: set[int] = set()
    for part in text.split(","):
        match = _PAGE_PART.fullmatch(part)
        if match is None:
            raise ValueError("expected page numbers or ranges such as 3,7-9")
        start = int(match[1])
        end = int(match[2] or match[1])
        # Check the limits before range(), so a huge range is never built in memory.
        if not (1 <= start <= MAX_PAGE and 1 <= end <= MAX_PAGE):
            raise ValueError(f"page numbers must be between 1 and {MAX_PAGE}")
        if start > end:
            raise ValueError(f"range {start}-{end} is backwards")
        pages.update(range(start, end + 1))
    return pages


def _choice(headers: Mapping[str, str], name: str, allowed: tuple[str, ...]) -> str | None:
    value = headers.get(name.lower())
    if value is None:
        return None
    if value not in allowed:
        raise HeaderError(name, f"must be one of: {', '.join(allowed)}")
    return value


def _flag(headers: Mapping[str, str], name: str) -> bool:
    return _choice(headers, name, ("true", "false")) == "true"


def build_policy(headers: Mapping[str, str], config: AppConfig) -> EffectivePolicy:
    """Validate every proxy header and combine it with the config."""
    # Header names are case-insensitive, so compare them in lower case.
    found = {name.lower(): value.strip() for name, value in headers.items()}

    level = _choice(found, "X-Optimize-Level", get_args(Level)) or config.general.default_level
    pdf_mode = _choice(found, "X-PDF-Mode", get_args(PdfMode))
    strategy = _choice(found, "X-PDF-Complex-Strategy", get_args(ComplexStrategy))
    web_enabled = _flag(found, "X-Optimize-Web")
    count_only = _flag(found, "X-Proxy-Count-Only")
    count_simple = _flag(found, "X-Proxy-Count-Simple")
    # A third count only makes sense for measuring, so a request that is forwarded never has it.
    if count_simple and not count_only:
        raise HeaderError("X-Proxy-Count-Simple", "needs X-Proxy-Count-Only: true")

    pdf_rules = config.pdf
    raw_pages = found.get("x-pdf-force-image-pages")
    if raw_pages is not None:
        try:
            pages = parse_page_ranges(raw_pages)
        except ValueError as error:
            raise HeaderError("X-PDF-Force-Image-Pages", str(error)) from None
        pdf_rules = pdf_rules.model_copy(update={"force_image_pages": tuple(sorted(pages))})

    tag = found.get("x-proxy-tag")
    if tag is not None and len(tag) > MAX_TAG_LENGTH:
        raise HeaderError("X-Proxy-Tag", f"must be at most {MAX_TAG_LENGTH} characters")

    image = pdf = web = None
    if level != "off":
        preset: LevelConfig = getattr(config.levels, level)
        image, web = preset.image, preset.web
        overrides = {"mode": pdf_mode, "complex_page_strategy": strategy}
        pdf = preset.pdf.model_copy(update={k: v for k, v in overrides.items() if v})

    return EffectivePolicy.model_validate(
        {
            "level": level,
            "image": image,
            "pdf": pdf,
            "web": web,
            "pdf_rules": pdf_rules,
            "web_enabled": web_enabled,
            "count_only": count_only,
            "count_simple": count_simple,
            "tag": tag,
        }
    )
