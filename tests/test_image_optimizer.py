"""Tests for the image optimizer, and for how its results reach the request, files and viewer.

Several tests check that content survives: losing part of a picture also "saves" tokens.

JS analogy: unit tests for a `sharp` pipeline, plus integration tests with a mocked API.
"""

# F811: pytest passes the imported `fake` fixture in by argument name, which the linter
# reads as defining the name twice.
# ruff: noqa: F811

import base64
import copy
import importlib
import io
import json
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from PIL import Image, ImageCms, ImageDraw
from test_pipeline import COUNT_ONLY, counted, fake, records  # noqa: F401
from test_proxy_passthrough import BODY

from llm_interceptor_proxy import pipeline
from llm_interceptor_proxy.optimizers.image import ImageResult, optimize_image
from llm_interceptor_proxy.policy import AppConfig, GeneralConfig, ImageConfig
from llm_interceptor_proxy.providers.anthropic import AnthropicAdapter
from llm_interceptor_proxy.providers.base import ImagePart, TextPart, attachment_id

BALANCED = ImageConfig()
AGGRESSIVE = ImageConfig(max_long_edge=1024, max_tokens=1024, jpeg_quality=75)
NO_CROP = ImageConfig(crop_borders=False)
PROJECT = Path(__file__).parents[1]


def save(image: Image.Image, kind: str = "PNG", **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return buffer.getvalue()


def opened(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def run(data: bytes, media_type: str = "image/png", params: ImageConfig = BALANCED) -> ImageResult:
    return optimize_image(data, media_type, params, "high")


def pixel(image: Image.Image, x: int, y: int) -> tuple:
    value = image.convert("RGBA").getpixel((x, y))
    assert isinstance(value, tuple)
    return value


def count_pixels(image: Image.Image, matches) -> int:
    values = image.convert("RGBA").get_flattened_data()
    return sum(1 for value in values if matches(*value))  # type: ignore[misc]


def noisy(size: tuple[int, int]) -> Image.Image:
    return Image.effect_noise(size, 60).convert("RGB")


# --- the fixtures ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixtures_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("image-fixtures")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(PROJECT / "scripts"))
        make = importlib.import_module("make_fixtures")
        (folder / "generated").mkdir()
        for name in ("large_photo.jpg", "screenshot_borders.png"):
            make.FILES[name](folder / "generated" / name)
    return folder / "generated"


@pytest.mark.parametrize(
    ("params", "tokens"), [(BALANCED, 1536), (AGGRESSIVE, 925)], ids=["balanced", "aggressive"]
)
def test_large_photo_estimates(fixtures_dir: Path, params: ImageConfig, tokens: int) -> None:
    result = run((fixtures_dir / "large_photo.jpg").read_bytes(), "image/jpeg", params)
    assert (result.action, result.media_type) == ("optimized", "image/jpeg")
    assert (result.before_est_tokens, result.est_tokens) == (4704, tokens)
    assert "resize" in result.steps


def test_screenshot_borders_are_cropped(fixtures_dir: Path) -> None:
    data = (fixtures_dir / "screenshot_borders.png").read_bytes()
    result = run(data)
    assert "crop_borders" in result.steps
    assert result.est_tokens < result.before_est_tokens / 2
    image = opened(result.data)
    # The panel is 1600x800 plus a 4 px margin, so it is about twice as wide as tall.
    assert image.width / image.height == pytest.approx(1608 / 808, rel=0.01)
    # Just inside the margin is the dark panel outline, not a wide white border.
    assert sum(pixel(image, 5, image.height // 2)[:3]) < 400


# --- content must survive -------------------------------------------------------------------


def test_cropping_keeps_black_content_on_a_see_through_background() -> None:
    source = Image.new("RGBA", (600, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(source)
    draw.rectangle((50, 50, 349, 349), fill=(0, 0, 0, 255))
    draw.rectangle((500, 180, 539, 219), fill=(220, 0, 0, 255))
    result = run(save(source))
    image = opened(result.data)
    assert result.media_type == "image/png" and image.mode == "RGBA"
    assert image.size == (498, 308)  # from x 46 to 544 and y 46 to 354
    assert count_pixels(image, lambda r, g, b, a: a == 255 and r + g + b == 0) == 300 * 300
    assert pixel(image, 0, 0)[3] == 0  # still see-through


def test_cropping_keeps_pale_content() -> None:
    source = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(source)
    draw.rectangle((50, 50, 549, 119), fill=(255, 255, 150))
    draw.rectangle((250, 250, 349, 299), fill="black")
    result = run(save(source))
    assert (result.width, result.height) == (508, 258)
    assert count_pixels(opened(result.data), lambda r, g, b, a: r > 200 and b < 200) > 30_000


# The first box covers 96% of the picture, above the 95% limit; the second covers 92%.
@pytest.mark.parametrize(
    ("area", "cropped"), [((5, 5, 594, 394), False), ((10, 10, 589, 389), True)]
)
def test_cropping_only_when_enough_is_removed(area: tuple, cropped: bool) -> None:
    source = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(source).rectangle(area, fill="black")
    assert ("crop_borders" in run(save(source)).steps) is cropped


def test_cropping_can_be_switched_off_and_plain_images_survive() -> None:
    source = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(source).rectangle((200, 100, 300, 200), fill="black")
    assert run(save(source), params=NO_CROP).width == 600
    assert run(save(Image.new("RGB", (600, 400), "white"))).width == 600


def sixteen_bit_png(size: tuple[int, int]) -> bytes:
    grey = Image.new("I", size, 40_000)
    grey.paste(10_000, (size[0] // 4, size[1] // 4, size[0] // 2, size[1] // 2))
    data = save(grey.convert("I;16"))
    assert opened(data).mode.startswith("I")  # really is a 16-bit picture
    return data


def test_sixteen_bit_images_do_not_turn_white() -> None:
    result = run(sixteen_bit_png((3000, 2000)))
    low, high = opened(result.data).convert("L").getextrema()  # type: ignore[misc]
    assert result.action == "optimized" and "to_8_bit" in result.steps
    assert low == pytest.approx(10_000 // 256, abs=3)
    assert high == pytest.approx(40_000 // 256, abs=3)


@pytest.mark.parametrize("mode", ["RGB", "L", "P"])
def test_a_single_see_through_colour_stays_see_through(mode: str) -> None:
    source = Image.new("RGB", (3000, 2000), (255, 0, 255))
    ImageDraw.Draw(source).rectangle((1000, 500, 2000, 1500), fill=(0, 0, 0))
    ImageDraw.Draw(source).rectangle((200, 200, 400, 400), fill=(90, 90, 90))
    source = source.convert(mode)
    marker = source.getpixel((0, 0))
    data = save(source, transparency=marker)
    result = run(data, params=NO_CROP)
    image = opened(result.data)
    assert result.media_type == "image/png"
    assert pixel(image, 5, 5)[3] == 0
    assert pixel(image, image.width // 2, image.height // 2)[3] == 255


def test_png_with_alpha_stays_png() -> None:
    source = noisy((2000, 2000)).convert("RGBA")
    source.putalpha(128)
    result = run(save(source))
    assert result.media_type == "image/png" and opened(result.data).mode == "RGBA"


# --- orientation, metadata and colour -------------------------------------------------------


def exif_data(orientation: int = 1) -> Image.Exif:
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "SecretCameraMaker"
    return exif


def srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def test_orientation_is_applied_before_it_is_dropped() -> None:
    source = noisy((3000, 2000))
    result = run(save(source, "JPEG", exif=exif_data(orientation=6)), "image/jpeg")
    assert result.steps[0] == "exif_transpose"
    assert result.height > result.width
    assert (result.before_width, result.before_height) == (2000, 3000)


@pytest.mark.parametrize("target", ["JPEG", "PNG"])
@pytest.mark.parametrize("see_through", [False, True])
def test_no_metadata_is_written(target: str, see_through: bool) -> None:
    source = noisy((3000, 2000))
    if see_through:
        source = source.convert("RGBA")
        target = "PNG"
    options = {"exif": exif_data(), "icc_profile": srgb_profile()}
    if target == "JPEG":
        options["comment"] = b"SECRET-COMMENT"
    data = save(source, target, **options)
    assert opened(data).getexif() and "icc_profile" in opened(data).info
    result = run(data)
    image = opened(result.data)
    assert result.action == "optimized" and "strip_metadata" in result.steps
    assert not image.getexif()
    assert not {"icc_profile", "exif", "comment", "xmp"} & set(image.info)
    assert b"SecretCameraMaker" not in result.data and b"SECRET" not in result.data


def test_colour_profile_is_converted_before_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    converted = []
    real = ImageCms.profileToProfile

    def spy(image, source, target, **options):
        converted.append(image.mode)
        # Stands in for a real conversion, so the test can see that its result is used.
        real(image, source, target, **options)
        return Image.new("RGB", image.size, (10, 200, 30))

    monkeypatch.setattr(ImageCms, "profileToProfile", spy)
    source = noisy((3000, 2000)).convert("RGBA")
    source.putalpha(77)
    result = run(save(source, icc_profile=srgb_profile()))
    assert converted == ["RGB"] and "convert_srgb" in result.steps
    # Resizing a half see-through picture rounds colours slightly. Alpha is kept.
    assert pixel(opened(result.data), 50, 50) == pytest.approx((10, 200, 30, 77), abs=3)


@pytest.mark.parametrize(
    "profile", [b"not a colour profile" * 10, srgb_profile()], ids=["broken", "wrong-kind"]
)
def test_a_profile_that_cannot_be_applied_raises(profile: bytes) -> None:
    source = Image.effect_noise((3000, 2000), 60)  # grey, so an RGB profile cannot apply
    with pytest.raises(Exception):  # noqa: B017 - any failure keeps the original
        run(save(source, icc_profile=profile))


# --- formats and the no-gain guard ----------------------------------------------------------


def test_small_image_with_no_gain_is_returned_unchanged() -> None:
    # Already as small as the optimizer would make it, so a new copy cannot be smaller.
    data = save(Image.new("RGB", (100, 100), "navy"), optimize=True)
    result = run(data)
    assert (result.action, result.reason) == ("passthrough", "no gain")
    assert result.data == data and result.media_type == "image/png"
    assert result.est_tokens == result.before_est_tokens


def test_fewer_bytes_alone_counts_as_a_gain() -> None:
    data = save(noisy((100, 100)), "JPEG", quality=100)
    result = run(data, "image/jpeg")
    assert result.action == "optimized" and result.bytes_len < len(data)


def test_flat_png_stays_png_and_photo_like_png_becomes_jpeg() -> None:
    flat = Image.new("RGB", (3000, 2000), "white")
    ImageDraw.Draw(flat).rectangle((0, 0, 1500, 2000), fill="navy")
    assert run(save(flat), params=NO_CROP).media_type == "image/png"
    assert run(save(noisy((3000, 2000))), params=NO_CROP).media_type == "image/jpeg"


@pytest.mark.parametrize(("kind", "media_type"), [("GIF", "image/gif"), ("WEBP", "image/webp")])
def test_only_the_first_frame_of_an_animation_is_used(kind: str, media_type: str) -> None:
    frames = [Image.new("RGB", (3000, 2000), colour) for colour in ("red", "blue")]
    data = save(frames[0], kind, save_all=True, append_images=frames[1:])
    result = run(data, media_type, NO_CROP)
    image = opened(result.data)
    assert getattr(image, "n_frames", 1) == 1
    red, _, blue, _ = pixel(image, 10, 10)
    assert red > 200 and blue < 60


@pytest.mark.parametrize("data", [b"not an image", save(Image.new("RGB", (5, 5)), "BMP")])
def test_formats_outside_the_api_list_are_refused(data: bytes) -> None:
    with pytest.raises(Exception):  # noqa: B017
        run(data)


# --- finding and replacing blocks -----------------------------------------------------------


def adapter() -> AnthropicAdapter:
    return AnthropicAdapter(None, "k", "https://example.invalid", "v")  # type: ignore[arg-type]


def source(data: bytes = b"x", media_type: str = "image/png") -> dict:
    return {"type": "base64", "media_type": media_type, "data": base64.b64encode(data).decode()}


def test_attachment_discovery() -> None:
    body = {
        "messages": [
            {"role": "assistant", "content": [{"type": "image", "source": source()}]},
            {"role": "user", "content": "plain text"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image", "source": source()},
                    {"type": "image", "source": {"type": "url", "url": "https://x.invalid"}},
                    {"type": "document", "source": source(media_type="application/pdf")},
                    {"type": "document", "source": {"type": "text", "data": "t"}},
                    {"type": "tool_result", "content": [{"type": "image", "source": source()}]},
                    {"type": "tool_result", "content": "text result"},
                    "not a block",
                    {"type": "image", "source": None},
                ],
            },
        ]
    }
    found = [(ref.kind, attachment_id(ref.path)) for ref in adapter().find_attachments(body)]
    assert found == [("image", "m2.b1"), ("pdf", "m2.b3"), ("image", "m2.b5.t0")]
    skipped = {attachment_id(i.path): i.reason for i in adapter().find_skipped(body)}
    assert skipped == {
        "m2.b2": "source type url not optimized in MVP-1",
        "m2.b4": "source type text not optimized in MVP-1",
        "m2.b8": "source type None not optimized in MVP-1",
    }


@pytest.mark.parametrize("messages", [None, "text", [None, 3], [{"role": "user", "content": {}}]])
def test_odd_bodies_have_no_attachments(messages) -> None:
    assert adapter().find_attachments({"messages": messages}) == []


def test_replacing_moves_cache_control_to_the_last_block_and_merges_text() -> None:
    block = {"type": "image", "source": source(), "cache_control": {"type": "ephemeral"}}
    result = {"type": "tool_result", "content": [block, {"type": "text", "text": "after"}]}
    body = {"messages": [{"role": "user", "content": [result]}]}
    (ref,) = adapter().find_attachments(body)
    parts = [TextPart("a"), TextPart("b"), ImagePart(b"new", "image/jpeg")]
    adapter().replace_attachment(body, ref, parts)
    assert result["content"] == [
        {"type": "text", "text": "a\n\nb"},
        {
            "type": "image",
            "source": source(b"new", "image/jpeg"),
            "cache_control": {"type": "ephemeral"},
        },
        {"type": "text", "text": "after"},
    ]


# --- through the proxy ----------------------------------------------------------------------


def big_image_body(**extra) -> dict:
    block = {"type": "image", "source": source(save(noisy((3000, 2000)))), **extra}
    return {**BODY, "model": "claude-haiku-5-5", "messages": [{"role": "user", "content": [block]}]}


def sent_bodies(router: respx.MockRouter, name: str) -> list[dict]:
    return [json.loads(call.request.content) for call in router[name].calls]


def send(client: TestClient, body: dict, **headers: str):
    response = client.post("/v1/messages", json=body, headers={**COUNT_ONLY, **headers})
    assert response.status_code == 200
    return response.json()


def test_before_is_counted_on_the_original_and_after_on_the_optimized(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    body = big_image_body()
    fake["count"].mock(side_effect=[counted(4800), counted(1550)])
    answer = send(client, body)
    assert (answer["tokens_before"], answer["tokens_after"]) == (4800, 1550)
    assert answer["saved_pct"] == 67.7

    sizes = sorted(
        opened(base64.b64decode(sent["messages"][0]["content"][0]["source"]["data"])).width
        for sent in sent_bodies(fake, "count")
    )
    assert sizes[0] < sizes[1] == 3000

    record = records(tmp_path)[0]
    (decision,) = record["decisions"]
    assert (decision["id"], decision["action"]) == ("m0.b0", "optimized")
    assert decision["before"]["width"] == 3000 and decision["after"]["width"] == sizes[0]
    assert decision["after"]["est_tokens"] < decision["before"]["est_tokens"]
    assert record["timings_ms"]["optimize_ms"] > 0


def test_the_optimized_body_is_forwarded(client: TestClient, fake: respx.MockRouter) -> None:
    body = big_image_body(cache_control={"type": "ephemeral"})
    untouched = copy.deepcopy(body)
    assert client.post("/v1/messages", json=body).status_code == 200
    (forwarded,) = sent_bodies(fake, "messages")
    block = forwarded["messages"][0]["content"][0]
    assert block["cache_control"] == {"type": "ephemeral"}
    assert block["source"]["media_type"] == "image/jpeg"
    sent_before = untouched["messages"][0]["content"][0]["source"]["data"]
    assert len(block["source"]["data"]) < len(sent_before)
    assert forwarded["model"] == "claude-haiku-5-5"


def test_level_off_changes_nothing(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    body = big_image_body()
    client.post("/v1/messages", json=body, headers={"X-Optimize-Level": "off"})
    assert sent_bodies(fake, "messages") == [body]
    assert records(tmp_path)[0]["decisions"] == []


@pytest.mark.parametrize(
    ("block_extra", "body_extra"),
    [
        ({"transformations": {"oversized_image": "error"}}, {}),
        ({}, {"tools": [{"type": "computer_toolset_20260801"}]}),
        ({}, {"tools": [{"type": "computer_20251124", "name": "computer"}]}),
        ({}, {"tools": [{"type": "browser_toolset_20260801"}]}),
    ],
    ids=["never-resize", "computer-toolset", "computer-legacy", "browser"],
)
def test_images_that_must_not_be_resized_are_sent_unchanged(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, block_extra, body_extra
) -> None:
    body = {**big_image_body(**block_extra), **body_extra}
    assert client.post("/v1/messages", json=body).status_code == 200
    assert sent_bodies(fake, "messages") == [body]
    (decision,) = records(tmp_path)[0]["decisions"]
    assert decision["action"] == "skipped" and decision["reason"]


@pytest.mark.parametrize(
    "extra",
    [
        {"transformations": {"oversized_image": "downsize"}},
        {"transformations": None},
    ],
)
def test_other_images_and_tools_are_still_optimized(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path, extra
) -> None:
    tools = [{"name": "computer_helper", "input_schema": {"type": "object"}}]
    send(client, {**big_image_body(**extra), "tools": tools})
    assert records(tmp_path)[0]["decisions"][0]["action"] == "optimized"


@pytest.mark.parametrize("failure", ["raises", "bad-image", "bad-base64"])
def test_an_optimizer_failure_keeps_the_original(
    client: TestClient,
    fake: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    body = big_image_body()
    if failure == "raises":

        def broken(*args):
            raise RuntimeError("optimizer broke")

        monkeypatch.setattr(pipeline, "optimize_image", broken)
    else:
        data = "@@@" if failure == "bad-base64" else base64.b64encode(b"junk").decode()
        body["messages"][0]["content"][0]["source"]["data"] = data
    response = client.post("/v1/messages", json=body)
    assert response.status_code == 200
    assert sent_bodies(fake, "messages") == [body]
    (decision,) = records(tmp_path)[0]["decisions"]
    assert decision["action"] == "error" and decision["reason"]
    assert "0x" not in decision["reason"]


def test_one_bad_image_does_not_stop_the_next(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    body = big_image_body()
    body["messages"][0]["content"].insert(0, {"type": "image", "source": source(b"junk")})
    send(client, body)
    assert [d["action"] for d in records(tmp_path)[0]["decisions"]] == ["error", "optimized"]


def test_debug_files_and_viewer_show_both_images(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    request_id = send(client, big_image_body())["request_id"]
    folder = tmp_path / "debug" / request_id
    original = (folder / "originals" / "m0.b0.png").read_bytes()
    optimized = (folder / "optimized" / "m0.b0" / "image.jpg").read_bytes()
    assert opened(original).width == 3000 and opened(optimized).width < 3000
    saved = (folder / "optimized_request.json").read_text(encoding="utf-8")
    assert f"<base64 {len(optimized)} bytes → optimized/m0.b0/image.jpg>" in saved
    assert json.loads((folder / "decisions.json").read_text())[0]["artifacts"] == [
        "originals/m0.b0.png",
        "optimized/m0.b0/image.jpg",
    ]

    html = client.get(f"/_debug/{request_id}").text
    for name, data in (("originals/m0.b0.png", original), ("optimized/m0.b0/image.jpg", optimized)):
        url = f"/_debug/files/{request_id}/{name}"
        assert f'<img src="{url}"' in html
        assert client.get(url).content == data
        assert f"{len(data)} bytes" in html
    assert "3000 × 2000 px" in html and "local estimate" in html


def test_viewer_without_debug_files(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    client.app.state.config = AppConfig(general=GeneralConfig(debug_artifacts=False))  # type: ignore[attr-defined]
    request_id = send(client, big_image_body())["request_id"]
    assert records(tmp_path)[0]["decisions"][0]["artifacts"] == []
    html = client.get(f"/_debug/{request_id}").text
    assert "<img" not in html
    assert html.count("not available (turned off or failed to write)") >= 2


def test_viewer_does_not_link_files_named_by_a_tampered_log(
    client: TestClient, fake: respx.MockRouter, tmp_path: Path
) -> None:
    request_id = send(client, big_image_body())["request_id"]
    log = tmp_path / "logs" / "requests.jsonl"
    record = json.loads(log.read_text(encoding="utf-8"))
    record["decisions"][0]["artifacts"] = [
        "originals/../../../logs/requests.jsonl",
        'optimized/"><script>x</script>',
    ]
    log.write_text(json.dumps(record) + "\n", encoding="utf-8")
    html = client.get(f"/_debug/{request_id}").text
    assert "<img" not in html and "<script" not in html
