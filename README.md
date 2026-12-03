# llm-interceptor-proxy

A small server that runs on your computer, between your app and the Anthropic Claude API. Your
app sends the usual `POST /v1/messages` request to it. It tries to reduce the input tokens used
by images, PDFs and (if you ask) web pages, sends the smaller request to Anthropic, and returns
Anthropic's answer unchanged.

**Why:** large attachments cost many input tokens. This project measures how many can be saved,
and checks a set of sample questions to see whether the answers can still be found.

> **Read this before you rely on it**
>
> - It **measures savings and checks sample answers. It does not prove that answer quality is
>   kept.** Changing an attachment can lose information. Check your own files.
> - It is for **local use only**. It has **no login**: anyone who can reach it can spend money
>   with your API key. Do not expose it to a network, and do not deploy it.
> - Logs, debug files and reports **can contain your content**. They stay on your computer until
>   you delete them.
> - **Free token counts also send your content to Anthropic.** Use content you may share.
> - Savings are in **tokens**, not money.

## Contents

- [Quick setup](#quick-setup)
- [Sending requests](#sending-requests)
- [Security and privacy](#security-and-privacy)
- [HTTP interface](#http-interface)
- [What happens to attachments](#what-happens-to-attachments)
- [Settings: optimizer.toml](#settings-optimizertoml)
- [Manual test cheat sheet](#manual-test-cheat-sheet)
- [Benchmark](#benchmark)
- [A full test with your own files](#a-full-test-with-your-own-files)
- [Findings](#findings)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap-mvp-2)
- [License](#license)

## Quick setup

### Supported systems

| System | Status |
|---|---|
| macOS 14 on Apple Silicon | Setup and use have been tried here. |
| Linux: Ubuntu 24.04, x64 and ARM64 | Passed **automated tests only**, on GitHub's test machines. The setup steps below have not been followed by hand. |
| Windows through WSL2 | Expected to work, **untested**. |
| Newer macOS on Apple Silicon; other Linux with glibc 2.28 or newer | Untested. |

The automated tests install the locked dependencies, make the sample files and run `make check`'s
three parts. One test starts the proxy as its own server and sends it a sample PDF, with a local
stand-in for Anthropic. They make no real API calls.

**These cannot run this project** with the current dependency versions (`uv.lock`):

- Intel Macs, and macOS before 14.
- Alpine and other musl-based Linux.
- Linux with glibc older than 2.28, such as Ubuntu 18.04 or CentOS 7.

Windows **without** WSL2 is not supported: these steps and commands do not cover it.

### What you need

Git, [uv](https://docs.astral.sh/uv/) (the project was built with uv 0.13.0), `make` and an
Anthropic API key. You do not need to install Python yourself: uv uses its own copy, in the
version named in `.python-version`.

- **macOS:** `make` is part of Apple's Command Line Tools.
- **Ubuntu, including Ubuntu in WSL2** (these commands are untested):

  ```sh
  sudo apt update
  sudo apt install git make curl
  curl -LsSf https://astral.sh/uv/0.13.0/install.sh | sh
  ```

  The last line downloads and runs uv's installer. Then open a new terminal, and check that
  `uv --version` works. See also [uv's install page](https://docs.astral.sh/uv/getting-started/installation/).

#### Windows: set up WSL2 first (untested)

WSL2 runs Linux inside Windows. It needs Windows 11, or Windows 10 version 2004 (build 19041)
or newer.

1. Open PowerShell as administrator, run `wsl --install`, then restart the computer. This
   installs Ubuntu. If it only shows help text, WSL is already there: run
   `wsl --list --online`, then `wsl --install -d <name>` with an Ubuntu name from that list.
   [Microsoft's guide](https://learn.microsoft.com/en-us/windows/wsl/install) has more.
2. In PowerShell, run `wsl --list --verbose`. Your Ubuntu must show version **2**.
3. Open Ubuntu. Do **everything else** there: install the tools above, then follow the steps
   below. The Ubuntu version you get may not be 24.04, the only one with automated tests.
4. Clone into your Linux home folder (run `cd ~` first), not under `/mnt/c/`. Microsoft
   [advises this](https://learn.microsoft.com/en-us/windows/wsl/filesystems) for speed.

### Steps

1. Get the code, then install the dependencies. Run all later commands in this folder.

   ```sh
   git clone https://github.com/merthelva/llm-interceptor-proxy.git
   cd llm-interceptor-proxy
   uv sync --locked
   ```

2. Create your secrets file, then put your key in it with a text editor:

   ```sh
   cp .env.example .env
   ```

   The line to fill in is `PROXY_ANTHROPIC_KEY`. An environment variable with the same name
   takes priority over the file. Git ignores `.env`. **Never commit or share your key.**

3. Make the sample files and run the checks (no real API calls; allow a few minutes):

   ```sh
   make fixtures
   make check
   ```

4. Start the proxy, and leave it running:

   ```sh
   make dev
   ```

5. In a second terminal, in the same folder, try a **free** request. It counts the tokens
   before and after, and does not ask the model anything:

   ```sh
   uv run python scripts/send.py "What is the invoice total?" \
     --image fixtures/generated/large_photo.jpg --count-only
   ```

   You should see `tokens_before`, `tokens_after`, `saved_pct` and a `debug_url`. Open that
   address in a browser to see what was changed. With WSL2, try it in your Windows browser
   (untested). **Do not make the proxy listen on `0.0.0.0` to get this working:** it has no
   login (see [Security and privacy](#security-and-privacy)).

Run every command from the project folder. The proxy writes `logs/` and `debug/` into the
folder it is started from, and the scripts look for them there.

## Sending requests

In your own app, change only the base URL to `http://127.0.0.1:8000`. The proxy replaces the
API key your app sends with yours, so your app can send any placeholder. It never changes the
model your request asks for.

**Commands marked PAID make a real, billed API call.**

```sh
# Free: counts only
uv run python scripts/send.py "Summarize this." --pdf fixtures/generated/text_only.pdf --count-only

# PAID: one real answer
uv run python scripts/send.py "What is the project codename?" --pdf fixtures/generated/text_only.pdf

# PAID: one real answer through Anthropic's Python library
uv run python scripts/sdk_client.py
```

`uv run python scripts/send.py --help` lists every option, including `--level`, `--pdf-mode`,
`--web`, `--stream`, `--model` and `--max-tokens` (default 4096; thinking counts toward it).
The scripts default to `claude-haiku-5-5`.

### From JavaScript (PAID)

**This example has not been run against the proxy.** Only its syntax has been checked.

In a temporary folder outside this project, run `npm i @anthropic-ai/sdk`, save this as
`hello.mjs`, and run `node hello.mjs` while the proxy is running:

```js
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: "http://127.0.0.1:8000",
  apiKey: "dummy", // the proxy uses its own key
  maxRetries: 0, // never repeat a paid call by itself
});

const reply = await client.messages.create({
  model: "claude-haiku-5-5",
  max_tokens: 4096,
  messages: [{ role: "user", content: "Say hello in one word." }],
});

// A reply can start with a block that is not text, so pick the text blocks.
console.log(reply.content.filter((b) => b.type === "text").map((b) => b.text).join(""));
```

## Security and privacy

- **No login.** Every program that can reach the port can use your key. This includes other
  programs on your computer.
- `make dev` listens on `127.0.0.1` only. Keep it that way. Every route also requires a local
  `Host` name, and `POST /v1/messages` requires `Content-Type: application/json`. These block
  some attacks from web pages in your browser. **They are not a login**: a program can send any
  `Host` it likes.
- `logs/requests.jsonl` has one line per accepted request: counts, decisions, reasons and tags.
  Reasons and addresses can reveal something about your content.
- `debug/<request-id>/` holds **originals and optimized content**. Turn it off with
  `debug_artifacts = false`. Nothing deletes old logs, debug files or reports for you.
- `reports/` can hold questions, expected answers and model replies.
- Git ignores `.env` and copies whose names start with `.env` (except `.env.example`). It
  ignores folders named `logs/`, `debug/`, `reports/`, `screenshots/` and `my_cases/` at any
  depth (the app's own `debug/` source folder stays visible), and `fixtures/generated/`. It does
  **not** ignore other files, such as your own documents outside these folders.
- A benchmark case file from someone else decides which files are sent to Anthropic, **even in
  the free count mode**. Read it before you run it.
- Changing `upstream_base_url` sends your key and your content to that address.
- In web mode, downloaded pages are untrusted. The proxy only connects to public addresses and
  does not use cookies or your system proxy. Wrapping the page text does **not** stop a page
  from containing misleading instructions to the model.

## HTTP interface

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | `{"status":"ok","version":"0.1.0"}` |
| POST | `/v1/messages` | Optimize, count, and forward to Anthropic |
| GET | `/_debug` | List of requests |
| GET | `/_debug/{request_id}` | Details of one request |
| GET | `/_debug/files/{request_id}/{path}` | One saved debug file |

Every other path or method returns 404.

### Request headers

All are optional. Their names ignore capitals, and the proxy removes them before forwarding.

| Header | Values | Effect |
|---|---|---|
| `X-Optimize-Level` | `off`, `balanced`, `aggressive` | Default: `balanced`. `off` forwards your content unchanged (still counted and logged). |
| `X-PDF-Mode` | `passthrough`, `hybrid`, `text-only` | Overrides the level's PDF mode. |
| `X-PDF-Complex-Strategy` | `image-only`, `image+text` | How complex PDF pages are sent. |
| `X-PDF-Force-Image-Pages` | such as `3,7-9` | In `hybrid`, send these pages as pictures. Applies to every PDF in the request. |
| `X-Optimize-Web` | `true`, `false` | Download links in your last message. Default: `false`. |
| `X-Proxy-Count-Only` | `true`, `false` | **Free:** process and count, but do not ask the model. |
| `X-Proxy-Count-Simple` | `true`, `false` | Also count each web page as plain whole-page Markdown. Only with count-only. |
| `X-Proxy-Tag` | up to 64 characters | A label stored in the log. |

An invalid value returns HTTP 400 and names the header.

### Responses

Accepted `/v1/messages` requests get these headers: `X-Proxy-Request-Id`,
`X-Proxy-Tokens-Before`, `X-Proxy-Tokens-After`, `X-Proxy-Saved-Pct` and `X-Proxy-Debug-Url`.
A value that is not available is `unknown`. Requests rejected for a bad header or body get
none of these.

A count-only request returns JSON with `proxy_count_only`, `request_id`, `tokens_before`,
`tokens_after`, `tokens_before_estimated`, `saved_tokens`, `saved_pct` and `debug_url`. If the
"before" count fails, the number shown is a rough estimate, marked as such, and no saving is
calculated. With `X-Proxy-Count-Simple` it also returns `tokens_simple` and
`tokens_simple_note`.

Streaming (`"stream": true`) is passed through as it arrives. Anthropic's error replies are
passed through, as are the `retry-after` and `x-should-retry` headers. If Anthropic cannot be
reached, the proxy returns 502.

In the request log, `actual_input_tokens` is the whole input that a paid reply reports,
including tokens written to or read from a prompt cache. Those two are also logged as
`cache_creation_input_tokens` and `cache_read_input_tokens` (empty if not reported). Cache
writes are also split into `cache_creation_5m_input_tokens` and
`cache_creation_1h_input_tokens`, by how long the cache lasts. The split is empty if the reply
gives none, or one that does not add up to the cache writes. These kinds of input have
different prices, so the total alone does not show the cost. The free
`tokens_before` and `tokens_after` counts ignore caching.

`stop_reason` is why a paid reply stopped, such as `end_turn`, `max_tokens` or `refusal`. A
refusal arrives with HTTP 200, so check this field as well as `upstream_status`. It is empty
if there was no reply, it gave no reason, or its stream ended before one arrived.

`server_tool_use` is how often tools that run at Anthropic ran, copied from the reply, such as
`{"web_fetch_requests": 1}`. These are counts of tool runs, not tokens: Anthropic bills a
fetched page as normal input, so it is already in the input numbers above. It is empty if
there was no reply or the reply reported no usable count.

`cache_warning` is empty, or says that the proxy's own changes may have cost the request its
earlier prompt cache. See [PDFs](#pdfs) for what it checks and how it can be wrong.

`cache_advice` is empty, or says that the same large content came back often enough that a
cache write may have repaid itself. See [Caching advice](#caching-advice).

## What happens to attachments

Only attachments sent as **base64 data** are optimized, including those inside tool results.
Images and PDFs given by URL or file id are left alone. If an optimizer fails, the request
still goes ahead; where there is an original, it is kept, and the reason is recorded.

| | `balanced` | `aggressive` |
|---|---|---|
| Image: longest side / image tokens | up to 1568 / 1568 | up to 1024 / 1024 |
| PDF complex page | picture **and** text | picture only |
| Web page text, about | 20,000 tokens | 8,000 tokens |
| Web pictures per page | up to 2 | none |

These are defaults; see [Settings](#settings-optimizertoml).

### Images

Plain borders are cropped, large images are shrunk and metadata is removed. The original is
kept if that gains nothing. Images are also left alone when the request uses computer-use or
browser tools, or asks for an error on oversized images.

### PDFs

In `hybrid` mode each page is classed, then sent as text, text with cut-out figures, or a
picture of the page. Repeated headers and footers and blank pages are removed. There is no OCR:
a scanned page is sent as a picture.

`text-only` mode sends no pictures. **It drops content:** a scanned page becomes a short note,
and figures are marked as omitted.

**The whole original PDF is kept** when:

- it is encrypted, has no pages or too many pages, or cannot be processed;
- any page has an annotation other than a link or pop-up (such as a form field or note),
  because its text could be lost;
- the **row-order check** finds a row split apart (below);
- the new pictures would break the API's image limits;
- the estimate shows no saving; or
- processing takes too long.

**A later image can change an earlier PDF.** The decision is made again on every request. If
new pictures would take a request past 20 images, the PDF is kept whole when another image has
a side over 3000 px or cannot be measured (such as one given by URL). So an image added later
in a conversation can change how an earlier PDF is sent. A prompt cache then cannot be reused
from that point on.

**Extra blocks can cause a cache miss.** The proxy turns one PDF block into several: text, and
a block for each picture. From a cache marker, Anthropic checks at most 20 positions, counting
the marker's own block, for something an earlier request cached. The new blocks can push that
earlier entry out of reach, so it is written again instead of read. In one test with
`claude-haiku-5-5`, a generated 12-page PDF became 25 blocks, and a request with one marker at
its end did not read the earlier cache, although it could still be read. In a matching request,
a second marker where the earlier cached text ended got it read again. With a 5-page PDF
(11 blocks) it was read. The exact limit was not tested. If you use caching, keep a marker
where the earlier cached content ends (Anthropic allows four markers). The proxy never adds
markers.

**The cache warning.** The proxy cannot see what was cached earlier. It looks at the places
where an earlier request most likely ended a cache entry: the end of the tools, the end of the
system prompt, and the end of each earlier user message. If your markers could reach the latest
of these in the request as you sent it, but cannot in the one the proxy sends, it records
`cache_warning` in the log and on the debug page. Its level is `all` (no earlier point is in
reach) or `recent` (the latest is lost, an older one is still in reach). It also works in
count-only mode, and it never changes the request. **It says "may", and it can be wrong:**

- **False alarms:** a first request with a system prompt and a large PDF can warn before
  anything was cached. `recent` can warn about a point that was never cached.
- **Misses:** an earlier entry that your app cached at a place not listed above, such as the
  middle of a message, is not checked. Blocks inside a tool result are not counted separately,
  because Anthropic does not say how they count, so a PDF in a tool result could cause a miss
  that is not warned about.
- An empty `cache_warning` does **not** promise a cache hit.

On pages sent as text only, pictures under 2% of the page and drawings made of fewer than 200
shapes are **not sent**.

#### Caching advice

`cache_advice` (log and debug page) says when content that keeps coming back would have repaid
a prompt-cache write. The proxy never adds a cache marker: it only advises.

- **How it recognises repeats:** a keyed hash of everything before each place where a cache
  entry could end (tools, system prompt, each earlier message, and the last message without its
  final block, which is the new question). Only hashes and times are kept, in memory, with a
  random key per run, so nothing survives a restart. The log shows 8 characters of one hash.
- **The rule:** with gaps over 5 minutes a 5m cache is never read, so it only costs 1.25 times
  the input price on every use. A 1h cache costs 2 times once, then about 0.05 to 0.1 times per
  read, so it wins from the third use. With gaps of 4 minutes or less a 5m cache wins from the
  second. Gaps over 55 minutes give no advice. Content under about 1,024 tokens gets none.
- **Prices** are in `cache_advice.py`, dated 2026-12-02, from Anthropic's pricing page: Sonnet
  5.5, and Haiku 5.5 (higher prices over 100,000 input tokens). Other models get the advice
  without dollar figures.
- **Only answered requests count.** Count-only requests and requests that got an error are not
  sightings, because nothing was cached by them.
- **It says "may", and it can be wrong:**
  - **Size is rough.** The real count is for the whole request, shared out by the length of what
    was sent. Images count more by length than by tokens.
  - **False alarms:** the third use may never come, which costs one extra write. Parallel
    requests can both write.
  - **Misses:** the first use cannot be predicted, and a restart forgets everything.
  - Reuse near 60 minutes is unproven, hence the margins of 4 and 55 minutes.
  - Whether a refused reply is billed, or writes a cache entry, is unproven.
- **Checked once with paid calls (December 2026, Haiku 5.5, about $0.003).** A generated English
  text block of 5,337 tokens was sent three times without a cache marker, 6 minutes apart: the
  advice stayed silent the first time and spoke the second and third times. The same kind of
  block, sent three times with a 1h marker, wrote the cache once and read it 6 and 12 minutes
  later, and the advice stayed silent. The saving the advice predicted for three uses was
  $0.000423, and the real saving from the usage figures was $0.000419. The advice's size
  estimate was 5,290 tokens against 5,325 really cached (-0.7%).
  **This proves little:** one run, text only, and the block was 99.5% of the request, so a size
  estimate shared out by length could hardly miss. PDFs and images, Sonnet 5.5, reuse near 60
  minutes and refusals have not been tested.

#### The row-order check

The text extractor can write one column of a table in full and then the next, which separates
every label from its value. All the words are still there, so a check that counts them misses
it. For pages whose text would be sent, the proxy compares the rows as drawn with the text. A
row passes if one line keeps its parts in order, or if a line ends with one part and the whole
next line is the next. Otherwise the whole PDF is kept.

It is a **warning sign, not a repair**:

- **False alarms** (the text was fine, but the PDF is kept): found on generated pages with a
  label above its value, address blocks, side-by-side lists, bulleted or numbered lists and
  sidebars.
- **Misses** (a problem it does not see): a vertically centred value beside several lines, parts
  that are 5 points out of level, and tables in the header or footer area. A second copy of the
  same words elsewhere on a page can also hide a split.
- Its effect on model answers has not been tested. On a small private set of 7 real PDFs it
  flagged nothing, so it has shown no catch on real files.

### Web pages

With `X-Optimize-Web: true`, the proxy downloads up to 3 links found in your **last** message,
extracts the main text, and adds it to that message. A link to a PDF goes through the PDF steps.
Long text is cut and marked. In `balanced`, up to 2 pictures per page are added; very small
ones are skipped. A page that cannot be fetched adds nothing, with a recorded reason. Only
common web character sets are used; a page that names another one is read as UTF-8, so some of
its characters may come out wrong. The
server-side `web_fetch` tool is not affected: it runs at Anthropic.

**Follow-up questions keep the page.** Your app sends the whole conversation every time, but
the page was only added to the copy the proxy sent. So on every request the proxy also looks
for links in your **earlier** messages, and puts each page back into the message where its
link was, exactly as it was sent the first time. The model then sees the same conversation on
every turn, and a prompt cache over it can still be read. To do that, the proxy keeps what it
added in `cache/web/`, for an hour after its last use (`page_memory_s`). A page not kept, for
example after an hour without use, is downloaded again, and may have changed. At most 5 pages
from earlier messages are added, newest first (`max_earlier_pages`); older ones are left out
and logged. A link you repeat in your new message is not added a second time. Each page added
again costs its input tokens again on every turn, as with Anthropic's own `web_fetch` tool.
Links in the system prompt, in Claude's replies and in tool results are never fetched.

**The proxy does not read `robots.txt`.** That file asks automated crawlers to stay away from
parts of a site. The proxy is not a crawler: it downloads only the pages you link to, one
request per page, says who it is (`llm-interceptor-proxy/0.1`), and keeps a page for an hour
instead of downloading it again for each turn. Obeying `robots.txt` would lose pages such as
Wikipedia's permanent links, which Anthropic's `web_fetch` tool could not fetch.

### Compared with Anthropic's `web_fetch` tool

A paid check on 2026-12-03, with **Claude Haiku 5.5 only** (effort `low`, prices of
2026-12-02), asked the same short-answer question about one page in four ways:

- **A**: through the proxy, with `X-Optimize-Web: true`;
- **B**: with the tool `web_fetch_20260318`, dynamic filtering off
  (`allowed_callers: ["direct"]`);
- **C**: with the same tool, dynamic filtering on (the default).
- A **control** asked without any page. It never gave the right answer, so each question
  really needed its page. A first docs question was replaced, because the model knew it.

Both tool arms used `use_cache: false` and `max_content_tokens: 20000`, the proxy's page limit
in `balanced`. Every answer was checked against a fact copied from the page, and the proxy's
log was checked against Anthropic's usage after every request.

| Page | A input tokens | B input tokens | C input tokens |
|---|---|---|---|
| Article (Wikipedia, Kinver) | **6,797** | 12,539 | 11,211 |
| Docs (Python 3.13 `tarfile`) | 16,184 | 29,994 | **14,919** |
| Table (Wikipedia, tallest buildings in Hamburg) | **9,228** | 10,982 | 10,800 |
| Images (Wikipedia, Hastings Pier, answer in a caption) | **8,791** | 13,685 | 13,262 |
| Turkish (tr.wikipedia, 2 pages) | 10,379 / 12,419 | could not fetch | could not fetch |

What it showed:

- **All three ways answered every question correctly** when the page was fetched.
- **The proxy sent the fewest input tokens on 3 of 4 pages.** The tool itself costs about
  6,100 input tokens: that is what one request cost when every fetch failed. So on a short
  page, most of the gap is that fixed cost, not better text extraction.
- **Dynamic filtering beat the proxy on the long docs page** (14,919 against 16,184), and
  roughly halved B there. On the other pages it saved little.
- **The tool could not fetch some pages the proxy could.** It reported `url_not_accessible`
  for Wikipedia permanent links (`/w/index.php?...&oldid=`, which Wikipedia's `robots.txt`
  closes to automated fetchers) and for every tr.wikipedia page tried, with and without
  Turkish letters in the link. The proxy does not read `robots.txt`.
- **The proxy was slower**: 3.1 to 6.7 s, against 1.3 to 2.0 s for B and 3.7 to 4.7 s for C.
  It downloads and extracts the page itself, and counts tokens, before it sends.
- In money the gap is small: each question cost $0.0007 to $0.0031.

A follow-up on the article ("In what year was Kinver Brewery established?"), measured
**before** the proxy added pages from earlier messages again (see Web pages above). The first
row is what that change fixes (see the check after the table):

| Follow-up | Input tokens | Right answer? |
|---|---|---|
| Proxy, link not repeated | 119 | No: no page was added, and the model guessed |
| Proxy, link repeated | 6,866 | Yes (the page was downloaded again) |
| Tool, filtering off | 11,266 | Yes (the page was still in the conversation) |
| Tool, filtering on | 26,295 | Yes, but it fetched the page again |

A paid check after that change (Haiku 5.5, the same article, automatic 1-hour cache):
turn 1 wrote 6,782 tokens to the cache; the follow-up without the link got the page back
(`reused`), **read all 6,782 tokens from the cache** and answered correctly, for $0.00008
instead of about $0.00068 at the normal input price. A control without earlier pages read
nothing from the cache. That control also answered the brewery year correctly without the
page, while an earlier run without it had guessed wrong, so this question does not show that
the answer needed the page; the cache result does not depend on it.

**What this does not prove:** it is one run on six pages, so it is an example, not a
statistic. Sonnet was not tested. Neither way can read pages that need JavaScript, and what a
picture shows was not tested: the image answer was also in the caption text. Costs are
calculated from usage, not taken from the bill. The reason the Turkish pages failed is not
known. Anthropic's fetch cache was switched off.

## Settings: optimizer.toml

**Restart the proxy after changing this file.** Priority: request header, then this file, then
built-in defaults. A misspelled setting stops the proxy from starting.

| Section and setting | Meaning |
|---|---|
| `[general] default_level` | Level when no header is sent |
| `[general] count_tokens` | Count before and after. With `false` there are no counts, and the benchmark cannot measure. |
| `[general] debug_artifacts` | Save debug files |
| `[general] upstream_base_url` | Where requests go. See [Security](#security-and-privacy). |
| `[general] default_anthropic_version` | API version used when your app sends none |
| `[levels.<level>.image]` `max_long_edge`, `max_tokens` | Largest side in pixels, and image tokens |
| `[levels.<level>.image]` `jpeg_quality`, `crop_borders` | Picture quality; crop plain borders |
| `[levels.<level>.pdf]` `mode`, `complex_page_strategy` | Same values as the headers |
| `[levels.<level>.web]` `max_urls`, `max_page_tokens`, `max_images`, `max_earlier_pages` | Links per message; text kept per page; pictures per page; pages from earlier messages added again (0: none) |
| `[pdf] force_image_pages` | Page numbers always sent as pictures |
| `[pdf] table_validation`, `table_max_none_ratio`, `table_max_empty_ratio` | Whether tables are checked, and how many missing or empty cells make a page complex |
| `[pdf] table_search_max_grid` | Skip table search on pages with very many lines (treated as complex) |
| `[pdf] time_limit_s` | Processing time per PDF |
| `[pdf] min_text_coverage` | A page is complex if the extracted text keeps less than this share of letters and digits |
| `[pdf] two_column_detection` | Treat pages that look two-column as complex |
| `[pdf] row_order_check` | Keep the original if page text splits a row apart |
| `[pdf] vector_object_threshold` | Drawn shapes that make a page complex |
| `[pdf] figure_min_area_ratio`, `max_figures_per_page`, `figure_render_dpi` | Which pictures count as figures; how many make a page complex; sharpness of cut-outs |
| `[pdf] header_footer_zone`, `header_footer_min_page_ratio` | Size of the top and bottom areas; how often a line must repeat to be removed |
| `[pdf] blank_max_alnum` | A page with fewer letters and digits, and no real content, is blank |
| `[web] fetch_timeout_s`, `max_fetch_bytes` | Limits for each download |
| `[web] time_limit_s`, `memory_limit_mb` | Limits for reading one downloaded page |
| `[web] page_memory_s` | Seconds a page added to a message is kept for follow-ups, after its last use (0: off) |

PDFs and web pages are processed in separate processes, at most 2 at a time. PDF processing has
a time limit but **no memory limit**.

## Manual test cheat sheet

Start the proxy with `make dev`. All of these are **free** unless marked.

| Check | Command | Expected |
|---|---|---|
| Proxy is up | `curl -s http://127.0.0.1:8000/health` | `"status":"ok"` |
| Image | `uv run python scripts/send.py "q" --image fixtures/generated/screenshot_borders.png --count-only` | A saving |
| Text PDF | `uv run python scripts/send.py "q" --pdf fixtures/generated/text_only.pdf --count-only` | A saving |
| Row-order check | `uv run python scripts/send.py "q" --pdf fixtures/generated/mixed.pdf --count-only` | 0% saved; the debug page names page 4 |
| Web page | `uv run python scripts/send.py "Summarize https://docs.python.org/3/tutorial/introduction.html" --web --count-only` | A web section on the debug page |
| Bad header | `uv run python scripts/send.py "q" --level off --pdf-mode wrong --count-only` | HTTP 400 naming `X-PDF-Mode` |
| Does PDF metadata cost tokens? | `uv run python scripts/metadata_experiment.py fixtures/generated/text_only.pdf` | Three counts and a verdict (reads your key) |
| Streaming (**PAID**) | `uv run python scripts/send.py "Count from 1 to 30, one per line." --level off --stream` | Text arrives in pieces |

For the code itself: `make check` runs lint, type checks and tests, with fake API replies.

## Benchmark

The benchmark runs each case at `off`, `balanced` and `aggressive`. Start the proxy first, and
run it from the project folder. **Both modes send the content to Anthropic.**

```sh
make fixtures
uv run python scripts/benchmark.py     # count mode: FREE
make report                            # HTML report from the newest result in reports/
```

**Full mode is PAID.** It asks the model each question, checks the answer against the accepted
answers, and asks a second model call ("the judge") whether a file answer at `balanced` or
`aggressive` means the same as the answer at `off`.

```sh
uv run python scripts/benchmark.py --mode full
```

- It prints the **largest number of paid calls** and waits for you to type `y`. Run it in a
  normal terminal. Check the number before agreeing. With all built-in cases the most is 51
  (33 answers and 18 judge calls). Each call allows up to 4096 output tokens.
- It makes a free count before each paid question, and skips the question if that fails. It
  never retries a paid call.
- Useful options: `--cases text_only,scanned`, `--levels off,balanced`, `--model`,
  `--judge-model`, `--skip-judge`. Do not use `--yes` unless you already know the call count.
- If a run stops, check your Anthropic usage page when the message asks you to. A timed-out
  call may still be billed.

**How an answer is judged:** the **whole** answer must equal the expected answer or one of the
accepted forms. Commas, spaces, most capitals, some Markdown marks and one final period are
ignored. So a correct answer with extra words does **not** match. Decide your accepted forms
**before** a paid run, and do not change them after seeing the replies.

For a web case, a right answer also passes only if its **supporting text was actually sent**:
otherwise the model may have answered from memory. Web answers are not judged. A judge failure
is shown as `?`, never as a pass.

## A full test with your own files

Keep your cases in `my_cases/`, which Git ignores. `--manifest` uses **only** the cases in the
file you name. Do not add private cases to `scripts/make_fixtures.py` or
`fixtures/manifest.toml`: Git tracks both, and `make fixtures` overwrites the second.

### 1. Add files and cases

```sh
mkdir -p my_cases
```

Copy a PDF and an image into it. Then create `my_cases/cases.toml`:

```toml
[[case]]
id = "my_pdf"
kind = "pdf"
path = "my_cases/report.pdf"
question = "What is the total on page 2? Answer with only the value, nothing else."
expected = "1,250"
accept = ["1,250 EUR", "EUR 1,250"]

[[case]]
id = "my_image"
kind = "image"
path = "my_cases/photo.png"
question = "What is the order number? Answer with only the value, nothing else."
expected = "A-1001"

[[case]]
id = "my_page"
kind = "web"
url = "https://docs.python.org/3/tutorial/introduction.html"
question = "In this page's example where rgba = rgb, what string is appended to rgba? Answer with only the value, nothing else."
expected = "Alph"
accept = ['"Alph"']
evidence = 'rgba.append("Alph")'
```

Replace the file names, questions and answers with yours.

- `id`: English letters, numbers, `_` and `-` only, each used once.
- `path`: read from the project folder. Images can be JPEG, PNG, GIF or WebP. The file must be
  **inside the project folder**, also after following links, and its first bytes must match a
  PDF, or the image type its name says. Otherwise the run stops before anything is sent. These
  checks do not stop a case from naming another real PDF or image inside the project.
- `expected`: needed for full mode. `accept` is optional.
- `evidence`: needed for web cases in full mode. It must hold the fact, and must not simply be
  repeated from your question. Capitals and spacing are ignored when it is searched for.
- A PDF should not be password-protected. A PDF with form fields or notes is kept whole.
- **Turkish `İ`:** all-capital text with `İ` and normal Turkish capitalization do not match.
  Put the normal spelling in `accept` too.
- Pick questions with one short answer. Avoid common knowledge for web cases.

### 2. Run it free first

```sh
uv run python scripts/benchmark.py --manifest my_cases/cases.toml
make report
```

Check for `0 failed`. Open the request links in the report to see what would be sent.

### 3. Check each web case's supporting text

On the debug page of the web case at `balanced`, open `optimized_request.json` from the
**Files** list. Find the text block that starts with `<fetched_page`, and check that your
`evidence` is in it. In that file, quotes appear as `\"` and line breaks as `\n`. Repeat for
`aggressive`, which keeps less text. If the text was cut, a right answer at that level will not
pass. That result is useful: it shows a loss.

Do not rely on the "extracted Markdown" view for this. A live page can also change between
runs.

### 4. Run the paid check (PAID)

```sh
uv run python scripts/benchmark.py --manifest my_cases/cases.toml --mode full
```

Read the call count before typing `y`. The three cases above need at most **12** calls: 8
answers (web pages are not asked at `off`) and 4 judge calls. Then run `make report`.

## Findings

> **These results measure savings and check sample answers on a few generated files and three
> web pages. They do not prove that quality is kept on your content.**

There are two sets of numbers, from different versions of the code.

| | Current savings | Answer quality |
|---|---|---|
| Run | free count run, 2026-11-30 | paid full run, 2026-11-30 |
| Code | `952dcfa` (added the row-order check) | `0d499b0` (before it) |
| Model | `claude-haiku-5-5` counts | `claude-haiku-5-5` answers and judge |
| Rows | 36, 0 failed | 36, 0 failed, 51 paid calls |

**How they connect:** the saved requests of both runs were compared for the 33 requests that
send content (web pages are not fetched at `off`). 29 were identical. The other 4 (`mixed.pdf`
at `balanced` and `aggressive`) now send exactly what the older run sent at `off`, where both of
that file's questions were answered correctly. So the compared current requests contain nothing
the paid run did not send. This is **not** a new quality run: model replies can differ between
runs. Raw result files are not included in this repository.

### Current savings: files

Token counts for one question with one attached file. `mixed.pdf` and `complex_table.pdf` each
have two questions; one row per file is shown (the first question).

| File | Before | `balanced` | `aggressive` | Note |
|---|---:|---:|---:|---|
| large_photo.jpg | 4,741 | 1,573 (66.8%) | 962 (79.7%) | shrunk |
| screenshot_borders.png | 4,739 | 1,575 (66.8%) | 738 (84.4%) | cropped, shrunk |
| text_only.pdf | 27,533 | 8,526 (69.0%) | 8,526 (69.0%) | text only pages |
| mixed.pdf | 10,693 | 10,693 (0.0%) | 10,693 (0.0%) | kept: row-order check, page 4 |
| two_column.pdf | 7,602 | 7,602 (0.0%) | 4,658 (38.7%) | `balanced` kept: row-order check |
| complex_table.pdf | 2,012 | 2,012 (0.0%) | 1,595 (20.7%) | `balanced` kept: no estimated saving |
| scanned.pdf | 3,202 | 3,123 (2.5%) | 3,123 (2.5%) | pages sent as pictures |
| **Total, 7 files** | **60,522** | **35,104 (42.0%)** | **30,295 (49.9%)** | |

**One file drives much of the total:** `text_only.pdf` is about 75% of all tokens saved at
`balanced` and 63% at `aggressive`. Your result will depend on your files.

The row-order check lowered the file totals from 54.1% to 42.0% (`balanced`) and from 62.1% to
49.9% (`aggressive`), because `mixed.pdf` is now sent as it came in.

### Current savings: web pages

**Compare with simple Markdown** (the whole page turned into plain Markdown). That is a fairer
starting point than raw HTML.

| Page | Simple Markdown | `balanced` sent | `aggressive` sent |
|---|---:|---:|---:|
| Wikipedia: Python | 111,179 | 32,020 (71.2% less) | 11,385 (89.8% less; **48,313 characters cut**) |
| Python docs tutorial | 8,976 | 7,636 (14.9% less) | 6,772 (24.6% less) |
| MDN: `<img>` | 30,864 | 9,115 (70.5% less) | 9,115 (70.5% less) |
| **Total** | **151,019** | **48,771 (67.7% less)** | **27,272 (81.9% less)** |

Cut text counts as "saved", although it is lost content. Against **raw HTML** the totals are
92.2% and 95.6% less. **Those figures overstate the gain**, since few apps would send raw HTML.
Live pages change, so your counts can differ.

### Answer quality: the older paid run

Each row is one run of one question per case.

- **Files:** all 9 questions matched at all 3 levels, and the judge agreed on all 18
  comparisons. All 7 files passed. The savings on those files at that time were 54.1%
  (`balanced`) and 62.1% (`aggressive`); the current code saves less, as shown above.
- **Web, `balanced`: 2 of 3 pages passed.** On those two: 67.0% less than simple Markdown
  (92.5% less than raw HTML).
- **Web, `aggressive`: 1 of 3 pages passed.** On that one: 24.6% less than simple Markdown
  (76.2% less than raw HTML).

| Web page | `balanced` | `aggressive` |
|---|---|---|
| Wikipedia: Python | passed | **not passed:** correct answer, but its supporting text had been cut, so it was likely from memory |
| Python docs tutorial | passed | passed |
| MDN: `<img>` | **not passed:** right value with extra words | **not passed:** right value with extra words |

**Limits of this run:** generated, clean files; one or two questions per file; three public
pages whose facts a model may know from training. No cut-off, refused, judge-disagrees or
judge-error reply happened, so those paths are only tested with fake replies. Results say
nothing about other models, including Claude Sonnet.

### Does PDF metadata cost tokens?

For one generated file (`text_only.pdf`), counted with `claude-haiku-5-5`, the original
(19,280 bytes), a copy with metadata removed (18,756 bytes) and a copy with enlarged metadata
(269,146 bytes) **all counted 27,518 input tokens**. Verdict: in this test, the enlarged
metadata was not counted as tokens; it only added bytes.

**All the limits of this verdict:** one file, one model, one run. Only the Title, Subject and
Keywords fields were enlarged. XMP metadata, `/PieceInfo` and metadata inside nested objects
were not tested. Only the counting endpoint was used, not the billed usage of a real message.
There was no check in the same run that the count changes when page content changes.

## Limitations

- **Quality is not proven.** See the warning at the top.
- Changing a PDF or image can lose layout, small figures, drawings or visual detail.
- The two-column detector raises false alarms on many tables and lists. Those pages are sent as
  pictures, with or without text, or the original is kept. The row-order check has its own
  false alarms and misses.
- Little testing on real-world PDFs and web pages. XFA forms, wide-colour images, real
  computer-use requests, links to live PDFs and behaviour under low memory are untested.
- Streaming together with counting, logging and web mode has only been tested with fake
  replies.
- PDF processing has no memory limit. A server that is killed abruptly may leave a processing
  job running.
- Web requests have no overall time limit (one page can take about 4 minutes), and web mode does
  not work where a system proxy is required.
- Web page text can contain misleading instructions.
- There is no check of the API's total request size.
- Setup and real use have only been tried on macOS 14 on Apple Silicon. Linux has automated
  tests only, and WSL2 is untested (see [Supported systems](#supported-systems)).

## Troubleshooting

| Problem | What to do |
|---|---|
| `PROXY_ANTHROPIC_KEY missing in .env` | Add the key to `.env` in the project folder, then start the proxy from that folder. The old name `ANTHROPIC_API_KEY` is not used. |
| `No proxy at ...` from the benchmark | Start `make dev` in another terminal. |
| `no matching line in logs/requests.jsonl` | Run the benchmark from the same folder as the proxy. |
| `Missing files ... make fixtures` | Run `make fixtures`. |
| A free count failed with a connection timeout | The connection to Anthropic did not open within 10 s. Run the free count again. |
| Nothing was saved on a PDF | Open its debug page and read the reason. |

## Roadmap (MVP-2)

This project works with the **Anthropic API only**. Support for other providers is not planned.

Built: advice on prompt caching for large, stable blocks (see [Caching advice](#caching-advice)
and `cache_warning` under [PDFs](#pdfs)), and a paid comparison with Anthropic's server-side
`web_fetch` tool (see [Compared with Anthropic's `web_fetch` tool](#compared-with-anthropics-web_fetch-tool)).
Not built:

1. Optional local OCR (Tesseract) for scanned pages, only if a trial on real scans shows it is
   worth it.

Also possible later: running in Docker, and sending only the annotated pages of a PDF as
pictures instead of keeping the whole file. Neither is designed or approved.

## License

[MIT](LICENSE)
