# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Vision GGUFs answered with another model's chat format, and Qwen3.8 with
  empty replies.** In llama-cpp-python (`--backend llama-cpp`, or with no
  llama-server installed) a model with a projector beside it got a
  per-family handler whose fixed template replaced the model's on every
  request, text ones too: Qwen3.8 (`qwen35`, unknown, so LLaVA 1.5's) returned
  0 tokens after a tool result 6 times out of 6; SmolVLM answered "1." to
  "What is the capital of France?". A GGUF with its own template now keeps
  it, with its tools and images, as llama-server does: Qwen3.8 called the
  next tool 3 times out of 3 and named a red image; SmolVLM answered "Paris."
  and named a red, a blue and a green image (it named none with the
  question before the image: images now go first, as Ollama puts them). A
  projector this llama-cpp-python cannot load leaves the model text-only
  with a warning, instead of failing every request.
- **The desktop apps did not use llama-server.** `serve --tray` (what HFL.app
  and the Start-menu shortcut run) started the server before choosing the
  backend: GGUF models went through llama-cpp-python one request at a time,
  re-reading the whole prompt each time, and `--backend`, `--parallel` and
  `--ctx` were ignored. It chooses as `serve` does now (Qwen3.8 through the
  tray: llama-server, 4 slots, a repeated 832-token prompt read in 0.1 s
  instead of 4.9 s).
- **HFL.app crashed at start, once in about ten.** The menu-bar icon was set
  from worker threads (HFL's status update, and pystray's own setup making
  it visible), and AppKit, laying out the new menu-bar item on the main
  thread, aborted ("!view->_hasCachedVisibleRect"; 1 of 10 opens from
  Finder). Both go through the main thread now: 0 of 60.
- **Images a model cannot see are refused, not dropped.** Transformers, MLX
  and vLLM dropped them and the model answered about an image it never saw;
  llama.cpp without a projector failed with a bare 500, llama-server's clear
  message was lost in one. Every chat route now answers 400 ("This model
  cannot see images...") before any stream starts.
- **`/api/generate` ignored `images`**: Qwen3.8 called a red image "green"
  (through `/api/chat`: "Red"). They go through the chat template as one user
  turn, as Ollama does (not with `raw`: a 400 says why).
- **`/v1/responses` dropped `input_image` parts.** They reach the model now;
  `input_file` and `input_audio` parts are refused instead of dropped. The
  WebSocket chat refuses non-text content, which reached the model as a
  Python list.
- **Conversations a chat template refuses.** Two user messages in a row (an
  app adding context as a message) or a greeting from the assistant first:
  Mistral's and Gemma 3's templates raise on both, and MLX then swapped the
  model's format for an invented "user: … assistant:" with only a DEBUG line.
  SmolVLM's template draws no text from a plain-string message: the model
  answered a question it never got. Every engine now fits the messages to
  the template (turns joined, an empty user turn first, typed text parts),
  found by rendering it, as llama.cpp does; a template that still refuses is
  a warning.
- **vLLM prompted every model but Llama in ChatML**: its format was picked by
  the model's path. It uses the model's own chat template now, with the
  reasoning switch; the fixed formats remain for a model without one.
- **Transformers failed every chat on a model with no chat template** (a
  ValueError, a 500), and handed tools to templates that never show them:
  it falls back to its generic format with a warning, and writes such tools
  in, as the other engines do; and it folds the system message in for a
  template that takes none.
- A reply of no tokens to a real prompt is a warning in the log ("generated
  nothing"): Qwen3.8's 17 empty replies were INFO lines among many.
- **Without jinja2** (`pip install hfl` with llama-server, the Homebrew
  formula) HFL could not read a model's template: a model that reasons by
  default had its reasoning dropped, and a reply cut short came back
  completely empty (Qwen3.8, 20 tokens: nothing, where with jinja2 the
  reasoning came back); two user turns on a template that refuses them were
  a 400 from llama-server. llama-server now renders those probes itself
  (`/apply-template`, `/props`): the reasoning comes back and the turns are
  fitted, with no template of a downloaded model run in HFL's process and
  no new dependency. `/api/show` gives a loaded model's reasoning controls
  the same way.
- Unloading a vLLM model logged an ERROR traceback ("Event loop is closed")
  and "Task was destroyed but it is pending!" every time: the loop was
  stopped under a running engine. The engine is shut down first now and its
  tasks are cancelled before the loop stops. The GPU was freed all the same
  (measured on an L4).
- **A conversation was read again from its first token every turn** when the
  client sent its tools with the keys in another order each time, as a Swift
  app does (Swift's JSONEncoder wrote one dictionary in 3 orders in 50
  encodings). Qwen3.8's template, like most, puts the tools first, so
  llama-server found no slot sharing the prompt and re-read all of it:
  20-38 s per turn of an agent's conversation. The same tools now give the
  same prompt (the order first sent is kept): measured on Qwen3.8 27B,
  turns 2 and 3 went from 21.0 s and 23.7 s to 1.6 s and 0.9 s (21 new
  tokens read instead of 3,600).
- **A reply that is not streamed went on generating after its client had
  gone.** A client that gave up at its timeout left the model decoding to
  the end for nobody, holding a slot the other requests shared (380 s on
  Qwen3.8). The generation now stops when the client closes the connection
  (llama-server: "cancel task" at once; logged with status 499).
- `/v1/chat/completions` reads `max_completion_tokens`, OpenAI's current
  name for the limit (it was ignored), and takes the `developer` role as
  `system`, as `/v1/responses` did: in-process, Phi-3.5's template dropped a
  `developer` message from the prompt.
- **`serve --tray` died on SIGTERM** (`kill`, launchd, a launcher
  restarting it): the main thread sits in the desktop's run loop, where
  Python's handler never ran, so the process ended on the spot with exit
  143, nothing stopped or unloaded. It now quits as the menu's Exit does —
  the server shut down, its llama-server stopped, exit 0 (measured with a
  model loaded).
- Ollama's `num_predict` -1 (its default, "until a stop"), -2 ("fill the
  context") and 0 were clamped to **one** token, and `PARAMETER num_predict
  -1` in a Modelfile made every reply "cut".
- **`/api/show` named every model's architecture `unknown` and gave no
  context length**, so clients that size prompts from
  `model_info["<arch>.context_length"]` fell back to their default:
  Copilot Chat's Ollama provider offered qwen3-coder 32,768 tokens of its
  262,144. HFL read both from the manifest, where no pull records them.
  `model_info` now carries the architecture, the trained window and the
  layout from the GGUF header (or `config.json`), as Ollama's does, and
  `details.family` in `/api/show`, `/api/ps` and `/api/tags` names the
  architecture. A window pinned for the model stays in `parameters`.
- **`/api/show`, `/api/pull`, `/api/push` and `/api/create` refused `name`**,
  Ollama's older spelling of `model`, with a 422 ("model: Field required").
  Ollama still reads it there, and clients still send it: Continue's VS
  Code extension asks `/api/show` with `name` only, so it never read the
  model's parameters or template. `name` now names the model, `model` wins
  when both come (as in Ollama and as `/api/delete` already did), and in
  `/api/push` `name` alone pushes that model to that repo.

### Changed
- **No output limit unless the client sets one**, as OpenAI and Ollama:
  `/v1/chat/completions` without `max_tokens`, `/v1/responses` without
  `max_output_tokens` and Ollama's API without `num_predict` generate until
  the model stops or its context is full. They were cut at 2048 tokens, and
  a reasoning model spends that much thinking: Project Hub's cards on
  Qwen3.8 came back cut or empty (2048 of 2048 tokens, four times).
  `HFL_GENERATION_TIMEOUT` still bounds every request; HFL's WebSocket keeps
  its 2048 default.

## [0.28.0] - 2026-10-26

### Fixed
- **Claude Code's WebSearch on a local model returned made-up results.** It
  asks for Anthropic's web search server tool (`web_search_20250305`), which
  Anthropic's servers run; HFL ignored it, the search came back empty and the
  model answered from memory with a source that looked real (Python "3.13.0"
  while python.org said 3.15.1). HFL now runs that tool with its own web
  search: the model calls it, HFL searches and answers with Anthropic's
  `server_tool_use` and `web_search_tool_result` blocks (streamed or not;
  `max_uses`, `allowed_domains` and `blocked_domains` honoured). With no
  search available the reply is the `unavailable` error, and Claude Code
  says "Web search error: unavailable" instead of an invented answer.
- **Claude Code on Qwen3.8 (and any model whose template wants the system
  message first) failed every request.** Claude Code 2.1 sends a system
  message after the first user turn; Qwen3.8's template raised "System
  message must be at the beginning" and llama-server answered 500. Every
  engine now joins the system messages into one at the start. Checked with
  Claude Code 2.1.303 on Qwen3.8-27B: it read a page with WebFetch and
  answered.
- `web_fetch` (the route, the MCP tool, agents) read no page that came
  compressed: python.org's cache sends gzip even when asked not to, and HFL
  refused every such body. Compressed bodies are now inflated piece by
  piece, never past the byte budget (a compression bomb stops there).
- A request llama-server refused before streaming (a chat template that
  raises, a context it cannot hold) ended in an unhandled exception and a
  bare 500. It is a generation error now, with a reference; the reply in a
  stream is an error event, as for a stream that fails later.
- **The installers work without a terminal.** HFL.app from the DMG ran
  `hfl` with no arguments when opened from Finder: it printed the help to no
  terminal and quit, so double-clicking it did nothing. Opened from Finder it
  now serves under a menu-bar icon (no Dock icon), opens the chat page in the
  browser and logs to `~/Library/Logs/HFL/hfl.log`; quitting it stops the
  server. Run in a terminal with no arguments it still prints the help. The
  MSI adds **HFL** to the Start menu, which does the same and hides the
  console it starts in.
- `serve --tray` failed in the standalone executables, the DMG and the MSI
  ("Tray mode requires pystray and Pillow"): the macOS and Windows builds
  now carry the tray.
- HFL.app had no icon (`packaging/macos/hfl.icns` did not exist and the
  workflow skipped it silently).
- `hfl recommend` and `/api/recommend` sized a GGUF repository as f16, about
  three times the Q4_K_M file `hfl pull` downloads from it, and left out
  what fits: a 4 GB machine was recommended nothing (a 0.6B GGUF counted
  2.8 GB). Measured on the Hub: with 3.8 GB, Qwen2.5-Coder 0.5B and 1.5B
  GGUF (1.8 and 2.5 GB) are recommended now.

### Changed
- Dependencies: `huggingface-hub` 2.x is allowed (`<3.0`; transformers,
  tokenizers, diffusers and sentence-transformers accept it now), fastapi up
  to 0.162 and pydantic 2.14. Checked on Python 3.10, 3.12, 3.13 and 3.14;
  CI tests 3.10–3.14.

### Security
Found by a security review of everything changed since 0.25.0, each one
reproduced before the fix:
- A chunked upload (no `Content-Length`) to the audio routes was read with
  a cost in the square of its size, on the event loop and before
  authentication: 100 MiB in 16 KiB chunks took 23 s and a few such uploads
  stalled the server. It is read in linear time now.
- `keep_alive` from anyone but the owner is ignored. Only `0` and `-1` were
  before: `"1ms"` had a shared model unloaded for everyone at the next
  reaper pass, `"999999h"` pinned it for a century. (Changed behaviour: a
  remote client's `keep_alive` no longer applies; the operator sets it with
  `HFL_KEEP_ALIVE`.)
- `web_fetch` refuses IPv4-compatible (`::a9fe:a9fe`, the cloud metadata
  address) and IPv4-translated IPv6 addresses and site-local `fec0::/10`,
  which counted as public.
- The MCP server's `model_show` no longer returns the model's path on the
  host, and `hfl mcp serve --transport sse` bound off loopback (it has no
  API key) asks, or refuses unattended, as `hfl serve` does.
- MLX training runs `mlx_lm` without the working directory on the import
  path, as Transformers training already did: an `mlx_lm/` folder there
  would have run instead.
- The desktop app opens the chat page only once this HFL listens at the
  address the browser will use, not when another program (another user's)
  answers there first; with `--host ::` it opens `[::1]`, where an IPv6-only
  server is.
- Speech-to-text (`[stt]`) takes PyAV 19, whose FFmpeg 9.0.2 fixes what
  PyAV 18.1's 8.1.2 still carries (CVE-2026-107695, high), on audio any API
  client uploads. faster-whisper 1.2.1's decoder does not run on PyAV 19, so
  HFL decodes the audio itself (the same samples, checked against it).
  PyAV 19 needs Python 3.12: on 3.10 and 3.11 the older PyAV stays.
- Pillow 13.0.0 or later (on Python 3.11+) for the `[tray]` and `[imagegen]`
  extras: 12.3.0 carries 5 critical and 13 high advisories that 13.0.0
  fixes. HFL's own code never decodes a user's image with Pillow, so none
  was reachable through HFL.
- The Docker images take Debian's security fixes published after their base
  image (`apt-get upgrade`) and upgrade the base image's pip: 0.27.1's image
  carried 29 advisories with a fix, 5 of them critical (curl, certifi). Built
  for both architectures, slim and `-all`: no fixed critical or high
  advisory left but one in the `-all` images, the FFmpeg bundled in
  PyNvVideoCodec 2.0.4, which vLLM 0.32.0 requires exactly. vLLM decodes
  video with it and HFL hands vLLM text only, so it is not reachable
  through HFL. `scripts/scan_image.sh` runs that check (grype; exceptions
  in `scripts/grype-exceptions.yaml`, each with its reason).

### Added
- `hfl websearch`: choose the web search HFL's tools use. `searxng` points
  at the SearXNG you run, by its `--port` on this machine or its `--url`,
  after one test search (HFL never installs or starts it);
  `key <exa|tavily|brave|serpapi>` stores an API
  key after one test search (asked for, never on the command line);
  `status` shows what is used and tries it; `off` forgets the choice. It is
  saved in `$HFL_HOME/web_search.json` (readable by its owner only), so the
  server the desktop app starts uses it too; environment variables take
  precedence.
- `HFL_ALLOWED_HOSTS`: the host names the server answers to whatever address
  it is bound to. The DNS-rebinding guard ran only on a loopback bind, and a
  container binds 0.0.0.0 even when its port is published on this machine
  only: the README's Docker command and `docker-compose.yml` set it now.
- `hfl serve --open` opens the chat page once the server answers; the tray
  menu has **Open Chat** (also the click on the icon on Windows), and its
  labels follow `HFL_LANG`.

## [0.27.1] - 2026-10-13

### Fixed

- **Gemma 4 on MLX failed every request** with HTTP 500 ("There is no
  Stream(gpu, 1) in current thread"). Since mlx 0.32 each thread has its own
  streams, and a lazy array stays tied to the thread that built it. HFL loads
  a model on one thread and generates on another, and mlx-lm's RoPEs for
  Gemma 4 (proportional), Llama 3, YaRN and LongRoPE keep a lazy `_freqs`
  that loading does not evaluate. HFL now evaluates every array of the model
  (and of a draft model) on the loading thread, before any other thread uses
  it. Measured with Gemma 4 31B 4-bit through `hfl serve`: 3 of 3 requests
  failed before, 8 of 8 answered after, with and without batching. The four
  RoPEs are tested built on one thread and run on another (mlx 0.32.0-0.32.3,
  mlx-lm 0.31.3-0.32.0; not fixed upstream as of these versions).

## [0.27.0] - 2026-10-08

### Added

- **AMD GPUs (ROCm).** HFL now reads an AMD GPU's memory through `rocm-smi`
  (or `amd-smi`), as it reads NVIDIA's through `nvidia-smi`: loads are planned
  against the card, and several models stay loaded while they fit. Before, a
  GPU whose memory it could not read kept one model at a time: on an AMD
  Instinct MI300X with 192 GB, two small models unloaded each other on every
  request (the audit on AMD's Developer Cloud, 2026-10-07). Parsed from the
  real `rocm-smi` and `amd-smi` output of that MI300X.
- `hfl install llama-server --variant rocm` installs llama.cpp's ROCm build
  (Linux x64), checked against its sha256: the build that MI300X ran HFL's
  audit with (180 checks passed).

### Changed

- `fastapi` ceiling raised to `<0.143` (verified against the top of the range,
  fastapi 0.142.2 with starlette 1.7.0: the full test suite, and a real server
  answering). `huggingface-hub` stays `<2.0`: tokenizers 0.23.2, diffusers
  0.41.0 and sentence-transformers 6.1.0 still require it.

### Fixed

- **HFL under Rosetta refused to load models for lack of memory.** An x86_64
  Python on an Apple Silicon Mac (HFL's macOS x86_64 executable, or an x86
  Anaconda) sees 4 KB pages while macOS counts 16 KB ones, and psutil then
  reports a quarter of the available memory: on a 128 GB Mac with 77 GB
  available it read 19 GB, and HFL refused a 0.6 GB model as over the 85 %
  budget. HFL now detects the translation (`sysctl.proc_translated`) and
  counts in the machine's pages; native processes are unchanged.
- `hfl doctor` listed every display device as an AMD ROCm card: a virtual
  screen and seven unreadable entries made 9 "cards" on a one-GPU droplet,
  and an NVIDIA or Intel card would have been listed too. It now counts the
  cards whose PCI vendor is AMD's.
- **Each load of an MLX model grew HFL's memory for good.** An 8-hour soak
  that swapped an MLX model in and out 7,600 times grew HFL from 1.5 GB to
  9 GB. The cause is MLX's global random state: every random draw splits it
  lazily, building a model draws one for each layer's initial weights
  (which loading then replaces), and nothing ever evaluated the chain, so
  it grew for as long as the process lived: 0.54 MB per build of a 0.5B
  model, without end. HFL now evaluates the state after each load. It also
  keeps each model's tokenizer across unloads (up to eight; rebuilt when its
  files change): building it again grew native memory by 0.4-0.7 GB over the
  first loads. 600 load/unload cycles now leave the process where it began
  (within ±0.1 GB); 150 grew it by 566 MB before.
- **An out-of-memory kill of llama-server was logged as a clean exit.** When
  the kernel killed llama-server, HFL started it again (correct) but logged
  "exited (code 0)": its guard process reported any death by a signal as 0.
  It now reports 128 + the signal, and the log says "was killed (SIGKILL;
  out of memory?)". Found by the Linux benchmark in a 4 GB Docker VM.
- **A reply llama-server could not finish came back as a complete one.**
  llama-server's parallel slots share one context; when the requests running
  together fill it, llama-server stops all of them with an error event
  ("Context size has been exceeded"). HFL skipped that event and returned
  the cut text as a normal answer: `done_reason: "stop"`, `eval_count: 0`
  (four 900-token replies at once with a 4096-token context, in a 4 GB Linux
  VM). Such a reply now fails as the blocking request already did: HTTP 500
  that says what happened and how to avoid it (a larger `num_ctx`, fewer
  `HFL_NUM_PARALLEL` slots), and a stream ends in an error, not in `done`.
  llama-server's own text goes to the server log under the reference the
  reply carries, as with every backend error.
- **A model unloaded and requested again right away could be refused for
  memory.** An unload takes the model out of the loaded set first, then
  stops its process (llama-server saves its prompt cache and exits). A load
  that measured memory in between took the exiting process for another
  program's: the reload of a 0.5B model after its `keep_alive: 0` measured
  0.1-0.4 GB more in use than the load before it, and on a 4 GB Linux VM it
  was refused (HTTP 507). Loads now wait for unloads still running before
  they measure (bounded by the usual wait for busy models); the two
  measurements now agree within 0.1 GB.

## [0.26.0] - 2026-10-03

### Security

A security audit of the whole code (2026-10-03: five areas reviewed in
parallel, each finding reproduced with a test that fails without its fix).
Behaviour an operator notices is marked **(changed)**.

- **High**
  - `/ws/chat`: one socket alternating chat and cancel stacked unlimited
    generations outside the queue. A socket now has one generation at a
    time, through the same dispatcher slot as HTTP, with a bounded
    `max_tokens` by default.
  - The agent loop ran the owner's MCP tools for any API client. It now
    needs the owner, and connected MCP tools are offered only to the owner.
  - Converting a pulled model to GGUF could run Python shipped in the repo
    (llama.cpp's converter loads some tokenizers with remote code), with
    `HFL_ALLOW_REMOTE_CODE` off. **(changed)** A repo whose config declares
    `auto_map` or that carries `.py` files is not converted unless remote
    code is allowed; the converter runs offline and without the HF token;
    `.py` files are not downloaded.
  - A raw `GBNF:` grammar crashed the engine (any grammar llama.cpp
    rejects, not only deep ones): grammars are length- and depth-limited
    and built once before sampling — a bad one is a 400.
  - A JSON schema with huge `minItems`/`maxLength`… exhausted memory in the
    in-process engine: repetition bounds are capped at 1000 and every
    subschema keyword is walked.
- **Medium**
  - **(changed)** DNS rebinding: a server bound to loopback answers only to
    `localhost`, `127.0.0.1`, `::1` and the hosts in `HFL_ORIGINS`; other
    `Host` headers get 403. A reverse proxy on the same machine that
    forwards the public name needs it in `HFL_ORIGINS`.
  - **(changed)** Owner-only now: blob uploads (`/api/blobs`), `verify`,
    `benchmark`, `recommend`, `draft/recommend`, `discover?refresh=true`.
  - A remote client could unload (`keep_alive: 0`) or pin (`-1`) a shared
    model, and unload one with an oversized `num_ctx`: its `keep_alive`
    unload/pin is ignored, `num_ctx` is capped at the model's trained
    context, and a load that cannot fit is refused before anything is
    unloaded.
  - `web_fetch` reached 100.64.0.0/10 (Alibaba Cloud metadata, Tailscale):
    only globally routable addresses; name resolution off the event loop;
    an overall deadline; compressed bodies refused, not inflated.
  - MCP servers inherited all of HFL's environment (tokens, keys): they get
    the MCP SDK's default environment plus what their config declares.
    HFL's MCP SSE server has DNS-rebinding protection. Tool calls time
    out. MCP tools failed right after `connect()` (a lost transport); fixed.
  - `hfl serve --tray` skipped the network-exposure check.
  - License gate: `"limited"` contains `"mit"`, so a non-commercial
    `license_name` counted as permissive. Names now match exactly or by
    family token.
  - The commit recorded for a pull was not necessarily the one downloaded:
    files, checksums and the license are read at the resolved commit.
  - The llama.cpp converter was fetched from `master` unpinned: it is the
    pinned release (b10964), its archive checked by sha256.
  - A per-request Go template could allocate without bound
    (`{{ range 9999999999 }}`): ranges are lazy and work is capped.
  - Tool-call parsing took quadratic time (minutes) on crafted output: all
    parsers are linear now, with identical results.
  - `/api/show` and `/api/lora` gave remote clients absolute host paths;
    `/api/recommend` and the compliance dashboard host hardware and token
    status. Redacted for non-owners.
  - Image and speech routes accepted host paths as the model (a
    file-existence oracle): non-owners may use model ids only. Media work
    goes through the queue; image size is capped at 4096 per side.
  - `/api/verify` ran inference on the event loop (froze the server).
  - Terminal escape and markup injection from Hub metadata in the license
    panel, `hfl list` and `hfl show`.
- **Low**
  - Chat transcripts and KV snapshots were readable by other local users:
    created 0600 in 0700 folders.
  - `hfl launch` put the API key on a command line; it goes through the
    environment.
  - Children (llama-server, the guard) no longer inherit tokens and keys.
  - The child guard and the training runner no longer run code from the
    working directory (`python -m` put it first on `sys.path`).
  - The HF token prompt no longer echoes, and never appears from the server.
  - A container with host networking (`--network host`) no longer counts as
    an isolated network for the unattended-bind convenience.
  - `/health/deep?probe=true` needs the key; WebSocket key guesses are
    throttled like HTTP ones; the SerpAPI key no longer reaches the log;
    audio uploads have their own size limit instead of none; the
    provenance log is written atomically.

### Added

- **`hfl install llama-server`: GGUF models answer several requests at once
  without installing llama.cpp.** Until now that took llama.cpp's
  `llama-server`, installed separately (Homebrew, winget, a build); a
  `pip install` answered one request at a time. The command fetches
  llama.cpp's official build of a pinned release (b10964) for this platform
  (Metal on Apple Silicon, Vulkan on Windows, CPU or Vulkan on Linux, CUDA on
  Windows on request) from its GitHub releases, checks its sha256 against
  the one in HFL, and keeps `llama-server` and `llama-quantize` (which GGUF
  conversion uses) with their libraries in `~/.hfl/bin/`. It says what it
  downloads and asks first (`--yes` without a terminal). A build that does
  not run on the machine (an older glibc) changes nothing; when it stops on a
  missing system library (a bare Ubuntu has no `libgomp.so.1`), the command
  names the package to install. `hfl serve` finds
  it, after `HFL_LLAMA_SERVER_BIN` and the PATH. Measured on macOS with
  llama.cpp hidden from the PATH: installed (11 MB), and a GGUF served with 4
  slots.

- **The Docker image and the executables, DMG and MSI carry llama-server.**
  The same pinned build, fetched and checked the same way
  (`scripts/fetch_llama_server.py` for the PyInstaller builds, through
  `HFL_PYI_LLAMA_CPP` in `hfl.spec`, which adds it to the executable as is,
  apart from llama-cpp-python's own libraries; on Windows with Microsoft's C++
  runtime beside it, which llama.cpp's build needs and does not ship, and the
  Vulkan build, which serves on the CPU where Vulkan cannot load — checked
  with Vulkan made unloadable): out of the box `hfl serve` serves GGUF
  models with 4 slots; `HFL_NUM_PARALLEL=1` keeps llama.cpp in process, one
  request at a time. The image moves from Debian bookworm to trixie: llama.cpp's
  arm64 Linux build needs glibc 2.38. Each packaging is checked serving a
  model both ways before it ships; `scripts/image_check.py` also runs the
  image's llama-server. Measured: the image (arm64) passes `image_check.py`
  with the chat model served by llama-server, and a PyInstaller executable
  built on macOS passes `platform_check.py` both ways with no llama-server on
  the PATH.

- **A stability contract** ([docs/stability.md](docs/stability.md)): what is
  public (commands and options, HTTP routes, documented variables, the
  registry's fields) and how it changes — deprecation first, and SemVer from
  1.0. `tests/stability/surface.json` records the surface from the code;
  `tests/test_stability_contract.py` fails when something recorded goes
  without a deprecation or something new is not recorded.
  (`scripts/stability_surface.py --write` records it.)

- **[docs/production.md](docs/production.md): running HFL as a service.**
  systemd, launchd, Docker Compose with Caddy for TLS, Kubernetes, nginx in
  front, the security settings, memory, monitoring, upgrades and a table of
  what each error means. Each recipe was run as written (systemd in a
  Debian 13 container with systemd as PID 1, including a `kill -9` and the
  restart; Compose with Caddy; Kubernetes on k3s 1.31; nginx); the launchd
  file only passed `plutil -lint`, and Windows has no recipe yet. Running
  them found three of the fixes below (the proxy headers, `psutil`, the
  Kubernetes port).

- **`RELEASING.md`**: how a version goes out — every workflow green locally
  before it runs on GitHub, the audits on three platforms, the order of the
  workflows, and the checks of every surface after publishing.

- **An SBOM with each release**: `hfl-<version>.cdx.json` (CycloneDX 1.6),
  every Python package a `pip install hfl` of that release brings, attached
  to the GitHub Release with its checksum.

- **Benchmark against Ollama redone** ([docs/benchmarks.md](docs/benchmarks.md)):
  on the same Phi-3.5-mini Q4_K_M as on 2026-09-24, with several requests
  at once HFL went from 59 to 140 tok/s (4 at once), level with
  llama-server on its own and 61 % ahead of Ollama; one request at a time
  the three stay close. Raw data in `docs/benchmarks/`.

- **Audit section G: failures.** Each check breaks something for real and
  passes only when nothing hangs, nothing is left running, the client is
  told and HFL serves again: llama-server killed in the middle of a reply
  (G1), the disk filled during a download (G2, a 900 MB volume of its own),
  the Hub cut off during a download (G3, through a proxy that drops every
  connection), a client that stops reading (G4), the server stopped with
  requests waiting (G5). Running them found the first four bugs under Fixed.

- **Audit: E21 and E22.** E21 runs `hfl install llama-server` on the clean
  pip install with no llama-server on the PATH, then 4 requests at once must
  beat serving them in turn (measured on an M3 Max: 2.13x). E22: the same for
  an MLX model (2.38x).

- **MLX models serve several requests at once.** The MLX engine (safetensors
  on Apple Silicon) answered one request at a time; a second client waited
  for the first. It now batches them with mlx-lm's own continuous batching
  (`BatchGenerator`): requests join and leave a running batch token by token,
  4 at once by default, as many as `HFL_NUM_PARALLEL` says, or one at a time
  with `HFL_NUM_PARALLEL=1`. Measured on an M3 Max with Qwen3-14B (BF16):
  11.4 → 46 tokens/s with 8 requests (4.0x), the same speed with one, 0.5 GB
  more memory. Sampling, a seed, `format`, logprobs, stop strings, the prompt
  cache and cancellation work per request; a request whose client goes away
  leaves the batch. With a `DRAFT` model (speculative decoding, which mlx-lm
  does not batch) requests run one at a time as before.

### Changed

- **Test coverage: 90 % in every component, 96 % in total** (it was 86 %
  with the CLI, the tray and two TTS engines left out of the count).
  `scripts/coverage_by_component.py` holds each component to 90 % in the
  local gate and the CI workflows; the code that needs optional backends
  is tested with them faked, so CI — which has none — measures it.

- **On MLX the repetition penalty also sees the end of the prompt**, as
  llama.cpp's does (`repeat_last_n`). Batched generation keeps the prompt in
  the penalty's context, where one-at-a-time generation left it out, so a
  greedy reply with the default `repeat_penalty` of 1.1 can differ from
  before. With the penalty off, batched and one-at-a-time replies are the same
  token for token (measured on Qwen3-14B); requests batched together can
  still part by BF16 rounding, as on llama-server or vLLM.

### Fixed

- **Found by raising test coverage to 90 % in every component** (each
  bug pinned first by a test that failed):
  - Declining a model's license at `hfl pull` was taken for a failed
    license check, and HFL then offered to download it anyway.
  - Coqui XTTS streaming produced no audio: it used `tts_to_file`, which
    writes a file and returns its path, and streamed the path's letters
    (leaving a stray `output.wav`).
  - A failed Transformers load could leave the engine marked loaded, with
    the model in memory.
  - Embeddings through llama-server crashed on a GGUF whose header could
    not be read, instead of using the default context.
  - Go templates: a `range` or `with` whose `else` never reached `end` was
    accepted, the rest of the template silently taken as the else branch.
  - Install hints lost their extra (`pip install 'hfl[mlx]'` printed as
    `pip install 'hfl'`): in missing-backend messages, `serve --tray` and
    `hfl mcp`. `hfl help --extras` showed "not installed" for `all`.
  - A failed Transformers training run named the interpreter instead of
    the step that failed.

- **No llama-server is left running behind HFL.** Two ways, found by the
  soak test: a load that outlived its request (a load timeout; here, a Mac
  asleep) finished in its thread and its llama-server belonged to nobody —
  32 of them by morning; and a llama-server that got SIGTERM while still
  starting ignored it (llama.cpp loses a signal that early), so after the
  wait HFL killed only its guard and the server ran on with its model
  (11 hours). An abandoned load is now unloaded when it finishes, and a
  stop that times out kills the guard and llama-server together.

- **The Docker image users pull is signed.** Only the per-architecture
  images were (`…:0.25.0-arm64`, `-amd64`); `cosign verify` on
  `ghcr.io/ggalancs/hfl:0.25.0` or `:latest` — the multi-architecture index
  `docker pull` resolves — found no signature (checked 2026-10-03). The
  workflow now signs the index too and verifies every tag it pushed before
  finishing.

- **A llama-server that died under a model is started again.** Killed by the
  out-of-memory killer or crashed, its model stayed "loaded": every request
  went to its closed port and got a 500 until `keep_alive` unloaded the model
  (measured, audit G1). The next request now starts it again and is answered;
  one sent at the very moment of the death is sent again once the restart is
  done. A reply cut in the middle still ends with an error, never repeated.

- **A client that stops reading no longer holds the model.** A client that
  asked for a stream, read nothing more and kept the connection open blocked
  every send, holding the request's model and queue slot for as long as it
  liked — four such clients took all four slots of a model (measured, audit
  G4: another model could not load, 503). A send blocked for
  `HFL_STREAM_QUEUE_PUT_TIMEOUT` seconds (60 by default) now drops the
  response and releases both at once.

- **`hfl pull` ends with a message, not a traceback, when the disk fills up
  or the Hub goes away in the middle of a download** (measured, audit G2,
  G3): it says what happened and to run the same pull again, which
  completes.

- **On Kubernetes, a Service named `hfl` (or `ollama`) stopped HFL at start.**
  Kubernetes puts `<SERVICE>_PORT=tcp://ip:port` in every pod for each
  Service of its namespace, so a Service named `hfl` set
  `HFL_PORT=tcp://10.43.134.149:11434`, and HFL stopped with "Invalid value
  for 'HFL_PORT'" in a crash loop (measured on k3s); `OLLAMA_PORT` the same
  for a Service named `ollama`, the name a drop-in replacement gets. Such a
  value is another address, never a port for HFL, and is now skipped.
  [docs/production.md](docs/production.md) also sets
  `enableServiceLinks: false`, which avoids it on earlier versions.

- **A plain `pip install hfl` and the Docker image loaded models with no
  memory check.** The memory admission (`HFL_MEMORY_BUDGET`: what fits,
  which idle model to unload first) measures the machine with `psutil`,
  which HFL never declared: a development install had it through an extra,
  a user's install did not, and without it HFL loaded every model asked for
  until the system's out-of-memory killer stepped in. Measured in the image:
  no admission at all; with `psutil`, "budget 85% = 3.3 GB; after load ~2.3
  GB". `psutil` is now a dependency. llama.cpp also counts physical cores
  again (without `psutil` it ran on every hyperthread, which is slower).

- **Security: behind a reverse proxy on the same machine, a client relayed
  with `Forwarded` or `X-Real-IP` counted as the owner.** Every request a
  local proxy relays reaches HFL from loopback, and loopback is the owner,
  who may pull, push and delete models. Uvicorn turns `X-Forwarded-For` into
  the client's address, so a proxy sending it was safe; one sending only the
  standard `Forwarded` header, or only `X-Real-IP` (a common nginx setup),
  passed its remote clients through as the owner — measured against a
  running server: `/api/pull` answered them as it answers the owner. Now a
  loopback request carrying any of the three is a remote client, for the
  owner routes and for the rate limit's local exemption. A proxy that sends
  none of them still cannot be told apart from the owner:
  [docs/production.md](docs/production.md) says to send `X-Forwarded-For`.

- **logprobs on a BF16 MLX model.** Every request for logprobs failed with
  "Item size 2 for PEP 3118 buffer format string B": a BF16 array cannot
  reach numpy. The distribution is read as float32 (measured on Qwen3-14B;
  the audit's 4-bit model never showed it).

## [0.25.0] - 2026-10-01

### Fixed

- **A pull the disk cannot hold is refused before downloading.** Nothing
  checked the free space. On a 512 GB disk, a 235B model's 470 GB download
  started, filled the disk and failed at the end, taking every other write
  on that disk with it. `hfl pull` and `/api/pull` now add up the files they
  will download (from the Hub's metadata) and, for a conversion, the F16
  intermediate plus the result. If that exceeds the free space they say so
  with the numbers (`no_disk_space` on the API). When the Hub gives no sizes
  they go on as before.
- **In a container with a memory limit, HFL plans with the limit.** psutil
  reports the host's memory, so in Docker or Kubernetes with `--memory` set,
  the residency planner admitted models past the limit until the kernel
  killed the container, and `hfl pull` sized conversions for memory that
  was not there. Both now read the cgroup's limit and usage (v2 and v1).
  Measured in Docker with `--memory=2g`: 2.0 GB, where it saw 3.8 GB before.

### Added

- **`HFL_TRANSFORMERS_QUANT=8bit|4bit`** loads safetensors models served by
  the Transformers engine on NVIDIA quantized with bitsandbytes. It is for
  architectures llama.cpp cannot convert to GGUF. Memory planning uses the
  quantized size. The bitsandbytes loader already existed, but nothing
  reached it.

### Changed

- **`hfl pull` converts a safetensors model at the most precise GGUF level
  that fits this machine, and asks first.** It used to convert at a fixed
  Q4_K_M: a model that fits in F16 lost precision for nothing, and one that
  fits nowhere was downloaded only to fail at load. Before downloading,
  `pull` now:
  - shows every level (F16 down to Q2_K) with its size on this machine and
    whether it fits;
  - recommends the most precise one and asks for it (Enter, `--yes` or no
    terminal: the recommended one);
  - says when only GPU + RAM together fit (llama.cpp splits the layers,
    slower);
  - refuses a model that fits at no level, before downloading it.

  An explicit `-q` is used as given. On Apple Silicon, a model that fits in
  its own precision stays with MLX as before; one that does not is
  converted.
- **The memory error for a safetensors model names the command that makes
  it fit:** `hfl pull <repo> --format gguf -q <level>` and, on NVIDIA,
  `HFL_TRANSFORMERS_QUANT`.

## [0.24.0] - 2026-09-30

### Added

- **`hfl train` outside Apple Silicon.** Where MLX is not available, LoRA
  training runs with Transformers + PEFT (`pip install 'hfl[train]'`; in
  `[all]` too): the same data formats, options and progress as with MLX, the
  answer-only loss of `--mask-prompt`, and a merged model registered under
  the chosen name (the Transformers engine loads no separate adapter);
  `--gguf` exports it. `--backend` picks one explicitly; `/api/train`
  chooses the same way. On an NVIDIA L4: 60 iterations on Qwen2.5-0.5B in
  41 s, and the trained model answered a fact the base did not know.
- **`hfl start`: a guided first run.** It shows this machine, offers up to
  three small Apache-2.0 models that fit its RAM (no sign-up, no terms),
  downloads the one picked as the best GGUF build for this machine, and
  opens a chat; with a chat model already here it opens that one. From an
  empty HFL home to the first answer: 29 s on an M3 Max (Qwen2.5 1.5B).

### Changed

- **`hfl[all]` installs on Windows without a compiler.** It no longer
  includes llama-cpp-python there: PyPI has no Windows wheel for it, so
  `pip install "hfl[all]"` failed on a clean Windows 10 without Visual
  Studio's C++ Build Tools. On Windows HFL serves GGUF with llama.cpp's own
  llama-server (`winget install ggml.llamacpp`). `hfl[llama]` still builds
  llama-cpp-python for anyone who has the Build Tools. Every other platform
  is unchanged.
- **llama.cpp in process uses every physical core on a CPU without GPU**
  (it used half, llama-cpp-python's default). On a 4-core CPU, one request
  42.1 → 72.5 tok/s; two models take turns on the cores, as with
  llama-server, and do 81.7 tok/s together (74.7 before). With a GPU, and
  with an explicit thread count, nothing changes.
- **Checked on real NVIDIA GPUs for the first time** (L4s on Modal): the
  engine and extras sections of the local audit pass on one L4 — llama.cpp
  with CUDA in process and as llama-server, Transformers, vLLM, speech,
  image generation, conversion, parallel serving (4 requests 1.55x, two
  models 2.09x). A new audit check, E17, runs one model over two GPUs
  each way HFL offers — `HFL_TENSOR_SPLIT`, `HFL_SPLIT_MODE` +
  `HFL_MAIN_GPU` on both llama.cpp backends, `HFL_TENSOR_PARALLEL_SIZE` on
  vLLM — and passes on two L4s. E18 checks the backend chosen with none
  named (safetensors → Transformers on CUDA; a GGUF on the GPU), E19 vLLM
  beside embedding models, E20 that the GPU memory HFL plans is what
  `nvidia-smi` shows. The Transformers engine logs the device it loaded on.
  Sections A, B and D (CLI, API, environment) pass on an L4 too: 158
  checks, 0 broken. On a 7B model (Qwen2.5-7B Q4_K_M, L4), 4 requests at
  once reach 119.6 tok/s by default against 44.9 one at a time (2.68x);
  a single request is 44.8 tok/s either way.
  The bugs these runs found are under Fixed.
- **GGUF models are served in parallel by default.** When llama.cpp's
  `llama-server` is on `PATH` and nothing chooses otherwise, `hfl serve`
  serves GGUF models through it with 4 parallel slots (it says so at start).
  Measured with `scripts/bench_concurrency.py` (qwen2.5 0.5B + 1.5B, 128
  tokens): on an M3 Max, 4 requests to one model 264 → 454 tok/s (1.88x),
  two models 216 → 298 tok/s; one request ~2% slower end to end. On a
  4-core CPU with no GPU: one request 42 → 135 tok/s, 4 requests 43 → 165,
  two models 75 → 143. `HFL_NUM_PARALLEL=1` (or any `--backend`,
  `--parallel`, `HFL_LLM_LIBRARY`, `OLLAMA_NUM_PARALLEL`) keeps the previous
  behaviour. Without llama-server nothing changes.
- **On a CPU without GPU, llama-server models take turns across models.**
  Each process starts a thread per core; two generating at once fought over
  the cores and fell from 154 to 30 tok/s. Requests to one model still share
  its slots; a model waiting for the cores is not overtaken by new requests
  to the one using them. Where llama-server lists a GPU, nothing changes.
- The audit checks it: E16 serves with the defaults and runs the benchmark
  with floors (GPU 1.5x / 1.2x, CPU 1.1x / 0.8x); E1 keeps checking
  llama-cpp-python in process with `HFL_NUM_PARALLEL=1`.
- **llama-server does what llama-cpp-python did.** With llama-server now
  the default for GGUF, the local audit found what it had lacked, each now
  served by it: KV snapshots (`/api/snapshot`, `hfl snapshot`: each slot's
  KV saved and restored through llama-server, integrity-checked like the
  in-process ones; a snapshot from the other engine is refused by name);
  Ollama's `context` on `/api/generate`; `HFL_FLASH_ATTENTION` (`-fa`) and
  `HFL_KV_CACHE_TYPE` (`-ctk`/`-ctv`), which were ignored; the MLX hint on
  Apple Silicon; and a log line when a Modelfile DRAFT is used.
- **Two llama.cpp models answer at the same time.** Every in-process model
  shared one queue of one slot, so a request to one model waited for another
  model's reply. Each llama.cpp model now has its own queue (still one call
  at a time per model). Two models at once, measured: 216 → 293 tok/s on an
  M3 Max (1.37x), 49 → 77 tok/s on a 4-core CPU with no GPU (1.58x); one
  request is as fast as before. MLX and Transformers keep the shared queue
  until measured the same way. `/healthz`, `X-Queue-Depth` and `/metrics`
  add every queue up. `scripts/bench_concurrency.py` measures it.

### Fixed

- **`hfl serve` serves GGUF models on Windows.** Found on a real Windows 10
  machine. The guard that stops llama-server when HFL dies checked whether
  HFL was alive with `os.kill(pid, 0)`. On Windows, signal 0 is Ctrl+C, so
  llama-server shut down a second after every load. The guard now watches
  a handle to HFL's process instead. Stopping a model on Windows also left
  llama-server running with the model still in memory, because SIGTERM
  ended the guard alone; HFL now ends the whole process tree.
- **LoRA adapters apply on Windows with llama-server.** HFL passed each
  adapter as `--lora-scaled PATH:SCALE`, which llama-server splits at every
  colon, so the `C:` in a Windows path broke it and `hfl lora apply` was
  refused. HFL now loads adapters with `--lora` and sets each scale through
  llama-server's `/lora-adapters` once it has started. This also fixes any
  path with a colon on macOS or Linux.
- **An unattended `hfl serve --host 0.0.0.0` on Windows refuses unless
  allowed.** Windows reports `NUL` (services, scheduled tasks, `< NUL`) as
  a terminal, so HFL asked "Continue?" where it should refuse a network
  exposure that nobody opted into. HFL now also requires a real console
  (`GetConsoleMode`). The short-name picker in `hfl pull` uses the same check.
- **`format` (JSON and schemas) works with the Transformers engine on
  Windows.** llguidance's torch helper compiles its kernel with
  `torch.compile`, which needs MSVC's `cl` on PATH. Outside a Visual Studio
  prompt, every `format` request returned a 500. HFL applies the token mask
  with plain torch.
- **`HFL_ACCEPT_NETWORK_EXPOSURE` is consent at a terminal too.** It was
  honoured only without a TTY, so where a console exists that nobody reads
  (a Windows scheduled task), `hfl serve --host 0.0.0.0` waited forever at
  "Continue?" even with the variable set.
- **`hfl stop` and `DELETE /api/delete` unload embedding models.** They
  reached only LLMs and TTS, so an embedding model stayed in memory after
  being stopped or deleted.
- **`hfl rm` of a model that is in use deletes all of it or nothing.** On
  Windows, a file a running server has open cannot be deleted. `hfl rm`
  died with a traceback partway through the folder, and llama.cpp's files
  could be renamed but not deleted, so the next `hfl rm` dropped the entry
  and left the file on disk. Now nothing is touched, the message says to
  `hfl stop` the model first, and `/api/delete` answers 409.
- **`hfl rm` of a GGUF no longer leaves its repo folder behind.** Removing
  a single-file model left `models/<repo>/.cache/huggingface/…`, the Hub's
  download bookkeeping, for good. The folder now goes with its last model
  file. Another quantization of the same repo keeps it.
- **The Windows executable stops when its launcher is stopped.** A one-file
  `hfl.exe` is two processes, and stopping the launcher (TerminateProcess,
  Task Manager, a supervisor) left `hfl.exe serve` serving on its own,
  holding the port and its own file. The program now waits on a handle to
  its launcher and shuts down cleanly once it is gone, as it already did on
  macOS and Linux. Measured with a real `hfl.exe`: the port closes 1.2 s
  after the launcher stops.
- **`hfl pull` and `/api/pull` share the same steps** (`hfl.hub.pull_service`).
  They had drifted: the server downloaded model types HFL cannot serve and
  registered no model type; the CLI logged no provenance and could take an
  alias another model used. Now both refuse an unsupported type (before
  downloading when the Hub says so), record the model type and its
  provenance, keep an alias across a re-pull, and never take one in use.
- **Qwen2.5-Coder's tool calls are fixed at the source.** Its GGUF template
  shows the model the tool-call format with doubled braces (`{{"name": ...}}`)
  and the model copies them. HFL corrects that line of the template on both
  GGUF backends. Measured with the raw output of Qwen2.5-Coder 1.5B, 10
  samples each: a valid JSON call 0/10 with the shipped template, 9/10 with
  the corrected one. The tolerant parser stays as a safety net.
- **Embedding models loaded outside the memory budget.** An embedding
  model now goes through the same admission as chat models: idle ones are
  unloaded to make room, or the load is refused with the numbers (507)
  instead of failing inside llama.cpp ("Failed to create llama_context").
- **On NVIDIA without `pynvml`, every model opened with 4096 tokens.** The
  GPU memory probe that picks the default context (Ollama's tiers: 4k,
  32k from 24 GB, 256k from 48 GB) read only `pynvml`, which `[all]`
  brings but `[llama]` alone does not; it now falls back to `nvidia-smi`,
  as the memory planning does. Checked on a T4 without `pynvml`: 15 GiB
  read, where nothing was.
- **Loaded models were charged twice against the memory budget** once
  llama-server became the GGUF default: its memory, in a child process,
  counted as another program's and again as the model's footprint, so
  fewer models fitted than the budget allowed (on the Mac, a second model
  was planned with the first counted twice). Memory held by HFL's child
  processes (llama-server, vLLM) now counts as HFL's, for RAM and GPU.
- **In a container, GPU memory was charged twice as well**: `nvidia-smi`
  lists processes under IDs HFL never sees (PID 23 listed as 1). HFL then
  takes its own models to be inside "in use" (on an L4: planned 3.6 GB
  where 2.6 GB were used; now as used).
- **vLLM reserved 85–90 % of the GPU for any model**, and HFL charged it
  its weights alone: a GGUF embedding model beside a 1 GB vLLM model failed
  ("Failed to create llama_context"). vLLM now reserves the model's
  footprint plus headroom, within `HFL_MEMORY_BUDGET`, and HFL charges it
  what it reserves; on an L4 both run side by side.
- **Speech-to-text broke with PyAV 19.0.0**, released 2026-09-29: it dropped
  `av.open(metadata_errors=...)`, which faster-whisper 1.2.1 passes, and
  every transcription failed with a TypeError. `[stt]` caps PyAV below 19
  until faster-whisper supports it.
- **vLLM could not load any model through HFL** (first checked on a real
  NVIDIA GPU, an L4 on Modal). HFL passed its own load options (`n_ctx`,
  adapters, DRAFT) to vLLM, which refused them; `n_ctx` is now vLLM's
  `max_model_len` (capped at the model's limit) and the others are ignored
  with a warning. vLLM's kernel build could not find `ninja` when HFL ran
  from a venv that was not activated (`uv tool`, pipx, a service); HFL puts
  its interpreter's folder on `PATH`. vLLM also reported 0 input tokens and
  could not count a prompt (`/v1/messages/count_tokens`); both work now.
- **On Linux with NVIDIA, torch could fail to import once a GGUF model had
  been used**: `undefined symbol: ncclCommResume`. A llama-cpp-python built
  with CUDA links the system NCCL, and loaded first, torch bound to it
  (system NCCL 2.25 vs torch 2.13's 2.29). Transformers, vLLM and embeddings
  broke. HFL now imports torch before a CUDA llama.cpp (Linux only, only
  when torch is installed; nothing changes elsewhere).
- **llama-server completions cut at `num_predict` said `done_reason:
  "stop"`.** HFL read `stopped_limit`, which current llama-server builds no
  longer send (they send `stop_type: "limit"`); it reads both now, and such
  a reply says `"length"`, as Ollama does.
- **A request to llama-server could fail with "Server disconnected without
  sending a response"** (HTTP 500). llama-server closes kept-alive
  connections on its own, and HFL sent the next request on one it had just
  closed: 2 of 12 streamed requests on Linux. HFL opens a new local
  connection per request now (0 of 40). Found by the local audit (E16).
- **`keep_alive: 0` sent with an alias left the model loaded.** Resident
  models are kept under their registered name (since the alias fix below),
  and the unload looked them up by the alias. Unload and eviction resolve
  aliases now (found by the local audit, D54/D55).
- **A model asked for by alias was loaded again on every switch.**
  Resident models were kept under the alias ("chat"); loading another model
  re-filed the first under its manifest name, and every later "chat" loaded
  another copy — 5 alternating requests between two aliased models made 5
  loads, ~14 s and 0.6 GB each, with memory climbing. They are kept under
  the registered name; the same 5 requests now make 2 loads, and a switch
  takes 0.05–0.1 s. A `keep_alive` sent with an alias now reaches the model.
- **Reading a GGUF's metadata took ~3 s, three to four times per load.** It
  parsed the whole header (the tokenizer's arrays included) to read six
  numbers, so a 0.5B model that loads in 0.2 s answered its first request
  in ~13 s. HFL's own header reader reads only those keys (0.08 s, same
  values) and caches them per file; it no longer needs the optional `gguf`
  package, without which the memory estimate and context sizing had no
  model data at all.

## [0.23.0] - 2026-09-29

### Added

- **Engine plugins work.** Packages registering an engine under the
  `hfl.engines` entry point are selectable with `--backend <name>` or
  `HFL_LLM_LIBRARY`; the discovery existed but no backend choice consulted
  it. A plugin cannot take a built-in engine's name. `docs/plugins.md` and
  `examples/hfl-echo-engine` (installed and served for real). TTS plugins
  are still not consulted.
- **Several GPUs: `HFL_TENSOR_SPLIT`, `HFL_MAIN_GPU`, `HFL_SPLIT_MODE`**
  (llama.cpp and llama-server) **and `HFL_TENSOR_PARALLEL_SIZE`** (vLLM).
  Unset, nothing changes: llama.cpp spreads the layers over every GPU. Not
  checked on multi-GPU hardware; checked that both llama.cpp backends take
  the options (llama-server rejects invalid values of these flags, so it
  parses them) and that a malformed value stops with the variable's name.
- **An animated demo in the README, recorded from a real `hfl run`**
  (`scripts/demo_svg.py`: a pseudo-terminal and a terminal emulator record
  the run; lines are only left out, never written, and long waits are
  shortened, as the caption says), and a comparison with downloading the
  files yourself (`hf download`, `git lfs`).
- **`docs/integrations.md`: Open WebUI, AnythingLLM, Continue, aider,
  LangChain and LiteLLM with HFL**, each recipe run for real (versions and
  what was checked are listed; LibreChat and Docker on Linux are marked not
  checked).
- **The chat page shows what is running.** The Models panel (▦) opens with
  the models loaded now — engine, memory, context, GPU layers, when each
  unloads — the machine's memory against the budget, the queue, and the disk
  the local models take. Read-only, refreshed while the panel is open.
- **Downloads are checked against the Hub's sha256.** huggingface_hub
  checks a download's size only: a file with one byte flipped on disk was
  kept as it was on the next pull (checked for real). After every pull HFL
  hashes the weights the Hub publishes a sha256 for; a mismatch is deleted
  and downloaded once more, and a second mismatch fails the pull
  (`DownloadIntegrityError`, `code: "integrity"` on `/api/pull`). Files the
  Hub gives no sha256 for are reported as not checked. `HFL_VERIFY_DOWNLOADS=0`
  skips it.
- **`hfl search` reads a query the way a person writes it.** "coding
  assistant 7b" went to the Hub as a phrase and matched five repo names (7
  downloads for the best); it now searches coding models of about 7B and
  lists Qwen2.5-Coder-7B-Instruct first. Tasks (code, vision, embedding,
  speech, transcription, reasoning, math), sizes ("7b") and "gguf" are read,
  the rest is searched as names; it prints how the query was read, and
  `--literal` searches the text as written. Sizes are labelled "Q4": what
  `hfl pull` makes by default, not the repo's download size.
- **Generation speed, time to first token and memory in `/metrics`**:
  `hfl_generation_tokens_per_second` (over the decode phase only, not
  tokens ÷ total time), `hfl_time_to_first_token_ms` (streams),
  `hfl_models_loaded`, `hfl_models_memory_bytes` and the machine's memory
  and budget (`hfl_memory_*`, for a local caller only, as in `/api/ps`).
  Every metric is described in `docs/metrics.md`.
- **`/api/ps` names the engine running each model** (`details.engine`:
  `llama.cpp`, `llama-server`, `MLX`, `Transformers`, `vLLM`), beside the
  existing `acceleration` and `context_size`. Ollama clients ignore it.
- `scripts/platform_check.py --hfl <executable> --expect-backend <engine>`:
  the same end-to-end check against a PyInstaller executable, failing when
  another engine served the model.

### Fixed

- **`hfl serve --tray` on a Linux with no desktop session** (a server, SSH,
  a container) was a traceback from the tray library; it now says a
  desktop session is needed and exits.
- **Tool calls written with doubled braces arrived as text.** Qwen2.5-Coder's
  own GGUF template shows the call as `{{"name": ..., "arguments": ...}}`
  and the model copies it; the loose parser gave up on the first block that
  was not JSON. Measured with Open WebUI's request: 4 of 10 replies came
  back as text instead of a call, 0 of 20 after the fix.
- **`/api/ps` gave no `expires_at` for a model loaded by an alias**: the
  deadline is kept under the name the request used, and `/api/ps` looked it
  up by the manifest's name. Ollama clients showed such a model as never
  unloading.
- **The release executables and the macOS DMG could not run any model.**
  llama.cpp was not in the executables at all, and where it was installed
  (DMG, MSI) PyInstaller left out its native libraries, so every chat was a
  500. All three now build from `hfl.spec`, which bundles llama.cpp (and
  `hf_xet`, for Xet downloads), and each release workflow runs a model with
  the built executable before shipping it.
- **`hfl-macos-x86_64` was an Apple Silicon binary**: it was built on
  `macos-latest`, which is arm64. It is built on an Intel runner now, and
  every executable's architecture is checked.
- **Executables could not start llama-server or `hfl launch`'s server**:
  they ran `hfl -m …`, which only a Python interpreter understands.
- **A one-file executable killed with SIGKILL left `hfl serve` running**
  (port bound, models in memory): the program now stops when its launcher is
  gone.
- A llama-cpp-python whose native library does not load (missing, or built
  for another CPU) is a clear 501 with the reason, not an opaque 500.

### Changed

- **huggingface_hub back to `<2.0`** (0.22.1 allowed 2.x). HFL runs on hub
  2.0, but tokenizers, transformers, diffusers and sentence-transformers
  still require 1.x, and allowing 2.0 made `pip install hfl[stt]` resolve
  tokenizers 0.13.3, which has no wheel for Python 3.12 and needs a Rust
  compiler. HFL's own 2.x support (download retries under httpx2) stays.
- **uvicorn up to 0.54** (`<0.55`). Its changes are to the experimental,
  opt-in HTTP/2 server, which HFL does not use; every API route checked over
  a real server gives the same result on 0.53 and 0.54.

## [0.22.1] - 2026-09-28

### Changed

- **huggingface_hub 2.x is accepted** (`>=1.5.0,<3.0`, was `<2.0`), and
  uvicorn up to 0.53. Hub 2.0 moved its HTTP stack to httpx2; HFL was run on
  it: the test suite, the Hub timeouts against an unreachable address,
  offline detection, and pulling, serving, searching and discovering models.
  transformers, tokenizers, diffusers and sentence-transformers still require
  hub 1.x, so installs with those extras keep 1.x.

### Fixed

- **Download retries under huggingface_hub 2.x.** A transport failure is
  retried again: 2.x raises httpx2's errors, and only httpx's were caught.

- **llama.cpp models failed to load in a Linux `hfl[all]` install.** Every
  load stopped with "property 'stream' of '_StderrHandler' object has no
  setter": `import torch` imports dill when it is installed (vLLM brings it),
  dill adds a logging handler whose stream cannot be set, and the load's
  stderr silencing tried to set it. That handler is now left alone. Where
  `llama-server` was installed, HFL switched to it and the failure went
  unseen; the Docker `all` image check caught it.

## [0.22.0] - 2026-09-28

### Added

- **Short model names: `hfl run qwen3-coder`.** A name that is neither a
  local model nor a Hub reference (`llama3.2`, `qwen3:8b`,
  `gemma3:4b-q8_0`) is looked up among the Hub's GGUF repos: ranked by
  downloads, instruct builds and the usual quantizers (unsloth, bartowski,
  ggml-org...) first, derivatives (abliterated, uncensored, merges...) and
  other tasks sharing the family name (ASR, rerankers, embeddings) left
  out, one build per model. The quantization comes from the repo's real
  file sizes: the one asked for, else Q4_K_M, else the next one down that
  fits this machine's GPU or memory budget. `hfl run`, `hfl pull` and
  `hfl launch` list the options and ask before downloading (`--yes` takes
  the first; without a terminal they print the `hfl pull` command instead)
  and keep the name as an alias, so it is local from then on. Over the
  Ollama API, `/api/pull {"model": "llama3.2"}` does the same and
  `/api/chat` then answers to `llama3.2` (and `qwen3:8b` to its alias
  `qwen3-8b`); a name already in use is never taken over.

- **A chat page in the browser.** Open `http://localhost:11434` (or `/ui`)
  in a browser: pick a local model and chat, with streamed replies, a stop
  button and the conversation kept in the browser. One self-contained file,
  nothing loaded from the internet, English or Spanish as the server is.
  Clients still get `{"status": "hfl is running"}` at `/`; only a
  browser's `Accept: text/html` gets the page. It carries a strict
  Content-Security-Policy (a nonce per response, connections only to this
  server) and escapes every model reply before rendering it.
  Conversations are listed on the side (newest first; open, delete; a
  drawer on a phone), each with its own model, system prompt and
  temperature (the model's own unless set). For a model that can see
  images, attach, paste or drop them; they are shown in the conversation
  and sent to the model. Everything is kept in the browser; if its storage
  fills up, conversations are kept without their images, and you are told.
  Replies render headings, lists and tables (still escaped first), code
  blocks have a Copy button, and a conversation can be saved as a Markdown
  file, made in the browser.
  Checked in Chrome with Qwen2.5-VL-7B: it read the attached image,
  answered in the language the system prompt asked for, and used the image
  again on the next turn; conversations survived a reload.
- **Parallel requests: `hfl serve --parallel N`.** The backend is still
  chosen per model; asking for parallel requests (or `--backend llama-server`,
  or `HFL_LLM_LIBRARY=llama-server`) serves each GGUF model from a
  llama.cpp `llama-server` process of its own — vision models with their
  projector (`--mmproj`), a Modelfile's LoRA adapters loaded at start;
  anything that is not GGUF keeps its usual backend — decoding several requests together in
  parallel slots (`HFL_NUM_PARALLEL`, 4 by default) that share one KV
  buffer sized to the model's context — the memory of a single-slot load.
  Each such model gets its own queue, so its requests neither wait behind
  each other nor behind another model's; every other backend keeps the
  single, serialized queue. Measured with four requests at once on
  Phi-3.5-mini on AC power: 104.1 tokens/s against 73.8 with the default
  backend (+41%), 6% behind llama-server run directly (docs/benchmarks.md). The process listens on loopback
  with a random key passed through its environment (never on the command
  line), no web UI and no `/slots`; a small guard stops it if HFL dies
  without unloading (SIGKILL, a crash). Without llama-cpp-python installed,
  GGUF models fall back to `llama-server` when it is on the PATH, GGUF
  embedding models too. LoRA adapters are applied to and removed from a
  running model by starting its llama-server again with the new set (it
  reads adapter files only at start): the change waits until no reply is
  in progress on that model, and an adapter it refuses leaves the model as
  it was. Not supported on this backend: KV snapshots. With the default
  `repeat_penalty` (1.1) its
  replies can differ from the in-process backend's; with 1.0 they matched.
  Vision verified with Qwen2.5-VL-7B over the Ollama, OpenAI and Anthropic
  APIs, and LoRA with llama.cpp's own test adapter: the same text on both
  backends.
  When a request has to wait on the default GGUF backend, the log says once
  how to serve several at once. `hfl launch --parallel N` passes the option
  to the server it starts.
- **`hfl launch claude|codex -m MODEL` opens a coding agent on a local
  model.** Claude Code talks to HFL's Anthropic API, Codex to its Responses
  API. HFL pulls the model if needed (a Hub reference works), starts a
  server on 127.0.0.1 if none is running and stops it when the agent exits,
  loads the model first (a model that does not fit is reported before the
  agent opens) and hands the agent its real context window. The agent's
  own configuration is never touched; `--print` shows the settings instead.
  Verified for real: both agents fixed a bug through a local Qwen3-Coder.
- **Ollama's preload and unload.** `/api/generate` without a prompt and
  `/api/chat` with no messages load the model and answer
  `done_reason: "load"`; with `keep_alive: 0` they unload it without
  loading it first (`"unload"`). An empty prompt used to reach llama.cpp,
  which asserted: a 500.
- **`curl URL -d '{...}'` works as in Ollama's docs.** Without
  `-H 'Content-Type: application/json'` curl labels the body a form and
  every request was refused with 422. A request without an `Origin`
  header now has its body read as JSON; a browser always sends `Origin`,
  so a web page posting a form to your server is still refused.
- **`DELETE /api/delete`, for the owner on the host only.** Ollama clients
  (Open WebUI's model manager, `ollama.delete`) can remove a model. The
  guard is the strictest HFL has: a loopback caller, never a web page, and
  no remote exception — `HFL_ALLOW_REMOTE_PULL` opens downloads, not
  deletion. A loaded model is unloaded first.
- **OpenAI's `/v1/audio/transcriptions` and `/v1/images/generations`.**
  Transcriptions take `json`, `text`, `verbose_json`, `srt` and `vtt`;
  `whisper-1` means the default local Whisper. Images come back as
  `b64_json` (`url` is refused: HFL does not host files).

- **A reproducible benchmark against Ollama and llama-server**
  (`scripts/bench_compare.py`, results in `docs/benchmarks.md`). One GGUF,
  three servers started together, interleaved rounds, a unique prefix per
  request (no cache hits) and tokens counted by the script with the model's
  own tokenizer. On an M3 Max with Phi-3.5-mini: HFL level with
  llama-server on one request and ahead of Ollama; llama-server well ahead
  with four requests at once, since HFL runs one inference at a time.

- **Tool calling for gpt-oss, DeepSeek, GLM and Hermes.** Parsers for
  gpt-oss's Harmony channels, DeepSeek's tool tokens (V3.1's spelling and
  V3 / R1's), GLM-4.5+'s `<arg_key>`/`<arg_value>` pairs (typed from the
  tool's schema) and GLM-4's `name` + JSON turns; Hermes uses Qwen's
  `<tool_call>`, now also without its closing tag. Many templates have no
  place for tools — Hermes-3's is plain ChatML, DeepSeek's render past
  calls but never the tool list — so those models never knew the tools
  existed; HFL now writes them into the system prompt in Hermes' own words
  (a paraphrase was measured to fail) and past calls and results as text.
  GLM-4-0414's template drops `role: "tool"` results, so they are passed as
  its `observation` turns. Verified end to end with real GGUFs on both GGUF
  backends — gpt-oss-20b, DeepSeek-R1-0528-Qwen3-8B, GLM-4-9B-0414,
  GLM-4.7-Flash, Hermes-3-Llama-3.2-3B, each calling the tool and then
  answering from its result, over the Ollama, OpenAI and Anthropic APIs,
  streamed and not: 30 of 30 on each backend. Before, none of the five
  called the tool on the default backend. `/api/show` lists `tools` for
  these families.

- **Embedding models from the Hub, usable end to end.** Checked with
  nomic-embed-text-v1.5, one missing link at a time: `hfl pull` refused it
  (the Hub tags most embedding models `sentence-similarity`, which HFL read
  as unsupported — nomic-embed-text, bge, e5, MiniLM alike); every GGUF was
  taken for a chat model, so `/api/embed` refused it (a GGUF's own header
  now says whether it embeds, read with no extra dependency); the vectors
  were not unit length (norms of 5 and more, where Ollama's and OpenAI's
  are 1); an 846-token input, well within the model's context, was refused
  (llama.cpp's batch of 512); and an HFL without llama-cpp-python —
  Homebrew's — could not embed with a GGUF at all: it now runs llama.cpp's
  `llama-server --embeddings`. Both ways give the same vectors (cosine
  0.999). After pulling one, `hfl pull` says how to use it (`/api/embed`),
  not `hfl run`.
- **LoRA adapters applied to a running model, for real.** `POST
  /api/lora/apply` and `/api/lora/remove` could only answer 503: the
  llama-cpp-python API they called does not exist. They now use llama.cpp's
  own adapter API on the default GGUF backend, adapters stack, and each
  change waits its turn in the model's queue instead of changing the
  weights under a reply in progress. A Modelfile's `ADAPTER` lines are all
  applied now, not only the first. Checked with llama.cpp's test adapter
  (stories15M + Shakespeare): the same text as llama-server gives with
  `--lora`, and the original text again after removing it.

- **Turning a model's reasoning off, or up, for real.** `think: false` used
  to hide the reasoning while the model still spent the time and tokens on
  it; it now reaches the chat template, on the default GGUF backend,
  llama-server, MLX and Transformers. OpenAI's `reasoning_effort` and
  Anthropic's `thinking` are accepted and do the same. Qwen3-1.7B, asked
  17 × 23 with reasoning off: 23 tokens instead of 1,500 (14 on MLX, 126 on
  llama-server), same answer. Families differ in what they can do: Qwen3,
  GLM and DeepSeek V3.1 switch it off; gpt-oss goes down to its lowest
  level (`Reasoning: low`) and up to `high`; DeepSeek-R1 always reasons. Not
  asking leaves each model's default.

- **Coding agents checked for real: `scripts/agent_check.py`.** Starts HFL
  with a model and has Claude Code (through `hfl launch`) and Codex fix a
  planted bug, each in a fresh folder, judged by running the code, not by
  the agent's word; it also flags leaked markup and a server that went
  down. With Qwen3-Coder-30B-A3B: both fixed it, clean answers, server up.
  Its first runs found the two problems under Fixed below (a crash, a stray
  marker).
- **`hfl import <file or folder>`: a model you already have, where it is.**
  For models downloaded by LM Studio, llama.cpp, `huggingface-cli` or by
  hand — a GGUF, or a folder of MLX or Hugging Face weights (`config.json`
  and `.safetensors`, with its tokenizer), served by the backend a pulled one
  would get and labelled with what its weights are (`4bit`, `BF16`), chat
  or embeddings as its config says: registered in
  place, with no copy and no server running (a Modelfile's `FROM` over the
  API still takes only files inside HFL's data folder). A folder holding one
  model works, a split model is registered by its first part whichever part
  is named, and a vision model's projector beside it is used for images.
  `hfl rm` removes the entry and keeps the file. Checked with files outside
  HFL's home: the split Qwen2.5-7B answered, the imported Qwen2.5-VL read
  the image, Qwen2.5-0.5B-Instruct as an MLX 4-bit build and as the Hub has
  it both answered on MLX, and every file was still there after `hfl rm`.
- **Per-token logprobs and `n` answers on `/v1/chat/completions`.**
  `logprobs` / `top_logprobs` (up to 20 alternatives) and `n` (up to 16),
  as OpenAI's API has them, on the default GGUF backend, llama-server and
  MLX; a backend that cannot give logprobs (Transformers, vLLM) answers
  400 instead of answering without them, and with `stream` both are
  refused for now rather than ignored. On the default backend they cost
  one row of logits per token, not llama-cpp-python's `logits_all` (about
  5 GB for an 8k context): its values equal the library's own to four
  decimals on the same model, and llama-server's for the same prompt.
  Checked with the official `openai` SDK on the three backends.
- **`previous_response_id` on `/v1/responses`.** A client can send only
  its new input and name the response it follows, as OpenAI's API allows:
  HFL supplies the conversation before it (without that response's
  `instructions`, as OpenAI does), tool results included — their calls
  are found by `call_id`. Kept in memory in this process, oldest unused
  first after 2,048 responses, each keeping only its own turn; `store:
  false` keeps one out. A conversation that lost a link — evicted, or the
  server restarted — is `previous_response_not_found`, never continued
  from part of its history. Checked with the official `openai` SDK:
  a word given in one turn answered two turns later (streamed and not), a
  tool result answered from, and the three not-found cases.
- **`/v1/messages/count_tokens`**, Anthropic's: the tokens a request
  would cost, counted as the model's backend renders and tokenizes the
  prompt (its template, tools and thinking switch), with nothing
  generated. Checked with the official `anthropic` SDK on the default GGUF
  backend, llama-server and MLX: equal to the `input_tokens` of the same
  `/v1/messages` request, with and without system prompt, tools and
  thinking. A backend that cannot count exactly answers 501, not a guess.
- **`hfl outdated`: which models have a newer version on the Hub.** Nothing
  is downloaded: the commit each model was pulled at is compared with the
  Hub's and, when it moved, the model's own files by their blob ids — a
  README edit is not an update. Says which `hfl pull` fetches the new
  files (the entry is replaced, its alias kept). Imported models, models
  pinned to a commit and models pulled before HFL recorded commits are
  named as such (no re-download suggested for those: it could be tens of GB
  for nothing). With no network every model says "could not check" and why
  — never "up to date" — and the command exits 1; once the Hub is found
  unreachable the rest are not tried, so a dead network costs one timeout.
  Checked for real with nomic-embed-text-v1.5 recorded at old commits of
  its repo, and offline (unresolvable host, blackholed host).
- **A compatibility table checked for real: `docs/compatibility.md`.**
  `scripts/compat_matrix.py` pulls a list of models and, on each backend
  that can run them, checks a plain answer, tool calling (a call and then
  an answer from its result, over the Ollama, OpenAI and Anthropic APIs,
  streamed and not), reasoning off and vision. First run: 13 families
  (Qwen3, Qwen2.5, Qwen2.5-Coder, Mistral, Phi-4-mini, Granite 3.3,
  SmolLM3, DeepSeek-R1 distill, GLM-4, gpt-oss, Qwen2.5-VL, and Qwen3 on
  MLX); every one passes everything but DeepSeek-R1-Distill-1.5B, which
  calls the tool but does not answer from its result on either backend.
  Models whose license must be accepted (Llama, Gemma) are listed, not
  accepted. The script's own checks are tested to fail on wrong answers.

- **`hfl train`: LoRA adapters trained on this machine** (Apple Silicon,
  `[mlx]`). `hfl train <model> --data data.jsonl` checks the data (mlx-lm's
  chat, completions or text JSONL; a bad row is named by its line), keeps a
  tenth for validation when there is no `valid.jsonl`, runs `mlx_lm lora` in
  a process of its own with its progress shown (iteration, loss, tok/s, peak
  memory) and registers the result as a model: the base with the adapter,
  its license carried over. Ctrl-C stops it and `--resume` continues from the
  last saved adapter; `--fuse` merges the adapter into a new model and
  `--gguf Q4_K_M` also exports that for llama.cpp. `POST /api/train` does the
  same for the owner, on the host only, with NDJSON progress. Elsewhere it
  says to train with Unsloth, Axolotl or TRL and bring the adapter with
  `ADAPTER`. The MLX engine now applies a Modelfile `ADAPTER` (it ignored
  it). Checked on Qwen2.5-0.5B-Instruct (60 iterations, 9 s, 1.7 GB peak):
  asked something only the data says, the base model declined and the
  trained, fused and GGUF models answered it.

- **Structured output on MLX and Transformers.** A response format (JSON, a
  JSON schema, a GBNF grammar) got a 400 on those backends; with the new
  `[structured]` extra (llguidance, pulled in by `[mlx]` and `[transformers]`)
  the format is enforced as a token mask, streamed or not. Checked on both:
  a schema gives complete, valid JSON; a grammar `"yes" | "no"` gives `yes`.

- **Speculative decoding (`DRAFT`) on llama-server and MLX**, not only the
  default GGUF backend: a GGUF draft or `prompt-lookup` on llama-server, an
  MLX draft with the same tokenizer on MLX. Checked: tokens accepted from the
  draft, output unchanged. No speedup is promised; it depends on the model
  and the prompt.

- **A Modelfile `TEMPLATE` formats the chat, as in Ollama** — it applied to
  `/api/generate` only. The Go-template renderer covers what Ollama's chat
  templates use (variables, `range $i, $m`, `eq`, `len`, `slice`, `printf`,
  `break`/`continue`…); on all 20 templates Ollama ships it gives the same
  prompts as Ollama's own code.

- **`/api/show` reports each model's reasoning controls** (`"thinking":
  {"values", "default"}`, as Ollama 0.34.3), read by rendering its template —
  Qwen3 thinks unless told not to, Gemma 4 only when told to. `think: "max"`
  is HFL's highest level.

- **The chat page manages models**: those on this machine (delete), a Hub
  search, and downloads with a progress bar. Downloading and deleting stay
  the owner's: the page asks for them only where the owner trusts its
  address (`HFL_ORIGINS=http://127.0.0.1:11434`) and otherwise says how.

- **`/api/pull` reports real download progress** — the size of what it
  fetches and the bytes on disk so far; every event said 0 of 0 until the
  end.

- **Web search that works: SearXNG and Exa**, tried in order
  (`HFL_WEB_SEARCH_BACKEND` takes a list), DuckDuckGo last. DuckDuckGo turns
  away every scripted client (measured: httpx, curl, its own Instant Answer
  API). `docker compose --profile search up -d` runs a SearXNG next to HFL,
  unpublished, its secret from `.env`.

- **llama-server's prompt cache can survive a reload**
  (`HFL_PROMPT_CACHE_PERSIST`, off by default; `HFL_PROMPT_CACHE_MAX_GB`):
  after an unload a long prefix was evaluated again; measured, 1860 prompt
  tokens then 1.

- **A model one backend cannot load gets another**: MLX → Transformers
  (distilgpt2), llama-cpp-python → llama-server for an architecture only the
  newer llama.cpp knows (Spark-X2.5's `spark2_5`).

- **A response format and a draft model together on MLX** (the draft was
  dropped for formatted requests): the format still holds while the draft
  model proposes tokens (16 of 16 valid, measured).

### Changed

- **No repetition penalty on a tool turn unless the client sets one.** A
  turn with tools, or answering from a tool's result, has to repeat what it
  was just given, and the default penalty (1.1) pushes against exactly
  those tokens: DeepSeek-R1-0528 8B, handed a weather result, answered
  "I cannot fulfill your request" with it and correctly without it. Such
  turns now sample with 1.0 (llama.cpp's own default); an explicit
  `repeat_penalty` is still honoured. The OpenAI and Anthropic APIs have no
  such parameter, so their tool turns always get 1.0.
- **An `/api/chat` stream sends each tool call once, complete, on the final
  chunk.** It used to re-parse the text so far and attach what it found to
  every chunk: a client collecting `tool_calls` across chunks, as Ollama's
  libraries let you, got each call several times, and cut-off ones (GLM-4.7:
  a call named `get` with no arguments).
- **`/api/show` says `vision` for a GGUF when its image projector is there**,
  whatever the name: SmolVLM was not recognised as seeing, a text-only
  Gemma-3-1B was said to. Other formats still go by family.
- **An Ollama `role: "tool"` message no longer needs a `name`.** Ollama does
  not require one, and its clients send `tool_name` (now read as the name)
  or nothing; HFL answered them 422.
- **`hfl rm` deletes only files inside HFL's models folder.** An entry
  pointing anywhere else — a GGUF of yours registered in place — loses its
  registry entry and keeps its file (you are told where). Same rule for
  `/api/delete`.

- **Converting safetensors to GGUF needs no compiler.** The first conversion
  built llama.cpp with git, cmake and a C++ toolchain: a clean install
  without them (a new user, Docker) could not use HFL's main feature. The
  converter is fetched (git, or llama.cpp's source archive) and quantizing
  uses what is there: a `llama-quantize` on the PATH (Homebrew), or
  llama-cpp-python's own quantizer. Building is the last resort.
- **An omitted `think` is the model's default**, as in Ollama: a model that
  reasons by default returns its reasoning in `message.thinking`. HFL hid it,
  and a reply whose budget went on reasoning came back empty (Qwen3-8B).
- **Requests from this machine are not rate-limited by default** (a local
  coding agent reached the 60/min limit); `HFL_RATE_LIMIT_LOCAL=true` limits
  them too.
- **`HFL_NUM_PARALLEL=1` gives llama-server one slot**; it meant "the
  default" and gave 4.
- **A load failure says why** (`ModelLoadError`, never a path), and a GGUF
  llama.cpp refuses has its architecture named; it was "Internal server
  error".

### Security

- **Speech-to-text and image generation could download any repo for any
  client.** `model` accepted a Hub repo id and the engines fetched
  whatever they were given, so a remote client could make the server
  download arbitrary repos — around the owner guard and the license check
  that protect `/api/pull`. Only the owner may fetch now; everyone else is
  served models already on disk (`local_files_only`) or told the model is
  not on this server (404).

### Fixed

- **A client that stopped a reply could crash the server.** When a stream
  was dropped mid-reply (Claude Code does; so do Open WebUI's and HFL's own
  Stop buttons), its place in the queue was released while the worker was
  still inside the model — a long prompt's prefill cannot be interrupted —
  and the next request ran on the same model at the same time:
  `llama_decode returned -3`, and under Claude Code a Metal segfault that
  took the whole server down (reproduced: two decodes at once, the next
  request failing). The default GGUF, MLX and Transformers engines now
  hold their model from the first token until a stream is closed, taken by
  the thread doing the work; the next request waits for it instead (about
  3 s in the reproduction, then 200). Claude Code and Codex then both
  finished a real task through HFL with the server up throughout.
- **A stray `<tool_call>` ended answers**: Qwen3-Coder closed its final
  message to both Claude Code and Codex with a bare opening marker, shown as
  text. A marker with nothing after it is dropped.
- **Mistral, Phi-4-mini, SmolLM3 and Qwen2.5 never called a tool on the
  default GGUF backend** (0 of 6 checks each; 6 of 6 on llama-server),
  found by the compatibility table. HFL decided what a template does with
  tools by reading it, and was wrong: Phi-4-mini's names `tools` but reads
  them off the system message, SmolLM3's takes `xml_tools` (behind a
  `{% generation %}` tag the check could not parse), Mistral's rejects a
  system message — and llama-cpp-python replaced it with a built-in format
  that silently dropped system messages, the tools with them, and HFL's BOS
  and reasoning handling. HFL now renders the template with a stand-in tool
  and system message, as llama.cpp does; puts the tools (and a client's
  system prompt) in the first user message where a template takes no
  system message; always serves the GGUF's own template; and reads a call
  in doubled braces, as Qwen2.5-7B copies them from its template, or named
  under `function`, as DeepSeek-R1-Distill writes it. All four: 6 of 6.
- **MLX models never saw their tools**: the MLX engine dropped `tools`, past
  calls and tool results, so Qwen3-1.7B-4bit answered "I don't have access
  to external tools". They reach the template now (written in, as on the
  GGUF backends, when a template has no place for them): 6 of 6 real checks
  over the Ollama, OpenAI and Anthropic APIs, streamed or not.
- **A short name could pick an unknown publisher's copy over the model's
  own**: `qwen3:1.7b` chose a copy with 3× the downloads of Qwen's, which
  declared no license (so the pull stopped at the license gate) and, one
  build per model, hid Qwen's and unsloth's. The usual publishers now come
  first.
- **A streamed reply from an MLX model reported no prompt tokens** (Ollama's
  `prompt_eval_count` was 0, `eval_count` counted chunks) and no `usage`
  on OpenAI's streamed reply. It reports what mlx-lm measured now, the
  whole prompt even when a cached prefix was reused: 37 / 40 for
  Qwen2.5-0.5B, the same as without streaming.
- **A GGUF vision model pulled from the Hub could not see images**: `hfl
  pull` fetched the weights but not the image projector (`mmproj`) beside
  them. It fetches it now (F16 first) — pull the model again to get it.
  The same pull left **split models** (`...-00001-of-00002.gguf`, how large
  models are published) half-downloaded and unloadable; it fetches every
  part now. It could also take a projector for the model when asked for a
  quantization both share, and `F16` matched `BF16` files.
- **A model created with `ADAPTER` ran without its adapter** under `hfl
  serve`, `hfl run`, `hfl serve --model` and the tray: only one of the
  load paths passed the Modelfile's adapters to the engine.
- **Images sent through the Anthropic Messages API were dropped**: an
  `image` block never reached the model, which answered about a picture
  it had not seen. Base64 images are passed on now; image URLs are refused
  (400), as for the OpenAI API.
- **Models whose chat template does not write BOS ran without it**, on both
  GGUF backends: llama-cpp-python and llama-server render a template's
  prompt without adding BOS, so Hermes-3 (plain ChatML) answered a tool
  prompt with garbage. HFL now starts such a template with BOS when the
  vocabulary wants one (on llama-server by restarting it once with a copy
  of the template, kept under `~/.hfl/templates/`).
- **`/metrics` counted only part of what happened.** Measured on a live
  server: after a model load, a streamed and a non-streamed reply of 20
  tokens each and a failed request, `hfl_model_loads_total` was 0,
  `hfl_tokens_generated_total` 20 and no error was counted. Loads, unloads
  and errors were fed by events nothing emitted, and streamed replies —
  every coding agent's — were neither counted nor traced. They are now,
  where they happen: the same run gives 1 load, 1 unload (newly exported as
  `hfl_model_unloads_total`) and every token; with `HFL_OTEL_ENABLED`, a
  streamed reply is an `inference.stream` span, checked with a local OTLP
  collector receiving it.
- **The Docker image stopped as soon as it started**, and docker-compose
  with it: since the 0.19 audit, `hfl serve` refuses to bind a network
  address with no terminal to confirm on, and in a container there never is
  one. The audit's intent stays — nothing is exposed unless someone decided
  it — with two more ways of deciding: an API key (the exposure is
  authenticated, and someone set the key) and running in a container
  (Docker, Podman, Kubernetes), where binding `0.0.0.0` reaches only the
  ports its operator published; HFL then says so and recommends a key.
  Anywhere else an unattended bind with neither is still refused, and the
  message now names both ways out. docker-compose publishes on this
  machine only (`HFL_PUBLISH=0.0.0.0` opens it to the network).
- **`HFL_API_KEY` did nothing.** docker-compose passed it, commented "to
  lock the server", and nothing read it: the server ran without a key.
  `hfl serve` reads it now, as `--api-key` — better than the flag, which
  every local user can read in `ps`. Checked in the container: 401 without
  the key or with a wrong one, 200 with it.
- **The Docker image could not run a GGUF model.** The published 0.21.0
  image (amd64 and arm64) failed to load llama.cpp: `libllama.so` needs
  `libgomp.so.1`, which the slim runtime stage lacked. And the image built
  llama.cpp for the build machine's CPU — an image could stop with
  "illegal instruction" on another, and on arm64 under Docker Desktop the
  build failed outright (gcc 12, fp16 intrinsics). llama-cpp-python now
  comes from its project's generic CPU wheels (nothing compiled; the build
  fails fast if a wheel is missing) and the runtime has OpenMP. Checked:
  `scripts/platform_check.py` passes in the image on arm64 and on x86_64.
- **Asking for another embedding model left the first one loaded** — for
  an HFL without llama-cpp-python, its llama-server process kept running —
  until HFL exited, and the server's shutdown did not unload the embedding
  model either. One is loaded at a time now, swapped with nothing running
  on it (loading and embedding share one lock, which a timed-out call keeps
  until its thread leaves the model), and shutdown unloads it. Checked for
  real: one embedding server alive across switches, none once HFL stopped.
- **`/api/generate` with `logprobs` answered 500** on the default backend
  (llama-cpp-python gives them only to a model opened with `logits_all`),
  and **`/api/chat` never returned them**. Both return each token's
  log-probability and its best alternatives now.
- **MLX sampled the same answer over and over.** Through the server, every
  request at temperature 1.2 got the same reply, and a `seed` did not make
  one reproducible: mlx-lm's compiled sampler reads the RNG state of the
  thread that imported it, requests run on worker threads, so seeding them
  did nothing. Each request now draws from a key of its own — its seed,
  or one from the OS. Checked through the server: four different answers
  to `n=4`, the same one twice for the same seed.
- **Pulling a model again dropped its alias.** The new entry replaced the
  old one without it, so every client that used the alias stopped finding
  the model. An alias is kept unless another is given.
- **A reasoning model's thinking came back as its answer on three APIs.**
  Measured with Qwen3-14B: `/v1/messages` (streamed and not), a streamed
  `/v1/chat/completions` and `/v1/responses` sent the whole `<think>` block
  as the reply's text; only `/api/chat` kept it apart. Each now sends it
  where its API puts reasoning — a `thinking` block before the text on
  `/v1/messages` when `thinking` is enabled (dropped otherwise; one sent
  back in the history is accepted and ignored), `reasoning_content` on
  `/v1/chat/completions` (as DeepSeek, vLLM and llama-server send it;
  none with `reasoning_effort: "none"`), a `reasoning` item before the
  message on `/v1/responses`, streamed and not. A reply cut by the token
  cap mid-thought is all reasoning, no answer. Checked with the official
  `anthropic` and `openai` SDKs, including sending the thinking back.
- **`reasoning.effort: "none"` on `/v1/responses` was ignored**, so a
  thinking model could not be told to stop there; `"minimal"` too. They
  are reasoning off and the lowest level now, as `reasoning_effort` is on
  `/v1/chat/completions`.
- **gpt-oss showed its whole chain of thought as the answer** on the
  default GGUF backend and on llama-server: its Harmony `analysis` channel
  reached the reply, markers included. The answer is its `final` channel
  now, streamed or not; `think=true` still gets the reasoning as
  `thinking`.
- **GLM-4 went on past its own tool call** to invent the tool's reply and
  answer from it (`<|observation|>` is not an end-of-generation token in its
  GGUFs). Tool turns stop there now, and what follows a GLM-4 call is not
  read as the model's.
- **A streamed `/api/chat` reply carried the reasoning inside the answer.**
  With `think: true` the reasoning never went to `message.thinking` as it
  does without streaming (and as Ollama streams it): gpt-oss sent its
  Harmony channels as content, DeepSeek-R1 its `<think>` block. Without
  `think`, DeepSeek-R1 still streamed its `<think>` block as content while
  the non-streamed reply had it removed. Both now match the non-streamed
  reply, whatever the chunking.
- **Tool-call markers written with special tokens never reached the
  parsers** on the default backend (Hermes' `<tool_call>`, DeepSeek's tool
  tokens): llama-cpp-python drops special tokens from the text. Requests
  with tools keep them.
- **A reply cut by `max_tokens` was reported as finished normally** without
  streaming, on the default GGUF backend and on MLX, Transformers and vLLM: OpenAI's `finish_reason`,
  Ollama's `done_reason` and Anthropic's `stop_reason` said stop instead of
  length / max_tokens, so a client could not tell it had half an answer.
- **`hfl check`, `hfl debug` and `hfl doctor` could describe the same
  machine differently.** They probed backends and accelerators with two
  separate pieces of code that had drifted apart (the same Mac was "MPS" in
  one and "Apple Metal" in another) and none looked for llama.cpp's
  `llama-server`, which `hfl serve --parallel` needs. All three now read
  one probe and keep what is their own: `check` its TTS and storage checks,
  `debug` its versions and memory, `doctor` its VRAM, power and advice.
  NVIDIA cards are found through PyTorch too when `pynvml` is missing, and
  `doctor` no longer prints llama.cpp's Metal start-up messages first — the
  silencer redirected Python's `sys.stderr` instead of file descriptor 2,
  where the C library writes.
- **Streamed replies reported chunks as tokens and 0 prompt tokens**, and
  ignored OpenAI's `stream_options.include_usage`. A chunk can carry several
  tokens (an unfinished UTF-8 character, a held-back stop sequence), so the
  counts were low. The llama.cpp and llama-server backends now count what
  a stream really cost — checked equal to the non-streaming `usage` on
  both, with emoji, a cached prompt and a reply cut by `max_tokens` — and
  every API reports it: OpenAI's usage chunk (when asked), Ollama's
  `prompt_eval_count`/`eval_count`, Anthropic's `usage`, the Responses
  envelope. An engine that cannot count keeps the old fallback, and OpenAI's
  usage chunk is then left out rather than made up.
- **Models pulled before 2026-03-18 were stuck at 4096 tokens of context.**
  Pulls used to save 4096 as the model's context, and both `hfl run` and
  the server honour a saved context before sizing it to the model and the
  machine. A 256K-context coder could not take Claude Code's first prompt
  (20K tokens). A 4096 saved before that date now means "auto"; one saved
  later came from an explicit `num_ctx` and is kept.
- **Links and images in the README were broken on PyPI**, which cannot
  resolve paths relative to the repository — the license and legal notices
  among them. They point to GitHub now.
- **`/api/ps` listed a model twice when it was loaded by an alias** — once
  with its estimated footprint, once with its file size.
- **The official `ollama` Python library listed every model as `None`.**
  `/api/tags` sent `name` but not `model`, the field the library reads.
  Found by running the `ollama`, `openai` and `anthropic` SDKs against a
  live server: 18 of 18 checks pass now (chat, streaming, tools,
  Responses, copy and delete).
- **An image or a transcription froze the whole server.** The load and
  the inference ran on the event loop, so nothing — `/healthz` included —
  answered until they finished. They run in a worker thread now.
- **Qwen3-Coder's tool calls came back as text.** Its template emits
  `<function=NAME><parameter=KEY>…` instead of JSON; clients (Claude Code
  among them) got the markup and never ran the tool. It is parsed now,
  values typed from each tool's schema and code kept byte for byte. A model
  whose name hides its family (an alias like `coder`) has every native
  tool-call format tried when the request carries tools.
- **Codex could not work through `/v1/responses`.** The stream carried only
  `response.created` and `response.completed`; agents build the turn from
  the `response.output_item.*` events, so every turn read as empty. The
  stream now has the full item grammar (message and function-call items,
  text and argument deltas, `sequence_number`). Tool history sent back as
  `function_call` / `function_call_output` items reaches the model — it
  used to arrive as empty user messages — flat Responses tool definitions
  are converted for the chat template, hosted tools (`web_search`, ...) are
  dropped, and the `developer` role maps to `system`. Verified with Codex
  0.156.1 fixing a bug through a local Qwen3-Coder.

- **Found by the local audit** (every CLI command, route, extra, variable and
  engine run for real):
  - A created model's `SYSTEM`, `PARAMETER` and `TEMPLATE` did nothing at
    inference; they apply on every API now, with Ollama's precedence. `DRAFT`
    broke `create` mid-stream while `hfl create` reported success.
  - `show --template` was empty for every pulled model.
  - `hfl lora` and `hfl snapshot` changed a model of their own in the CLI
    process; they act on the running server.
  - `/api/generate` with `format` answered prose; MLX and Transformers
    ignored formats (now enforced, see above).
  - A request past `HFL_GENERATION_TIMEOUT` got its 504 while the generation
    ran on, holding the model; it is cancelled now on every backend
    (llama-server and vLLM by request).
  - Bark failed every synthesis under transformers 5; `[coqui]` installed
    but did not import.
  - `hfl mcp serve` died at start (the MCP 2.x SDK); `HFL_MCP_AUTOLOAD`,
    `HFL_PORT`/`OLLAMA_PORT` for the client commands and
    `OLLAMA_KV_CACHE_TYPE` did nothing; a non-numeric setting crashed every
    command.
  - `hfl stop <alias>` said a loaded model was not loaded; `hfl verify` and
    `hfl bench` on a missing model printed a traceback; `/api/benchmark`
    without streaming returned no figures; `hfl help --extras` listed 9 of
    16 extras; `compliance-report --format pdf` wrote nothing and said it
    had.
  - The chat page offered embedding and speech models, and defaulted to one.
  - Safetensors without MLX or CUDA were sent to llama.cpp (a 500).
  - Pulling a model again dropped its alias.
- **A running server did not see a model another process pulled** (or one
  pulled through its own API) until restart: "Model not found".
- **Leaving with a model loaded aborted the process**
  (`GGML_ASSERT([rsets->data count] == 0)`), the tray included on quit.
- **`hfl help --extras` crashed on a Linux without a display** (it imported
  pystray to check it was installed).
- Every variable the code reads is documented, and only those (13 were
  missing; one documented variable was read by nothing).

- **`pip install 'hfl[all]'` failed on Linux** (building vLLM 0.6.5 from
  source): HFL capped `mcp` below 2 and `llguidance` at 1.8+, both of which
  vLLM 0.30 contradicts, so the resolver fell back to a vLLM with no wheel.
  HFL now works with MCP SDK 1.x and 2.x (`hfl mcp serve` and the client:
  2.x also renamed a tool's schema field, which would have emptied every
  connected tool's parameters) and with llguidance 1.7 and 1.8; the `[vllm]`
  extra is Linux-only, from 0.30 (wheels for x86_64 and aarch64). Checked on
  Linux arm64: `[all]` installs and imports vLLM 0.30.
- **vLLM could not load a model at all**: HFL handed the engine factory's
  result to the event loop as if it were a coroutine (TypeError on every
  real load). Checked against vLLM 0.30's API; not run (no NVIDIA here).
- **A Modelfile `TEMPLATE` got `.ThinkLevel` "medium" for `think: true`**;
  Ollama gives "" (a boolean names no level). Now identical to Ollama's own
  template code on all 20 templates it ships, `think: true` included.
- **`[mlx]` installed llguidance on Linux**: a self-referencing extra lost
  its platform marker in the wheel.
- **Transformers loads weights on one thread** (`HF_DEACTIVATE_ASYNC_LOAD`,
  unless you set it): with safetensors 0.8.0 its loader threads can deadlock
  and freeze the whole process. Seen once, not reproduced; a mitigation
  that removes the condition, no slower on the models measured.

### Internal

- **No image is published without being run first.** `docker.yml` now
  builds each architecture's image, runs `scripts/image_check.py` on it —
  its default command answering from the host, `HFL_API_KEY` enforced,
  llama.cpp loading, `scripts/platform_check.py` inside — and only then
  pushes and signs it. Run on the published 0.21.0 image, the check fails
  all four; on the fixed one it passes.

- **HFL checked on a platform for real: `scripts/platform_check.py`**, and
  a manual workflow (`platform-check.yml`) that runs it on Linux x86_64,
  Linux arm64 and Windows with llama.cpp's own CPU wheels. It passes on
  macOS arm64 with llama-cpp-python and without it; the workflow has not
  run yet.

- **Code that did nothing, removed.** The event listeners meant to feed
  the metrics (nothing emitted their events; the metrics are recorded where
  things happen now), and two rate limiters no server ever used — one
  shared through SQLite (HFL is one process by design), one per model (the
  per-model queues already bound that) — with the docstring that said the
  SQLite one was used for distributed deployments.

- **A Windows test job** (`windows-tests.yml`, manual like every workflow):
  the suite had never run on Windows. Tests that need POSIX (the fake
  llama-server run through its shebang, symlinks) skip there. Not run yet;
  CUDA remains unverified. `docs/compatibility.md` says which platform has
  what evidence.

- **Homebrew and winget packaging, ready to publish** (`packaging/`). The
  formula builds, installs, tests and audits clean from a local tap and
  depends on Homebrew's llama.cpp for GGUF; the winget manifests validate
  against the 1.9.0 schemas. The Homebrew tap workflow now takes the
  canonical PyPI url and sha256 from PyPI's API and leaves the resources
  alone. Publishing (the tap repository, the winget-pkgs PR) is the
  maintainer's step.
- **The test suite no longer writes to the real `~/.hfl`.** Isolation was
  opt-in, and five modelfile tests registered fake models in the
  developer's own registry (they showed up in `hfl list`). The whole
  session now runs with `HFL_HOME` in a throwaway directory.
- **The local audit, runnable from any fork** (`audit/`): every CLI command,
  API route, install extra, environment variable, engine and install form
  against a real install, with small Apache-2.0/MIT models; OK / ROTO / NO
  COMPROBABLE AQUÍ / REQUIERE PERMISO with the evidence. `audit/linux/`
  runs it in a Linux container, `audit/watchdog.py` bounds a long run, and
  `audit/sweep.py` pulls the Hub's most downloaded open text models and asks
  each a question (29 of 30 ran; the 30th is a draft head, not a model).
- Not fixed, not reproduced: once, a server froze inside safetensors_rust
  0.8.0 while Transformers loaded a model (a GIL/OnceLock deadlock between
  its loader threads); not again in about 20,000 loads.

## [0.21.0] - 2026-09-24

### Changed — read these before upgrading

- **Several models stay loaded at once.** A request for another model no
  longer unloads the current one. HFL keeps every model that fits under
  `HFL_MEMORY_BUDGET` — the share of total RAM in use after a load, other
  programs included (default `85`). When a load does not fit, idle models
  are unloaded least-recently-used first; a model serving a request is
  never unloaded (the load waits, then answers 503); a model that cannot
  fit even alone is refused with the numbers (HTTP 507) before anything is
  unloaded. With an NVIDIA GPU the model must also fit the card's memory
  (read through `nvidia-smi`); a GPU whose memory cannot be read keeps one
  model at a time.
- **`keep_alive` is enforced.** It was recorded and shown by `/api/ps` as
  `expires_at` but never applied. A model idle past it (default `5m`,
  `HFL_KEEP_ALIVE` / `OLLAMA_KEEP_ALIVE`) and not in use is now unloaded.
  The clock restarts on every request and when it ends, so a model in use
  never expires between turns. An explicit `keep_alive` is remembered per
  model; `-1` never expires; an unreadable default falls back to `5m`.
- **`HFL_MAX_LOADED_MODELS` / `OLLAMA_MAX_LOADED_MODELS`** is now an
  optional ceiling on the number of models, `0` (none) by default. It was
  previously read and ignored.
- **Loads of different models run one at a time**, so two cannot both
  spend the same free memory.
- **Audit log actor labels** for remote API keys change at every restart
  (a keyed digest; see Security).
- **Seven settings that did nothing were removed**: `queue_enabled`
  (`HFL_QUEUE_ENABLED`), `download_timeout`, `conversion_timeout`,
  `registry_sqlite_busy_timeout` (`HFL_REGISTRY_SQLITE_TIMEOUT`),
  `default_tts_sample_rate`, `default_tts_format`, `api_request_timeout`.
  None was ever applied.

### Added

- **One command from the Hub**: `hfl run hf.co/org/model:Q4_K_M` (the
  `hf.co/` prefix is optional) pulls the model if it is not on the machine
  — license check included — and opens it; a copy already on disk is used
  without touching the network. `hfl serve --model <reference>` does the
  same before starting, and the API accepts the reference as a model name
  (mapped to the local copy; the server never pulls by itself, and a
  `@revision` is rejected there). `hfl pull` accepts the `hf.co/` prefix.
- **`hfl tts` and `hfl speak` are back.** They had been disabled and then
  removed from the CLI while the README still listed them; they now run on
  the current engines (Bark, SpeechT5, Coqui), accept Hub references like
  `hfl run`, check memory first, and `speak` falls back to the system player
  (afplay, aplay, paplay) when `hfl[audio]` is not installed.
- Memory reporting: every load logs memory in use now and after;
  `/api/ps` adds a `memory` summary (and `memory.gpu`); `hfl ps` prints it;
  `hfl run`, `hfl serve --model` and the tray say what a load will take
  and refuse, before reading weights, a model that cannot fit.
- MLX prompt cache (`LRUPromptCache`): a follow-up chat turn evaluates only
  its new tokens. Measured on Qwen2.5-0.5B-4bit, a ~1 550-token chat:
  prefill 180 ms → 20–27 ms from turn 2, output identical. Capped by
  `HFL_MLX_PROMPT_CACHE_BYTES` (default 2 GiB, `0` disables).
- `hfl run <model> --session <name>` and `hfl sessions list|show|rm`.
- `hfl serve --sandbox <mode>` / `HFL_SANDBOX`, applied before the server
  starts.
- `hfl verify` checks model signatures (ed25519) instead of reporting
  every manifest as unsigned.
- Audit events from every privileged operation; OpenTelemetry spans at
  startup and around every inference (with the `otel` extra).
- `/api/embed` honours the `pooling` field (mean / cls / last); it was
  accepted and ignored.
- `/api/embeddings` announces its deprecation (RFC 8594 headers) in
  favour of `/api/embed`.
- A log line on Apple Silicon when an MLX build of a GGUF model may be
  faster.

### Fixed

- **`/api/pull` of a repo that does not exist answered 500** and logged a
  traceback (already so in 0.20.0). It now answers 404 `not_found`, and a
  gated repo answers 403 `gated` with how to get access; the streaming
  response ends with the same `code`.
- **Hub calls could hang forever** on a network that drops packets
  (captive portal, dead VPN): `huggingface_hub` sends `timeout=None`.
  Every Hub call is now bounded; `hfl search`, `hfl pull`, `/api/pull`,
  `/api/pull/smart` and `/api/discover` end in seconds.
- **Offline is reported as offline**: "cannot reach huggingface.co", HTTP
  503, instead of raw socket errors, a 500, or a false "no file sizes".
- **Model size estimates for Mixture-of-Experts repos**: names like
  `Qwen3-30B-A3B` were read by their active count (4.3x–57x too small at
  Q4_K_M across the measured repos), and later `Qwen1.5-MoE-A2.7B`, `Hunyuan-A13B`,
  `Llama-4-*-17B-16E/128E` and `2.4T-A95B` totals. Verified against 26
  repos' Hub metadata; a name never yields a total below the real one.
- **MLX kept a model's memory after unload** (16.7 GB of a 17 GB model);
  transformers kept the MPS cache. Both now return it.
- `HFL_STREAM_QUEUE_GET_TIMEOUT` was never read; a wedged producer made a
  stream wait forever.
- `hfl config` / `hfl debug` printed `[bold]` markup literally; `hfl
  config` showed a timeout that nothing applied.
- A possible deadlock when several models were unloaded concurrently on a
  multi-slot backend (vLLM).
- MLX and other safetensors models kept as is were registered with the
  requested GGUF quantization in their name and label
  (`...-4bit-q4_k_m`, `Q4_K_M`); only GGUF results carry a label now.
  Models already registered keep their names.
- **`hfl search`**: `--gguf` and `--min-params` / `--max-params` filtered only
  the first `--limit` results, so `hfl search qwen3 --gguf --max-params 8` found
  nothing while dozens of such repos exist; GGUF is now filtered by the Hub and
  size filters look through a wider window. A model on the last page — or in a
  search that fit on one page — could not be picked; every page now accepts
  0–9. Sizes are total parameters (Llama 4 Scout was shown as 17B, not 108.6B).
  Without a raw keyboard, a typed number now selects too.
- `hfl serve --model` with a name that resolves to nothing now exits with
  "model not found" instead of starting without it.

### Security

- With several models resident, a refused or waiting load told any client
  the host's RAM figures and — for a wait — which models other clients were
  using. Remote peers now get the outcome only (`/api/ps` omits its `memory`
  block for them too); the owner and the server log keep the detail.
- Prompt caches (the new MLX one, and llama.cpp's existing prefix reuse) make
  a request faster when someone recently sent the same prefix, which the
  response timings expose. Documented under `HFL_MLX_PROMPT_CACHE_BYTES`
  for servers shared by several people; `0` disables the MLX cache.
- The audit log labelled remote callers with a plain SHA-256 prefix of
  their API key, which let a log reader test guesses of a weak key
  offline (CodeQL `py/weak-sensitive-data-hashing`). It is now a PBKDF2
  digest salted with a per-process secret.

### Removed

- Modules nothing used: `ModelPool` (superseded by the resident set),
  `api/timeout.py` (a duplicate of `api/helpers.py`), `engine/async_wrapper`,
  `engine/observability`, `engine/failover`, `utils/circuit_breaker`.

### Internal

- Tests: 4 018 in the full development environment, coverage 90 %. Guards added for settings
  nothing reads, modules only their tests import, every outbound host,
  KV prefix reuse (measured), request timeouts, offline behaviour with
  DNS failure and with dropped packets, and a multi-model HTTP stress test.
- `scripts/ci-local.sh` covers the lint scope and the 80 % coverage floor
  the workflows enforce.

## [0.20.0] - 2026-09-22

### Security

The ten open CodeQL alerts on the repository are closed, and the sites that
share their shape but that the queries do not model were swept with them.

- **`py/path-injection` (3).** `sanitize_path` did contain the path, but with
  the check inside a `try/except` no data-flow analyser could see it. It is
  now `os.path.realpath` followed by a single `startswith` guard. The
  trailing separator on both sides is load-bearing: it rejects
  `/home/u/.hfl-evil` as a sibling of `/home/u/.hfl` while still admitting
  the base directory itself. Behaviour is unchanged — verified against the
  previous implementation over 21 cases including symlink escape.
- **`py/polynomial-redos` (1).** The `<N>B` parameter-size matcher restarted
  inside every digit of a run, and repo ids and tags come off the Hub, so an
  attacker-authored model page chose the input. Bounded: 20k digits go from
  ~8 s to 0.2 ms, with identical results over 30k fuzz inputs.
- **`py/stack-trace-exposure` (6), plus 16 more sites the query cannot see.**
  Exception text was reaching response bodies. The rule now applied
  throughout: a message HFL wrote for the caller goes out verbatim, a message
  from the OS, the Hub SDK or an inference backend does not — it goes to the
  log, and the caller gets the failing step plus a reference that joins the
  two. `GET /api/lora/{model}` and `/api/verify/{model}` carry no owner guard
  and were handing a remote user the on-disk path of the model blob.
  `tests/test_error_exposure.py` pins both halves of the rule.
- `uploader.py` claimed to mask the HuggingFace token before "either sink"
  saw it, but `logger.exception` has no filter hook and wrote it to the log
  unmasked. The traceback is now scrubbed before it is logged.

**Behaviour change an integrator notices:** error bodies on those endpoints
no longer echo the underlying exception. A client that matched on the text of
`detail` must key on the HTTP status instead.

### Added

- `InferenceEngine.supports_concurrent_inference`. `HFL_NUM_PARALLEL` /
  `OLLAMA_NUM_PARALLEL` exist for drop-in parity with Ollama, where a
  parallel slot is a separate model process. HFL runs one in-process model
  instance, and llama.cpp and Transformers-GPU each keep a single KV cache
  with no internal lock, so raising the knob let two threads interleave
  `create_chat_completion` on the same object — silently corrupted text, not
  an exception. The dispatcher is now clamped to one slot when such a backend
  is loaded, with a warning saying why. vLLM, which batches internally over a
  paged KV cache, keeps whatever the operator configured.
- `HFL_GENERATION_TIMEOUT` (default `600`) and `HFL_MODEL_LOAD_TIMEOUT`
  (default `300`, alias `OLLAMA_LOAD_TIMEOUT`). `generation_timeout` was
  hard-coded: a 70B at ~7 tok/s needs about five minutes for 2000 tokens plus
  prompt processing, so long-form generation legitimately exceeded it and
  surfaced as a 504 with no way to tune it. Both are documented in
  `docs/env-vars.md`.

### Fixed

- `tests/test_transformers_engine.py` used a bare generator as a fixture, so
  its `patch.dict` was only undone when the garbage collector happened to
  collect it — under coverage that landed inside a later test and removed
  `sys.modules["transformers"]` from under it. `scripts/ci-local.sh` was red
  on every run because of it. Now a context manager.

### Dependencies

- `fastapi` ceiling raised to `<0.142`, `uvicorn[standard]` to `<0.53`
  (verified against the top of both ranges: fastapi 0.141.1, uvicorn 0.52.4,
  starlette 1.6.0).
- `sigstore/gh-action-sigstore-python` 3.4.0 → 3.5.0.

## [0.19.0] - 2026-07-27

### Security

A full audit of the API surface (44 HTTP routes + 1 WebSocket) found 14
issues, then a second pass over the remediation itself found 3 more. All are
closed and pinned by 52 regression tests in `tests/test_security_authz.py`.
Reports live in `local/SECURITY_AUDIT_*.md`.

- **The owner/user trust boundary now covers every administrative route.**
  `require_owner()` guarded 3 of ~12; a remote peer could reach the other 8.
  Verified before the fix: `POST /api/stop` returned 200 (evicting a 44 GiB
  model), `POST /api/create` returned 200, and `/api/copy`, `/api/lora/*`,
  `/api/snapshot/*` and `/api/batch` all executed their handler. In a
  multi-consumer setup this let any client silently apply a LoRA that skewed
  every other consumer's answers. A parametrised test over `ADMIN_ROUTES`
  now fails if a new administrative route is added without a guard.
- **Unhandled exceptions no longer leak their text.** The last-resort 500
  handler returned `str(exc)` and the exception class name; a synthetic
  error carrying a filesystem path and a token-shaped string came back to
  the client verbatim. The response is now `{error, code, request_id}`, with
  `request_id` always populated so the operator can still find the full
  traceback in the log. This is the rule `routes_native` already documented
  and applied — the generic handler was the one place that broke it.
- **`agent_loop` is gated behind `HFL_ALLOW_AGENT_LOOP`.** It makes the
  server dispatch MCP tool calls, and while the operator picks which servers
  are connected, the *request* decides whether the loop runs and supplies the
  prompt that steers which tool is invoked. Refused with 403 by default, and
  checked before the model is resolved so a refusal can't double as a
  model-existence oracle.
- **Auth exemptions are exact paths, not prefixes.** uvicorn does not
  normalise `..`, so the middleware saw `/health/../api/chat` verbatim and
  skipped authentication for it; `/metricsfoo` was exempt too. Nothing was
  reachable behind those paths, but any future route under a public prefix
  would have turned it into a live bypass. The same prefix pattern was found
  and fixed in the body-limit and rate-limit middlewares during the second
  pass — fixing one instance had not fixed the class.
- **`/metrics` requires the API key** when one is configured (opt out with
  `HFL_METRICS_PUBLIC=true`). It exposes request and token volumes,
  per-endpoint counters and live queue depth.
- **Administrative routes refuse cross-origin browser calls.** The owner's
  browser is also a loopback peer, so "local == owner" had a CSRF-shaped
  hole; CORS blocked it only because the default allow-list is empty, and a
  request that does arrive was executed in full with only the response
  hidden. Requests carrying a foreign `Origin` are now refused outright.
- **Template field resolution can no longer walk Python objects.**
  Attacker-supplied templates (`template` in a chat body, `TEMPLATE` in a
  Modelfile) could do `{{ .Prompt.__class__.__mro__ }}`. There was no path
  to code execution — the grammar has no call syntax — but it was a
  disclosure primitive waiting for a richer context object.
- **`/api/transcribe` reads a bounded amount.** Exempt from the global body
  limit, it buffered the whole upload before the 100 MB check, so an
  unauthenticated caller could spill arbitrary data to the temp directory
  and then into memory.
- Smaller hardening: WebSocket API keys prefer headers over the query string
  (which leaks into proxy logs and history); `models.json` is written `0600`;
  failed authentications get a bounded per-peer backoff; `nosniff`,
  `DENY` and `no-referrer` on every response; `Pillow>=12.3.0` (13
  advisories, none reachable — `image_validator` parses headers by hand and
  never hands user bytes to PIL — but the floor closes future exposure).

### Changed

Four behaviour changes an operator will notice:

- **`hfl serve` on a public address now refuses to start without a TTY**
  unless `HFL_ACCEPT_NETWORK_EXPOSURE=true`. The confirmation prompt used to
  silently take its default under systemd/Docker/launchd — exactly where an
  accidental exposure matters most. The check also now recognises `::` and
  concrete LAN addresses, not just the literal `0.0.0.0`.
- **`HFL_HOST` / `OLLAMA_HOST` finally work for `hfl serve`.** The `--host`
  flag defaulted to the literal `127.0.0.1`, so `config.host` — which reads
  both variables, and which `docs/env-vars.md` documents — was unreachable.
  Precedence is now flag → env → loopback. Anyone who set `HFL_HOST=0.0.0.0`
  expecting it to be ignored will now actually be exposed (with a warning).
- **Third-party web UIs must be allow-listed for administrative calls.**
  Browsers send `Origin` on same-origin POSTs too, so a UI such as Open
  WebUI will get 403 when pulling a model until its origin is added to
  `HFL_ORIGINS`. Non-browser clients (CLI, SDK, containers) send no `Origin`
  and are unaffected.
- **`/metrics` is authenticated** when an API key is set (see above).

### Fixed

- `docs/apple-silicon-and-docker-clients.md` recommended `HFL_HOST=0.0.0.0`
  for containerised clients. It was wrong twice over: unnecessary on macOS,
  where Docker Desktop proxies `host.docker.internal` so container traffic
  arrives as loopback, and inert anyway because `hfl serve` ignored the
  variable.
- `server.py`'s module docstring advertised a `DELETE /api/delete` route
  that does not exist. Deletion is deliberately CLI-only.

## [0.18.2] - 2026-07-27

### Fixed

- **`prompt_eval_duration` / `eval_duration` were derived, not measured.**
  Both were produced by splitting total wall-clock in proportion to the
  token counts, which assumes prefill and generation run at the same
  tokens/second. They differ by roughly an order of magnitude, so the split
  was wrong by that much whenever a prompt was large. On a real 72B request
  — 4161-token prompt, 250 generated, 99 s total — it attributed 94 % of the
  time to the prompt and reported generation at **44.8 tok/s** on hardware
  whose memory-bandwidth ceiling is about 9 tok/s. llama.cpp measures both
  phases properly (`llama_perf_context`); HFL now resets those counters
  before each generation and reads them afterwards. The same request then
  reports 69 tok/s prefill and 7.2 tok/s generation, which is coherent.
  The old estimate remains as a fallback for backends that expose no
  counters, and is documented as approximate.

  This matters beyond cosmetics: these fields are what Ollama clients use to
  compute throughput, and 0.18.1's new per-request log line was built on
  them — so it was confidently reporting impossible numbers.

## [0.18.1] - 2026-07-27

### Fixed

- **A client that varies `num_ctx` no longer thrashes the model.** 0.17.0
  made any difference between the requested and the resident context force a
  reload; a resident window that is *larger* than the request already serves
  it. On a live server this cost 16 reloads across 86 requests against a
  44 GiB model — six of them shrinks (32768→8192 and friends) and therefore
  pure waste. Every reload evicts the weights and discards the KV cache, so
  the next request re-prefills its whole prompt from scratch. Only growing
  the window reloads now; `ensure_llm_loaded`'s in-lock re-check applies the
  same rule so a concurrent request can't undo it.
- **`hfl_tokens_generated_total` and `hfl_tokens_input_total` were always
  `0`.** The counters, their Prometheus export and the event listener that
  feeds them all existed, but the only emitter of `GENERATION_COMPLETED`
  lives in `EngineObserver`, which is wired to nothing — so a server that
  had served 65 inferences still reported zero tokens. Accounting now
  happens in `run_dispatched`, the single choke point every non-streaming
  inference already passes through, independent of that dormant path.

### Added

- **Per-request throughput logging**, at INFO:

      chat throughput: prompt 3021 tok in 32.4s (93.2 tok/s) ·
      generated 264 tok in 29.0s (9.1 tok/s) · 61.4s total

  Without the split, a 61 s request is indistinguishable between "550 tokens
  at 9 tok/s" and "32 s spent reading the prompt, then 264 tokens" — and a
  client computing tokens ÷ wall-clock sees ~4 tok/s in the second case
  while generation is in fact running at full hardware speed. The two have
  entirely different remedies, so the server now states which one it is.

## [0.18.0] - 2026-07-26

### Added

- **The server now says what hardware it is using.** After every llama.cpp
  load it logs one INFO line — `Acceleration: MTL0 (Apple M3 Max) · 81/81
  layers on GPU · 44.2 GiB in MTL0 buffers` — and `GET /api/ps` carries the
  same string plus `context_size` in each model's `details` (extra keys on
  top of Ollama's schema, so existing clients are unaffected). Previously
  `load()` wrapped the Llama constructor in a stderr suppressor, so a fully
  Metal-accelerated load and a CPU-only one produced byte-identical output
  and the only way to tell them apart was to re-run with `verbose=True`.
  Capture works by swapping ggml's global log callback for the duration of
  the load rather than redirecting the file descriptor: with `verbose=False`
  llama-cpp-python drops INFO lines inside its own callback before they
  reach stderr, and raising that logger's level does not help because
  `Llama.__init__` calls `set_verbose()` itself. Purely best-effort — a
  stubbed or older llama-cpp-python degrades to "unknown", never to an error.
- **Battery warning on macOS.** Apple Silicon laptops clock the GPU down on
  battery: measured on an M3 Max with Qwen3-14B Q4_K_M, 113 → 393 tok/s
  prefill and **4.7 → 38.7 tok/s generation** when plugged in. Every layer
  still reports as offloaded either way, so the symptom reads as a broken
  install. `hfl doctor` now reports the power source, and a load on battery
  logs a warning. New `hfl.engine.power` module; `InferenceEngine` gained an
  `acceleration` property (default `None` = "not reported", which is not the
  same as "no acceleration").
- **`docs/apple-silicon-and-docker-clients.md`** — running HFL on a Mac
  behind a containerized client: why HFL must stay on the host (Docker
  Desktop only passes GPUs through on Windows/WSL2), how to size the Docker
  VM so it stops competing with Metal for the shared power and memory
  budget, and the client-side settings that matter (one `num_ctx` across all
  services now that changing it reloads the model, `keep_alive`, honouring
  429/`Retry-After`).

## [0.17.0] - 2026-07-26

### Fixed

- **Large models could not be loaded through the server at all.** A 72B
  Q4_K_M (44 GiB of weights) on a 128 GB Apple Silicon host failed every
  `/api/chat` request with `Insufficient memory: the model requires
  ~124.2GB`. The context auto-sizer picked `num_ctx` from the *machine*
  alone — the VRAM tier maps ≥48 GB to 262144 tokens — with no regard for
  how much memory the weights already claim, nor for the context the
  model actually advertises. 262144 tokens of fp16 KV cache for that
  layout is 80 GiB on top of 44 GiB of weights. An auto-selected context
  is now clamped twice: to the model's advertised `context_length`, and
  then, halving until it fits, to what is left after the weights. On the
  model above this resolves `262144 → 131072 → 65536` and the model
  loads. An explicit `n_ctx=` / `--ctx` is never clamped.
- **`options.num_ctx` was silently ignored.** The Ollama converter never
  read it and the API loader never received one, so the documented escape
  hatch for exactly the failure above was a no-op. It is now honoured on
  `/api/chat` and `/api/generate`, and — matching Ollama, where `num_ctx`
  is a load-time parameter — a value that differs from the resident
  engine's context triggers a reload. Non-numeric or non-positive values
  fall through to the normal resolution instead of failing the request.
- **The CLI and the server disagreed about the same model.** `hfl run`
  honours `manifest.context_length` via `load_llm_sync`; the server path
  ignored it and passed 0 (auto-detect). The same model therefore loaded
  from the CLI and 500'd from the server. The API loader now resolves the
  context as: `options.num_ctx` → `--ctx` → manifest → auto.
- **Switching or reloading a model reported a false OOM.** The single
  model slot loads the new engine *before* retiring the old one, so the
  llama.cpp preflight measured free memory with the outgoing model still
  resident — "requires ~49.2GB but only 49.5GB are available" while a
  47 GB model was loaded. The resident model is now evicted before the
  replacement is allocated (as Ollama does), via `set_llm_engine(None,
  None)` so the dispatcher drain and pinned-engine deferral still apply.

### Changed

- **Out-of-memory errors say what to do about it.** The message now
  breaks the estimate into weights vs KV cache and distinguishes the two
  cases: when the weights fit and only the context blew the budget it
  names a context that *does* work (`retry with num_ctx=65536`, plus the
  `--ctx` / `HFL_DEFAULT_CTX_SIZE` / `HFL_KV_CACHE_TYPE=q8_0`
  equivalents); when the weights alone exceed available memory it says
  plainly that no context size can help. `OutOfMemoryError` gained the
  optional `weights_gb`, `n_ctx` and `fitting_ctx` fields.
- **`InferenceEngine.context_size`** — new property on the engine ABC
  (default `0`, "not tracked"), implemented by `LlamaCppEngine` from the
  context llama.cpp actually opened. `ServerState.ensure_llm_loaded`
  takes a matching `required_ctx` so a reload decision can't race the
  per-model lock. Backends that report `0` are never reloaded on this
  account.

## [0.16.2] - 2026-07-22

### Fixed

- **Download failures no longer masquerade as network timeouts.** In
  huggingface_hub 1.x, `HfHubHTTPError` — and therefore `GatedRepoError`,
  `RepositoryNotFoundError` and every 401/403/404 — inherits from
  `OSError`, which the download retry set caught wholesale. *Permanent*
  failures were retried four times and then reported as `RetryExhausted`,
  so a gated model ("accept the license on huggingface.co") was
  indistinguishable from a flaky connection. Retry now catches only
  `httpx.TransportError` (connection/timeout/protocol), so gated, auth and
  not-found errors propagate immediately with their real message;
  `hf_hub` already retries transient 5xx/429 internally.
- **`RetryExhausted` reports its cause.** It stored the triggering
  exception in `.last_exception` but never chained it or put it in the
  message, so the only thing a user saw was "Failed after N attempts". The
  message now includes the cause and the exception is chained with
  `raise ... from`.

### Changed

- **`hfl pull` prints an actionable error instead of a traceback.** A
  gated repository now explains that HuggingFace's access control is
  separate from HFL's local license acceptance, and points at
  `huggingface.co/<repo>` plus `hfl login` / `HF_TOKEN`. A failed download
  reports its underlying cause. New i18n keys (en + es):
  `errors.gated_model`, `errors.gated_model_hint`, `errors.download_failed`.

- **The type gate was red without the `[llama]` extra.** `mypy src/hfl`
  reported `Name "_lcpp" already defined [no-redef]` in
  `engine/llama_cpp.py` whenever `llama-cpp-python` was absent — i.e. in
  every CI run, since that venv deliberately omits the extra. The KV-cache
  quantisation block annotated `_lcpp` and then bound the same name from an
  `import`; it now imports under a second name and assigns. No runtime
  change. (0.16.1 shipped with this latent: it was verified only in a dev
  venv with the backends installed.)

### Release engineering

- **`ghcr.io/<owner>/hfl:latest` pointed at the wrong image.** It resolved
  to the full `-all` build (5.6 GB compressed, amd64) instead of the slim
  one (119 MB): `docker/metadata-action`'s default `latest=auto` emits an
  extra `latest` that ignores `flavor: suffix`, so every build job raced to
  write it. `latest` is now minted in exactly one place, and the full
  variant gets its own floating `latest-all` tag.
- Dependabot updates are grouped per ecosystem; ten single-dependency PRs
  had filled the open-PR quota, which stops Dependabot evaluating that
  ecosystem at all.

_Note: 0.15.0 and 0.15.1 have been yanked on PyPI — a regression in
0.15.0's revision pinning crashed search-triggered downloads with
`quote_from_bytes() expected bytes`. Fixed in 0.15.2._

## [0.16.1] - 2026-07-21

### Fixed

- **The Windows MSI now builds.** It had never succeeded: PyInstaller
  aborted on a missing `packaging\windows\hfl.ico`, and the WiX step
  needed a `packaging\windows\LICENSE.rtf` — neither asset was ever
  committed. Both are now provided. The `light` step then surfaced a real
  authoring bug — `ICE80: 32BitComponent uses 64BitDirectory` — fixed by
  marking the component 64-bit (`Component/@Win64="yes"` + `candle -arch
  x64`), since the installer targets `ProgramFiles64Folder`. Verified
  end-to-end: a valid `x64;1033` MSI with `hfl.exe` embedded.
- **`windows-msi.yml` hardened**: locate the WiX v3 bin dir dynamically
  instead of hard-coding `WiX Toolset v3.14`; derive the version from
  `pyproject.toml` when dispatched off-tag; gate the release-attach on tag
  refs so branch test runs don't create junk releases.

_No functional changes to the `hfl` package itself over 0.16.0 — this is
a packaging/release-tooling patch so a Windows installer ships._

## [0.16.0] - 2026-07-21

### Added

- **Owner-vs-user trust boundary on the server pull path.** `pull`,
  smart-pull and `push` are administrative (owner) operations: they
  download or upload arbitrary repositories on the server host. Over the
  network they are now refused for non-loopback callers with
  `403 remote_admin_forbidden`, so a remote API *user* can no longer
  trigger arbitrary downloads or "accept" model licenses on the owner's
  behalf. Opt into remote administration with `HFL_ALLOW_REMOTE_PULL=true`
  (the API key still guards the endpoint). See `hfl.api.admin_guard`.
- **Server-side license policy for non-interactive pulls.**
  `HFL_LICENSE_POLICY` (`permissive` → `conditional` → `all`, cumulative)
  lets the owner pre-accept a license risk tier once, server-side. A pull
  whose license is outside the policy is refused with a
  `license_not_accepted` event (streaming) or `403` (non-streaming),
  before any bytes transfer; classification failures fail closed. The
  interactive CLI (`hfl pull`) keeps its per-model human prompt and is
  unaffected. Successful server pulls now also register the model with its
  license and log provenance — closing a gap where API pulls were
  untracked. Documented in `docs/env-vars.md`.

### Changed

- **`hfl rm` gains `--yes`** to skip the confirmation prompt, and `hfl
  verify` skips the tokenizer probe on GGUF models (llama.cpp bundles the
  tokenizer, so the probe was a false negative).

### Fixed

- **Multimodal support silently lost on newer llama-cpp-python.** The
  Gemma vision handler was renamed `Gemma3ChatHandler` →
  `Gemma4ChatHandler`; because it was imported alongside the other vision
  handlers in one statement, its absence raised `ImportError` and took
  *all* multimodal handlers (LLaVA, Qwen-VL, Moondream) down with it. The
  Gemma handler is now resolved dynamically (Gemma4 → Gemma3), guarded.
- **`src/hfl` is mypy-clean again under installed optional backends** —
  fixes for API drift in `llama-cpp-python`, `mlx-lm`, `torch` and
  `cryptography` type surfaces (typed locals instead of redundant casts,
  starred unpack for `mlx_lm.load`'s optional config tuple, `TYPE_CHECKING`
  guard for the optional `Llama` import). No runtime behaviour change.
- **Docker multi-arch manifest** creation failed on `latest-arm64: not
  found`; the per-arch tags are now resolved before the manifest assembles.

## [0.15.2] - 2026-07-20

### Fixed

- **Search-triggered downloads crashed** with `quote_from_bytes() expected
  bytes`. The revision-pinning feature added a `--revision` option to `pull`;
  the search flow calls `pull()` as a plain function, so that option stayed at
  its `typer.OptionInfo` sentinel (truthy, non-str) and leaked into the Hub's
  URL quoting. `resolve()` now coerces any non-string revision to `None`, and
  the internal call passes `revision=None` explicitly. Regression test added;
  verified end-to-end (search → download → run).

## [0.15.1] - 2026-07-20

### Fixed

- **Artifact builds repaired.** The Windows-MSI and macOS-DMG workflows built
  the frozen binary with a bare `pyinstaller --onefile ... main.py` (not
  `hfl.spec`), so the i18n locale JSONs were never bundled and the binary
  crashed on startup — fixed with `--collect-data hfl`. The Windows step also
  used a cmd `^` line-continuation under PowerShell (`Script file '^' does not
  exist`), now a single line. The `build-executables` release job lacked
  `contents: write`, so it 403'd creating the GitHub Release. The Docker
  workflow referenced the non-existent `sigstore/cosign-installer@v4` (pinned
  to `@v3`).

### Changed

- Dropped the "V4" feature-generation label from the README, architecture
  docs, CLI `--help` and OpenAPI summaries — its number clashed with the
  package's semver (0.15.x). Aligned all version stamps to the current release.
- Removed `LICENSE-DEPENDENCIES.md` (a stale, manually-maintained dependency
  table that duplicated the automated `license-check.yml` gate and listed a
  phantom `sse-starlette`). The no-copyleft policy is documented in
  `CONTRIBUTING.md` and enforced in CI.

## [0.15.0] - 2026-07-20

### Added

- **Revision pinning on pulls.** `hfl pull` accepts `--revision <branch|tag|commit>`
  (and the `org/name@<ref>` spec form) to fetch an exact repo state, and
  `POST /api/pull` accepts an optional `revision` field. The resolver records the
  immutable `commit_sha` the ref resolved to, and both the pinned ref and the
  commit are stored in the model manifest — a reproducible, traceable pull that
  hardens against a repo changing content between downloads (supply-chain). Also
  adds a top-level `hfl --version` flag.

### Changed

- **License: relicensed from the custom HRUL v1.0 to the Apache License 2.0.**
  hfl is now permissively OSI-approved open source. `LICENSE` now carries the
  canonical Apache-2.0 text; a `NOTICE` file was added; `pyproject.toml`
  declares `license = "Apache-2.0"` (SPDX / PEP 639); and every source file's
  SPDX header was flipped `HRUL-1.0` → `Apache-2.0`. The HRUL-specific
  `LICENSE-FAQ.md` was removed.
- The responsible-use safeguards that HRUL previously enforced as a license
  condition (license verification, provenance tracking, AI disclaimers, privacy
  protection, gating respect) are now **project norms** rather than license
  terms — documented in `DISCLAIMER.md`, `PRIVACY.md`, `NOTICE-EU-AI-ACT.md`,
  `CONTRIBUTING.md`, and the PR template. Respecting the individual licenses of
  downloaded models remains a documented expectation (see `CONTRIBUTING.md`).

## [0.14.0] - 2026-06-17

**Correctness, concurrency-safety, and operability hardening.** A deep
multi-pass audit (≈60 confirmed defects, each with a regression test) plus a
high-demand-server architecture review. The full suite grew to 3537 tests at
~89% coverage; mypy, ruff, pip-audit and gitleaks are all clean.

### Security

- **Critical data leak:** `POST /api/push` uploaded the *entire* on-disk blob
  store (every model's raw bytes) instead of the planned files — for a
  blob-backed model that meant exfiltrating every stored model to the target
  repo. Push is now scoped to exactly `plan.files`.
- **SSRF (DNS rebinding):** `web_fetch` now pins the validated IP for every hop.
- **RCE via deserialization:** KV-cache snapshots are HMAC-authenticated before
  `pickle.loads`; the snapshot write is now atomic.
- **Memory-exhaustion DoS:** `web_fetch` streams with a hard byte budget; the
  request-body limit now also covers chunked uploads with no `Content-Length`.
- Dependency floors raised above disclosed CVEs: `starlette>=1.3.1`,
  `python-multipart>=0.0.31`.

### Fixed

- **Model-lifecycle use-after-free family** on the shared, non-reentrant
  llama.cpp/transformers model: closed across hot-swap, `/api/stop`, lifespan
  shutdown, the request-timeout path, embeddings (now serialized), and
  cold-load coalescing (no more duplicate multi-GB loads → 2× VRAM/OOM).
- **API conformance** (OpenAI / Ollama / Anthropic): real Anthropic tool
  calling; per-dialect error envelopes incl. the catch-all 500; correct
  `stop_reason`/`finish_reason` and usage/timings on streaming; `/v1/responses`
  streaming routed through the dispatcher (no KV corruption / leaks); empty
  `prompt` → 400; CORS preflight no longer blocked by API-key auth.
- **Concurrency:** WebSocket producer no longer mutates an `asyncio.Queue` from
  a worker thread; `ModelPool` honours `max_models` under concurrent loads;
  vLLM aborts on disconnect; failover load is transactional; NVML serialized.
- **Engines:** MLX honours `seed`/`stop`; Llama-2 keeps the tool preamble;
  LoRA removal rolls back on detach failure; diffusers reports its real seed;
  truncated embeddings renormalized; assorted `ZeroDivisionError`/leak fixes.
- **Converter/tools:** Modelfile escape round-trip, gguf cache-lock key, dotted
  model names, bounded go-template recursion.
- `/healthz` now reports the real package version (was hardcoded `0.1.0`).

### Changed

- **Observability:** request/generation latency exported as Prometheus
  histograms (`_bucket`/`_sum`/`_count`); dispatcher 429/503 saturation
  counters exported; metric labels keyed by the matched route template
  (bounded cardinality); streaming wall-clock timeout now honours
  `config.generation_timeout`.
- **Tooling/quality:** all pre-existing mypy errors resolved; a static-analysis
  gate (mypy + ruff) added to the test suite; dependency pins tightened.
- **CI/CD:** every GitHub workflow is now `workflow_dispatch` (manual) only —
  no automatic runs on push and no auto-publish on tag.

## [0.13.0] - 2026-05-24

**Agent compatibility, security hardening, and a code-quality pass.**

### Added — OpenAI-compatible tool calling (#20, #21)

- ``POST /v1/chat/completions`` now accepts ``tools`` / ``tool_choice`` and
  emits structured ``tool_calls`` in the OpenAI wire shape (``id`` /
  ``type`` / ``function`` with a JSON-string ``arguments``, and
  ``finish_reason: "tool_calls"``), for both non-streaming and streaming
  responses, plus multi-turn ``role: tool`` round-trips. Per-family markers
  are lifted via the existing tool parser; streaming buffers tool-aware
  turns so a raw ``<tool_call>`` marker never leaks as content. This
  unblocks OpenAI-SDK / Vercel-AI-SDK agents (e.g. Terax) against
  ``/v1/chat/completions`` (previously only ``/api/chat`` parsed tools).
- ``tool_choice`` honoured to the extent a parse-based backend can:
  ``"none"`` is a hard opt-out (tools dropped, output never scanned for
  markers); ``{"type":"function","function":{"name":"X"}}`` narrows to tool
  ``X``; ``"auto"`` / ``"required"`` forward all declared tools.

### Security

- **SSRF (``web_fetch``)** — redirects are re-validated on every hop, so a
  public URL can no longer 302 the fetch onto an internal / loopback /
  cloud-metadata address (``169.254.169.254``, ``127.0.0.1``). Previously
  only the initial hostname's IPs were checked. (#23)
- **Arbitrary file load** — ``lora_path`` / Modelfile ``ADAPTER`` paths
  (``/api/lora/apply``, ``/api/create``) and ``FROM <local path>`` are now
  contained to the HFL data dir (``config.home_dir``) via
  ``security.sanitize_path``, so a request can't make the engine open
  ``/etc/passwd``, ``~/.ssh/id_rsa``, etc. Import external files via
  ``POST /api/blobs``. (#23, #24)
- **``trust_remote_code`` (RCE)** — gated behind an operator-only opt-in
  (``HFL_ALLOW_REMOTE_CODE``); an untrusted request / Modelfile can no
  longer enable execution of model-repo Python. (#23)
- Security test coverage raised on the untrusted-input validators:
  ``api.image_validator`` 79 → 99 %, ``observability.signing`` 74 → 97 %. (#22)

### Changed — Code quality

- Behaviour-preserving simplifications across the codebase
  (flake8-comprehensions / -pie / SIM / RET / PERF / RUF). (#25)
- Explicit exception chaining at 88 sites
  (``raise ... from exc`` / ``from None``) so server tracebacks keep the
  original cause instead of discarding it. (#26)
- ruff lint now enforces ``C4``, ``PIE`` and ``B904`` so these antipatterns
  can't silently regress.

---

## [0.12.2] - 2026-04-17

**Phase 18 of OLLAMA_PARITY_PLAN_V2 — Polish. Plan V2 complete.**

### Added — Session snapshot / restore (V2 row 36)

- ``hfl.core.sessions.ChatSession`` + save / load / list / delete
  helpers persist model / options / history / system under
  ``~/.hfl/sessions/<name>.json`` with atomic writes and strict
  name validation (path-traversal safe).

### Added — Sandboxed execution (V2 row 37)

- ``hfl.core.sandbox.apply_sandbox(mode)`` — ``seccomp`` on Linux
  via ``prctl(PR_SET_NO_NEW_PRIVS)`` + optional pyseccomp filter
  (blocks ``ptrace`` / ``kexec_*`` / ``reboot`` / ``unshare`` /
  ``setuid``), ``macos`` advisory hint, ``none`` no-op.
- Never raises; failures log WARNING and return an inspectable
  ``SandboxResult`` so health checks can surface the posture.

### Plan V2 status

| Phase | Release | Scope |
|---|---|---|
| 9  | 0.8.0  | Web + MCP + Docker + PyPI publish |
| 10 | 0.8.1  | Agentic (server, loop, streaming, thinking levels, parallel dispatch) |
| 11 | 0.9.0  | Runtime I (KV-cache quant, prompt cache, VRAM tiers, BOS flag, Go templates) |
| 12 | 0.9.1  | Logprobs + embedding pooling |
| 13 | 0.10.0 | MLX backend + Homebrew formula |
| 14 | 0.10.1 | Modelfile v2 (ENV / INCLUDE / CAPABILITIES) + audit log |
| 15 | 0.11.0 | /api/batch + draft_model + hfl doctor |
| 16 | 0.12.0 | Whisper transcription + image generation |
| 17 | 0.12.1 | OTEL + model signing + Windows MSI + macOS DMG |
| **18** | **0.12.2** | **Session persistence + sandbox hooks** |

**OLLAMA_PARITY_PLAN_V2 is now complete.** 40 / 40 tracked items
landed across 10 phases. Remaining V2 "non-goals" (``/api/push``,
SaaS / proprietary registry, Electron GUI, pricing metering) stay
explicitly out of scope — documented on the plan.

---

## [0.12.1] - 2026-04-17

**Phase 17 of OLLAMA_PARITY_PLAN_V2 — Enterprise scaffolding.**

### Added — OpenTelemetry tracing (V2 row 24)

- ``hfl.observability.tracing.trace_span(name, attributes)``
  context manager. No-op when disabled; OTLP/HTTP exporter when
  ``HFL_OTEL_ENABLED=true``.
- ``[otel]`` extra pulls opentelemetry-api + -sdk + -exporter.

### Added — Model signing (V2 row 38)

- ``hfl.observability.signing`` — ed25519 sign / verify over a
  canonical digest of the manifest's provenance fields.
- ``TrustRoot`` loads a JSON keyring; unknown key ids / tampered
  payloads raise ``SignatureInvalidError``.
- Supports both pynacl and cryptography backends.

### Added — Windows MSI (V2 row 30)

- ``packaging/windows/hfl.wxs`` WiX recipe + signed-MSI release
  workflow. Per-machine install, adds the install dir to PATH,
  Authenticode signing gated on secrets.

### Added — macOS notarized DMG (V2 row 31)

- ``.github/workflows/macos-dmg.yml`` builds a PyInstaller .app
  bundle, signs with Developer ID, builds the DMG with
  ``create-dmg``, submits to ``notarytool`` and staples.
- Codesign + notarisation gated on secrets.

---

## [0.12.0] - 2026-04-17

**Phase 16 of OLLAMA_PARITY_PLAN_V2 — Audio + Images.**

### Added — Whisper transcription (V2 row 16)

- ``POST /api/transcribe`` accepts multipart audio (wav/mp3/ogg,
  100 MB cap) and returns ``{text, language, duration_s, model,
  segments?}``.
- New ``WhisperEngine`` adapter prefers ``faster-whisper`` and
  falls back to ``openai-whisper``. Opt-in via
  ``pip install 'hfl[stt]'``.

### Added — Image generation (V2 row 17)

- ``POST /api/images/generate`` wraps ``diffusers`` so SDXL /
  SDXL-Turbo / FLUX / SD3 all work with one code path.
- Auto-selects CUDA / MPS / CPU + fp16 on GPU.
- Returns a base64-PNG with size / seed / duration metadata.
- Opt-in via ``pip install 'hfl[imagegen]'``.

---

## [0.11.0] - 2026-04-17

**Phase 15 of OLLAMA_PARITY_PLAN_V2 — Runtime II.** Batched
generation, draft-model plumbing, and a diagnostic CLI.

### Added — ``POST /api/batch`` (V2 row 8)

- Accepts up to 256 prompts in a single request; loads the model
  once and serialises through the existing dispatcher.
- Per-item failures don't abort the batch — they surface as
  ``{"error": "..."}`` at the matching index.

### Added — ``GenerationConfig.draft_model`` (V2 row 11)

- ``draft_model: str | None`` field wires through the engine for
  llama-cpp's speculative sampler. Engines without speculation
  silently ignore it. (Full speculative decoding lands once
  llama-cpp-python exposes a stable API surface.)

### Added — ``hfl doctor`` (V2 row 15)

- New diagnostic CLI command that probes llama-cpp (incl. GPU-
  offload flag), NVIDIA (pynvml), Apple Metal,
  AMD ROCm, and the mlx-lm / transformers / vLLM extras.
- Reads the VRAM tier from Phase 11 and prints the recommended
  ``num_ctx``.
- Synthesises actionable recommendations (missing llama-cpp,
  no accelerator detected, Apple Silicon without mlx-lm).

---

## [0.10.1] - 2026-04-17

**Phase 14 of OLLAMA_PARITY_PLAN_V2 — Modelfile v2 + audit logs.**

### Added — Modelfile ``ENV`` (V2 row 19)

- ``ENV KEY=VALUE`` lines parse into
  ``ModelfileDocument.env`` and persist on
  ``ModelManifest.env_vars``. Quoted values honour the same
  escape set as other directives.

### Added — Modelfile ``INCLUDE`` imports (V2 row 21)

- ``INCLUDE ./common.modelfile`` inlines at parse time when
  ``parse_modelfile`` is called with a ``base_path``. Cycle
  detection, depth cap of 16, relative-path resolution.

### Added — Modelfile ``CAPABILITIES`` (V2 row 22)

- ``CAPABILITIES completion,tools,vision`` captured on the
  document and persisted as
  ``manifest.declared_capabilities`` — an explicit override of
  auto-detection so authored Modelfiles stay authoritative.

### Added — Structured audit log (V2 row 27)

- New ``hfl.observability.audit`` module emits JSON-line audit
  events for every privileged operation (model create / delete /
  copy / pull / stop / load / unload, blob.upload, mcp.connect /
  disconnect, api_key.mint / revoke).
- ``HFL_AUDIT_LOG_PATH`` opt-in + ``HFL_AUDIT_LOG_MAX_BYTES`` /
  ``HFL_AUDIT_LOG_BACKUPS`` rotation controls.
- ``audit_event()`` is a cheap no-op when disabled, so call-sites
  can drop it in without guards.

---

## [0.10.0] - 2026-04-17

**Phase 13 of OLLAMA_PARITY_PLAN_V2 — Backends.** MLX on Apple
Silicon and the Homebrew tap for frictionless install.

### Added — MLX backend (V2 row 14)

- New ``hfl.engine.mlx_engine.MLXEngine`` implementing
  ``InferenceEngine`` over ``mlx-lm``. Gated on darwin-arm64 plus
  an importable SDK. Supports generate, chat, and streaming.
- New optional extra ``[mlx]`` pulls ``mlx-lm>=0.18.0`` with a
  platform marker so non-Darwin installs can't accidentally drag
  it in. Folded into ``[all]``.

### Added — Homebrew formula (V2 row 29)

- ``packaging/homebrew/hfl.rb`` formula uses
  ``virtualenv_install_with_resources`` so llama-cpp-python
  builds against the user's Homebrew python@3.12.
- ``service`` block so operators can ``brew services start hfl``.
- ``.github/workflows/homebrew.yml`` auto-patches the formula and
  opens a PR against the ``homebrew-hfl`` tap on every ``v*`` tag.

---

## [0.9.1] - 2026-04-17

**Phase 12 of OLLAMA_PARITY_PLAN_V2 — Inference features.** Two
small but high-impact additions to the inference surface.

### Added — Per-token logprobs on ``/api/generate`` (V2 row 7)

- New ``GenerationConfig.logprobs`` field; clamped to [0, 20] by
  the converter. Enabled via ``options.logprobs=N``.
- ``/api/generate`` surfaces
  ``logprobs: [{"token","logprob","top_logprobs"}, ...]`` in the
  non-streaming envelope when the engine populates them.
- llama-cpp backend wires through the ``logprobs=`` kwarg and
  normalises the parallel-array return shape into a token-major
  list so routes don't have to re-traverse.

### Added — Embedding pooling strategies (V2 row 18)

- New helper ``hfl.engine.embedding_pooling.pool(...)`` with
  ``mean`` / ``cls`` / ``last`` strategies. Numpy fast path plus
  pure-Python fallback.
- ``POST /api/embed`` accepts a ``pooling`` field in the request;
  engine-level integration for each embedding backend lands next
  to the backend it touches.

### Test & CI

- Total suite: 2800 passing, 28 skipped. Coverage ≈ 88%.

---

## [0.9.0] - 2026-04-17

**Phase 11 of OLLAMA_PARITY_PLAN_V2 — Runtime I.** Five runtime
knobs that matter the moment a model gets non-trivial.

### Added — KV cache quantisation (row 9)

- ``config.kv_cache_type`` (``HFL_KV_CACHE_TYPE``) — one of
  ``"f16"`` (default), ``"q8_0"`` (half VRAM), ``"q4_0"``
  (quarter VRAM). Propagated to llama-cpp via ``type_k`` /
  ``type_v``.

### Added — Shared-prefix prompt cache (row 10)

- New ``hfl.engine.prompt_cache.PromptPrefixCache`` LRU. Engines
  that support prefix reuse can query ``longest_prefix(tokens)``
  to skip recomputing overlap across turns. Module lands
  self-contained; the llama-cpp integration point is wired in
  subsequent commits.
- ``HFL_PROMPT_CACHE_ENABLED`` / ``HFL_PROMPT_CACHE_MAX_ENTRIES``.

### Added — VRAM-aware context sizing (row 13)

- New ``hfl.engine.vram`` module probes NVIDIA (pynvml),
  Apple Metal (torch.mps + sysctl fallback) and AMD ROCm
  (``/sys/class/drm``) then picks ``num_ctx`` from Ollama's
  ladder: ``< 24 GiB → 4 096``, ``24–48 GiB → 32 768``,
  ``≥ 48 GiB → 262 144``.
- ``HFL_VRAM_OVERRIDE_GIB`` short-circuits for containers /
  tests.
- LlamaCppEngine consults the ladder whenever the caller didn't
  pin ``n_ctx``.

### Added — ``tokenizer.ggml.add_bos_token`` honoured (row 39)

- Gemma 4 GGUFs ship with ``add_bos_token=false`` — their chat
  template inserts BOS explicitly, so a second insert from the
  tokeniser mis-predicts the first tokens. Engine now reads the
  flag at load time and respects it on subsequent ``tokenize()``
  calls.

### Added — Full Go-template rendering (row 23)

- New ``hfl.converter.go_template`` evaluator supports nested
  field access, ``{{ if / else / end }}``, ``{{ range / end }}``,
  string literals and ``{{- ... -}}`` whitespace trimming.
  Covers Llama 3, Gemma 4, Qwen 2.5 Modelfile templates the old
  regex substitution bailed on.
- Parse errors fall back to the literal template with a WARNING
  — never crashes generation.

### Test & CI

- Total suite: 2792 passing, 28 skipped. Coverage ≈ 88%.
- ci-local green on every commit.

---

## [0.8.1] - 2026-04-17

**Phase 10 of OLLAMA_PARITY_PLAN_V2 — Agentic.** Five items land
together so an agent stack pointed at HFL can now get the same
end-to-end behaviour it gets from Ollama.

### Added — HFL as an MCP server (row 3)

- New module ``hfl.mcp.server`` exposes four built-in tools
  (``web_search``, ``web_fetch``, ``model_list``, ``model_show``)
  over stdio and SSE.
- Tool handlers return MCP's content-part shape; ``ValueError`` is
  the bad-input contract, unexpected exceptions log via
  ``logger.exception`` and surface a curated generic error.
- ``hfl mcp serve --transport {stdio,sse} --capabilities ...`` CLI.

### Added — Native agent loop on /api/chat (row 4)

- New ``hfl.api.agent_loop`` helper. When the client sends
  ``agent_loop=true``, HFL drives the tool-use cycle: call
  model → dispatch tool calls → append ``role=tool`` results →
  re-call → repeat until final answer or ``max_iterations``
  (default 6). Every iteration appends to a replay-ready
  ``tool_trace``.
- MCP tools auto-dispatch via the Phase 9 client; other tool
  names produce an error trace entry rather than crashing the
  loop.

### Added — Parallel tool-call dispatch (row 40)

- Tool calls within the same model turn run concurrently via
  ``asyncio.gather`` inside the agent loop. "What's the weather in
  Madrid and Tokyo?" now fires both tools once instead of
  serialising them.

### Added — Streaming partial tool calls (row 5)

- ``/api/chat`` with ``stream=true`` now probes the accumulated
  text through the existing tool parser on every token. When the
  parser sees one or more (possibly partial) calls, they attach
  to the NDJSON chunk as ``message.tool_calls``. Plain-text
  streams keep ``tool_calls: null`` on intermediates as before.

### Added — Multi-level thinking (row 6)

- ``think`` now accepts either the legacy bool (``True`` →
  ``medium``) or a GPT-OSS level string (``low`` / ``medium`` /
  ``high``). Unknown values fall back to ``off`` with a warning.
- ``GenerationConfig.thinking_level`` surfaces the resolved level
  to engines; legacy ``expose_reasoning`` remains for backward
  compatibility.

### Test & CI

- Total suite: 2727 passing, 28 skipped. Coverage ≈ 88%.
- ci-local green on every commit.

---

## [0.8.0] - 2026-04-17

**Phase 9 of OLLAMA_PARITY_PLAN_V2 — Web & MCP + Docker.** First
release of the V2 plan. Closes the two most painful adoption gaps
identified in the post-0.7.0 audit: 2026 agent stacks assume
``/api/web_search`` exists, assume MCP is wired up, and assume
``docker run`` "just works".

### Added — ``POST /api/web_search`` + ``POST /api/web_fetch`` (P0)

- New module ``hfl.tools.web_search`` with a pluggable backend:
  - ``DuckDuckGoBackend`` (default, no API key, HTML scrape).
  - ``TavilyBackend`` (``TAVILY_API_KEY``).
  - ``BraveBackend`` (``BRAVE_API_KEY``).
  - ``SerpAPIBackend`` (``SERPAPI_API_KEY``).
  - Backend chosen at runtime via
    ``HFL_WEB_SEARCH_BACKEND``; unknown names warn + fall back to
    DDG.
- New module ``hfl.tools.web_fetch`` with a strict SSRF guard:
  rejects non-http(s) schemes, resolves hostnames up-front, and
  refuses private / loopback / link-local / cloud-metadata
  (``169.254.169.254``) addresses before the socket opens.
- Extraction uses stdlib ``html.parser.HTMLParser`` — no lxml /
  BeautifulSoup dependency. Title, visible text, ``<a href>``
  links.
- Response envelopes match Ollama's shape byte-for-byte so clients
  like Cline / Goose / LangChain drop in without adapters.

### Added — Model Context Protocol client (P0)

- New package ``hfl.mcp`` with an ``MCPClient`` singleton that
  manages live ``stdio://`` and ``sse://`` sessions.
- ``autoload_servers()`` reads an MCP topology from
  ``HFL_MCP_AUTOLOAD`` (JSON) at startup. Broken entries log a
  warning but never abort ``hfl serve``.
- ``POST /api/chat`` now auto-merges tools exposed by every
  connected MCP server. Tools are qualified as
  ``<server_id>__<tool_name>`` so collisions between servers are
  impossible.
- New CLI: ``hfl mcp list`` / ``hfl mcp connect`` /
  ``hfl mcp disconnect``.
- New optional dep: ``pip install 'hfl[mcp]'`` (``mcp>=1.0.0``).
  When absent, the module imports cleanly and every public call
  is a graceful no-op.

### Added — Multi-arch Docker image (P0)

- ``Dockerfile`` — two-stage build on ``python:3.12-slim``. Non-
  root user, ``tini`` as PID 1, healthcheck on ``/healthz``.
  ``HFL_EXTRAS`` build arg (default ``llama``, use ``all`` for the
  full surface).
- ``docker-compose.yml`` with bind mount to persist models.
- ``.github/workflows/docker.yml`` publishes
  ``ghcr.io/ggalancs/hfl:{version,major.minor,latest}`` on every
  ``v*`` tag, built for ``linux/amd64`` + ``linux/arm64``, signed
  keyless via cosign (OIDC identity — no private key in the repo).

### Added — PyPI Trusted Publisher workflow (P1)

- ``.github/workflows/publish-pypi.yml`` uploads the sdist + wheel
  to PyPI on every ``v*`` tag using OIDC (no long-lived token),
  with a Sigstore attestation attached to each artefact.

### Test & CI

- Total suite: 2660 passing, 28 skipped. Coverage ≈ 88%.
- ci-local green on every commit.

---

## [0.7.0] - 2026-04-17

**Phase 8 of OLLAMA_PARITY_PLAN — final phase (LoRA + MESSAGE).**
Closes the last optional item from the plan. All 8 phases are now
complete.

### Added — Modelfile ``MESSAGE`` baked-in few-shot (P3-2 part 1)

- ``/api/chat`` splices the manifest's Modelfile MESSAGE entries
  into every conversation between the system block and the live
  turn. This mirrors Ollama's Modelfile semantics: MESSAGE
  instructions are canonical few-shot exemplars, not overridable
  by the caller.
- Zero overhead for models without MESSAGE entries.

### Added — LoRA adapter support (P3-2 part 2)

- ``LlamaCppEngine.load`` accepts ``lora_paths: list[str]`` and
  forwards the first entry to llama-cpp's ``lora_path`` kwarg at
  Llama instantiation time. Additional entries log a WARNING until
  llama-cpp-python exposes a stable multi-adapter surface.
- ``load_llm_sync`` threads ``manifest.adapter_paths`` into the
  engine's load call automatically. Derived models created via
  ``POST /api/create`` from a Modelfile with ``ADAPTER`` lines
  now take effect at inference time.

### Plan status

| Phase | Release | Scope |
|---|---|---|
| 1 | 0.4.0 | ps / show / pull / stop / keep_alive |
| 2 | 0.4.1 | embeddings |
| 3 | 0.4.2 | structured outputs (GBNF, JSON Schema) |
| 4 | 0.5.0 | vision / multimodal |
| 5 | 0.5.1 | system / think / copy / ns timings |
| 6 | 0.6.0 | Modelfile + blobs + template/raw |
| 7 | 0.6.1 | context legacy + REQUIRES + CodeQL polish |
| **8** | **0.7.0** | **LoRA + MESSAGE few-shot** |

**All planned phases complete. Only ``/api/push`` remains and is a
documented non-goal — HFL is local-first and integrates with
HuggingFace Hub for distribution.**

### Test & CI

- Total suite: 2594 passing, 28 skipped. Coverage ≈ 88%.
- ci-local green on every commit.

---

## [0.6.1] - 2026-04-17

**Phase 7 of OLLAMA_PARITY_PLAN — polish.** Two small but
long-requested items land in the same release.

### Added — legacy ``context`` token array (P2-4)

- ``GenerationConfig.keep_context`` (opt-in via ``options.keep_context=true``).
- ``GenerationResult.context_tokens: list[int] | None``.
- Non-streaming ``/api/generate`` surfaces ``context`` in the
  response envelope when requested. Lets clients that pre-date
  role-tagged chat loops feed the encoded tokens back on the next
  call for multi-turn continuation.
- Default off — keeping the array in memory costs RAM most clients
  don't need.

### Added — ``REQUIRES`` version gating (P3-3)

- New module ``hfl.converter.requires_check``:
  - ``parse_requires(spec)`` accepts both bare versions (``"0.6.0"``
    → ``">=0.6.0"``) and PEP 440 specifier sets
    (``">=0.6.0,<1.0"``).
  - ``check_requires(spec, current)`` raises
    ``RequiresNotSatisfiedError`` when the running HFL fails the
    Modelfile's requirement.
- ``POST /api/create`` runs the check immediately after Modelfile
  parsing; no FROM resolution, no registry writes, no side effects
  when the gate fails. Streaming and non-streaming responses both
  surface the failure cleanly (NDJSON error event / 400 envelope).

### Security — CodeQL baseline cleared

Phase 6's PR surfaced 10 CodeQL alerts (4 net-new + 6 pre-existing).
All are now resolved:

- ``py/polynomial-redos`` in ``hfl/utils/duration.py``: rewrote the
  Go-duration regex using explicit alternation (no backtracking) plus
  a 128-character input cap as a second line of defence.
- ``py/stack-trace-exposure`` × 9 across ``routes_create.py``,
  ``routes_native.py``, ``routes_openai.py``, ``routes_anthropic.py``:
  every user-facing error path now emits a curated generic message
  and logs the traceback server-side via ``logger.exception``.

### Test & CI

- Total suite: 2578 passing, 28 skipped. Coverage ≈ 88%.
- All fixes shipped through ``feat/ollama-parity-0.4.x`` with zero
  regression.

---

## [0.6.0] - 2026-04-17

**Phase 6 of OLLAMA_PARITY_PLAN — full Modelfile support.** The
feature people asked for first: ``ollama create`` now works
byte-for-byte against HFL. Derived models can be defined
declaratively via a Modelfile, stored content-addressed via blobs,
and downloaded / templated / coerced at request time. This release
closes the last P2 gaps in Ollama REST coverage — HFL is now 16/16
on the documented endpoints.

### Added — Modelfile parser + ``/api/create`` (P2-1)

- New module ``hfl.converter.modelfile_parser``:
  - ``parse_modelfile(text) -> ModelfileDocument``: formal
    tokeniser-based parser. Recognises ``FROM``, ``PARAMETER``,
    ``TEMPLATE``, ``SYSTEM``, ``ADAPTER``, ``LICENSE``,
    ``MESSAGE``, ``REQUIRES``.
  - Triple-quoted multi-line blocks (``"""..."""``) and single-line
    quoted strings with ``\\n`` / ``\\t`` / ``\\"`` / ``\\\\``
    escapes. Parameter coercion to int / float / bool per the
    canonical Ollama taxonomy; unknown keys are preserved as
    strings.
  - ``render_modelfile_document(doc)`` round-trips parsed documents
    to deterministic text.
  - ``ModelfileParseError`` carries a 1-based ``.line`` number so
    ``/api/create`` can surface precise 400 diagnostics.
- New route ``POST /api/create``:
  - NDJSON progress stream with Ollama-parity status strings
    (``parsing modelfile`` → ``using existing layer sha256:...`` →
    ``creating model`` → ``writing manifest`` → ``success``).
  - FROM resolution supports three shapes: uploaded blob
    (``sha256:<hex>``), existing model name / alias, and local
    file path.
  - Accepts both the legacy ``modelfile`` text body and the newer
    Ollama shape of structured fields (``from``, ``system``,
    ``template``, ``license``, ``parameters``, ``adapters``,
    ``messages``, ``files``). Structured fields override Modelfile
    contents when both are present.
  - ``stream=false`` mode returns a single JSON envelope (200 on
    success, 400 on error).
- New ``ModelManifest`` fields: ``system``,
  ``default_parameters``, ``adapter_paths``, ``messages``,
  ``parent_name``, ``parent_digest``. All backwards-compatible
  with on-disk manifests from earlier versions.
- CLI: ``hfl create <name> -f path/to/Modelfile`` streams the
  server's NDJSON progress and prints each status. Matches
  ``ollama create`` flag-for-flag.

### Added — ``HEAD`` / ``POST /api/blobs/:digest`` (P2-2)

- New module ``hfl.hub.blobs`` with content-addressed storage at
  ``<home_dir>/blobs/sha256-<hex>``.
- ``write_blob_stream`` streams chunks into a temp file with a
  running SHA-256, atomically renames into place only if the
  computed digest matches. Mismatches are surfaced as 400 with the
  expected vs. computed prefixes in the error message.
- ``parse_digest`` accepts ``sha256:<hex>``, ``sha256-<hex>``, and
  bare hex; rejects anything else before ``Path.joinpath`` can see
  it (path-traversal-safe).
- ``HEAD /api/blobs/:digest`` returns 200/404/400; ``POST`` returns
  201 with an ``X-Blob-Bytes`` header on success.
- ``/api/blobs/`` is whitelisted from
  ``RequestBodyLimitMiddleware`` so multi-GB GGUFs clear the
  global text-oriented cap; the streaming hasher remains the
  authoritative size check.

### Added — ``template`` + ``raw`` per-request fields (P2-3)

- ``GenerateRequest.template``: substitutes the model's default
  chat template for this request. The llama-cpp engine does a
  conservative substitution of ``{{ .Prompt }}`` (and
  ``{{ .System }}``) so the 90% case just works without pulling
  in a full Go-template parser.
- ``GenerateRequest.raw``: bypasses all prompt shaping — neither
  the template nor the ``system`` preamble is applied. Useful for
  evaluation harnesses and manual prompt engineering.
- Both surface on ``GenerationConfig`` as
  ``template_override: str | None`` and ``raw: bool``.

### Ollama REST coverage

| # | Endpoint | Status |
|---|---|---|
| 1  | ``POST /api/generate`` | complete |
| 2  | ``POST /api/chat`` | complete |
| 3  | ``POST /api/create`` | **new** |
| 4  | ``GET /api/tags`` | complete |
| 5  | ``POST /api/show`` | complete |
| 6  | ``POST /api/copy`` | complete |
| 7  | ``DELETE /api/delete`` | complete |
| 8  | ``POST /api/pull`` | complete |
| 9  | ``POST /api/push`` | non-goal (local-first) |
| 10 | ``POST /api/embed`` | complete |
| 11 | ``GET /api/ps`` | complete |
| 12 | ``HEAD /api/blobs/:digest`` | **new** |
| 13 | ``POST /api/blobs/:digest`` | **new** |
| 14 | ``GET /api/version`` | complete |
| 15 | ``POST /api/stop`` | complete |
| 16 | ``POST /api/embeddings`` (legacy) | complete |

### Test & CI

- Tests added: 106 (53 parser + 30 blobs + 11 create + 12 template/raw).
- Total suite: 2558 passing, 28 skipped. Coverage ≈ 89%.
- No CI/CD workflows were triggered during development — the
  ``feat/ollama-parity-0.4.x`` branch is outside the ``main`` /
  ``develop`` triggers. CI fires for the first time on the PR that
  merges Phases 1-6 together.

---

## [0.5.1] - 2026-04-17

**Phase 5 of OLLAMA_PARITY_PLAN — the P1 polish items.** Three new
request fields, one new management endpoint, and real nanosecond
timings on every generation response. This is the release that
closes the gap with ``ollama-python`` for anyone keying off request
parameters (``system``, ``think``) or response metrics
(``total_duration``, ``prompt_eval_duration``, ``eval_duration``).

### Added — ``system`` on ``/api/generate`` + ``/api/chat`` (P1-1)

Override the model's default system prompt per request:

- On ``/api/generate`` the string is prepended to ``prompt`` with
  two blank lines of separation.
- On ``/api/chat`` it's inserted as the *first* message with
  ``role=system``, stacking with any other system message the
  caller already supplied (Ollama allows multiple).

### Added — ``think`` on ``/api/generate`` + ``/api/chat`` (P1-1)

Expose the model's native reasoning / chain-of-thought channel:

- ``think=False`` (default) — the Gemma-4-family channel filter
  keeps ``content`` clean; reasoning is suppressed. Unchanged
  behaviour.
- ``think=True`` — filter disabled, engine returns the raw channel
  text. The route then runs the new
  ``hfl.api.thinking.extract_thinking`` to separate reasoning
  blocks from the answer and emits them in a dedicated ``thinking``
  field on the response envelope (Ollama 2026 shape).

Recognised reasoning dialects: DeepSeek-R1 / Qwen3-Thinking
``<think>...</think>``, Gemma 4
``<|channel>thought...<channel|>`` and ``<|think>...<think|>``,
``<thinking>...</thinking>``, ``<reasoning>...</reasoning>`` (o1-
style).

### Added — ``POST /api/copy`` + ``hfl cp`` (P1-2)

Duplicate a model under a new name. The copy shares the on-disk
blob — it's a registry-level operation, not a byte copy. Status
codes match Ollama byte-for-byte: 200 on success, 404 when the
source is missing, 400 when the destination is taken.

``hfl cp <src> <dst>`` CLI mirrors ``ollama cp`` with identical
output.

### Added — ``ModelRegistry.copy(source, destination)``

Underlying primitive. Thread-safe (file lock + RLock), validates
the destination name, drops the source's alias on the copy to
avoid double-booking.

### Added — nanosecond timings on ``GenerationResult`` (P1-3)

Four new fields — ``total_duration``, ``load_duration``,
``prompt_eval_duration``, ``eval_duration`` — all in nanoseconds,
Ollama-convention. ``LlamaCppEngine.chat`` and ``generate`` now
instrument with ``time.monotonic_ns`` and apportion
prompt-eval-vs-eval time proportionally to token counts (the
llama-cpp API doesn't expose the pre-first-token delta natively).

Ollama-native routes propagate the whole block:
``total_duration``, ``load_duration``, ``prompt_eval_count``,
``prompt_eval_duration``, ``eval_count``, ``eval_duration``. Pre-
0.5.1 these fields were hard-coded to 0 — tokens/sec dashboards
now work out of the box.

### Tests (+60)

- ``tests/test_thinking.py`` (14) — every reasoning dialect
  recognised and extracted; whitespace handling; idempotent on
  clean text.
- ``tests/test_system_think_routes.py`` (12) — end-to-end
  ``system`` injection on both routes; ``think`` sets
  ``expose_reasoning``; ``thinking`` field populated when the
  model emits markers; no field added when it doesn't; passthrough
  when think=False.
- ``tests/test_routes_copy.py`` (11) — registry-level copy: new
  entry / missing source / destination collision / invalid name
  / copy-by-alias. HTTP route: 200 on success, 404 on missing
  source, 400 on conflict, 422 on empty fields.
- ``tests/test_timing_metrics.py`` (7) — defaults on
  ``GenerationResult``, ``/api/generate`` surfaces all four
  timings, ``/api/chat`` surfaces all four, sum of phases within
  5% of total, non-negativity guard.

Plus the default-case tests adjusted — existing suites that
asserted ``total_duration == 0`` no longer apply because the real
value is surfaced.

### Metrics

| | 0.5.0 | 0.5.1 |
|-|-|-|
| Tests | 2411 | 2452 (+41) |
| Ollama REST endpoints | 14/16 | 15/16 (``/api/copy`` added) |
| ``system`` override | ❌ | ✅ on generate + chat |
| ``think`` override | ❌ | ✅ with reasoning extraction |
| Response timings | hard-coded 0 | real ns from engine |

Remaining parity items: Modelfile ingestion + ``/api/create`` +
blobs, and ``/api/push`` (non-goal). Those land in 0.6.x.

## [0.5.0] - 2026-04-17 — BREAKING

**Phase 4 of OLLAMA_PARITY_PLAN — vision / multimodal.** Models like
Gemma 3, Llama 4, Qwen2-VL, LLaVA, Moondream and Pixtral can now
serve image-grounded prompts through HFL on both the Ollama-native
and OpenAI-compatible routes.

### ⚠️ Breaking: OpenAI ``content`` is now a union

``ChatCompletionMessage.content`` accepts **either** the legacy
string shape **or** OpenAI's list-of-parts shape
(``[{"type":"text","text":"..."},
{"type":"image_url","image_url":{"url":"data:image/..."}}]``). Every
existing text-only client keeps working without changes.

### Added — wire contracts

- **Ollama ``/api/chat`` messages gain ``images: list[str]``**
  (base64 or data-URI). Max 32 images per message, 20 MiB each,
  4096×4096 max dimensions.
- **OpenAI ``content: list[ContentPart]``** with ``TextContentPart``
  + ``ImageContentPart`` discriminated union. Only ``data:image/...``
  URIs are honoured — HTTP(S) URLs are rejected at the route
  boundary (SSRF guard).

### Added — validator (``hfl.api.image_validator``)

Four-gate validator, standalone-testable, no Pillow required:

1. **Size cap** (20 MiB default, configurable).
2. **Magic-byte sniffing** for PNG / JPEG / WEBP / GIF — SVG, HTML,
   executables pretending to be images are rejected.
3. **MIME whitelist** — raster formats only.
4. **Dimension parsing** via format-specific headers (PNG IHDR, JPEG
   SOF scan, WebP VP8/VP8L/VP8X, GIF screen descriptor) with a
   16-megapixel total-pixel cap that catches pathological
   aspect ratios like 8192×1.

### Added — engine support

- **``LlamaCppEngine`` vision wiring.** ``load()`` auto-detects an
  adjacent ``mmproj-*.gguf`` file and builds the right
  ``chat_handler`` (Gemma3, Qwen2.5-VL, LLaVA 1.5/1.6, Moondream).
  An explicit ``clip_model_path`` kwarg overrides the auto-scan.
  Import-fallback: on older llama-cpp-python installs without the
  ``llama_cpp.llama_chat_format`` submodule the engine logs a
  warning and loads text-only rather than crashing.
- **``_messages_to_llama_cpp``** converts ``ChatMessage.images`` into
  llama-cpp's native ``[{"type":"text"}, {"type":"image_url"}]``
  content shape, sniffs each image's MIME, and emits a correctly-
  typed ``data:`` URI — all four formats (PNG/JPEG/WEBP/GIF) are
  detected from their actual bytes.

### Added — request-to-engine translator (``hfl.api.vision``)

- ``decode_ollama_images(list[str] | None) -> list[bytes] | None``
- ``split_openai_content(str | list[ContentPart]) -> (text, images)``

Both route through ``validate_image`` so engines receive clean,
bounded bytes. Errors include the failing ``images[i]`` / 
``content[i]`` index so clients know which attachment was bad.

### Tests (+60)

- ``tests/test_image_validator.py`` (28): size gate, magic bytes
  for each supported format + SVG/HTML/ELF rejection, dimension
  caps, base64 + data-URI round-trips, configurable limits.
- ``tests/test_vision_routes.py`` (15): end-to-end on both Ollama
  ``/api/chat`` and OpenAI ``/v1/chat/completions``; image bytes
  reach the engine; multi-image ordering; invalid payload 400;
  schema cap 422; HTTP URL rejected; OpenAI text-part concatenation;
  unit tests of the split/decode helpers.
- ``tests/test_llama_cpp_vision.py`` (17): ``ChatMessage.images``
  translation, MIME-sniff-per-format, base64 round-trip, arch→handler
  dispatch (Gemma3, Gemma4, Qwen-VL, LLaVA 1.5/1.6, Moondream,
  unknown fallback), import fallback when multimodal module
  missing, end-to-end load with ``mmproj-*.gguf`` auto-detection,
  explicit ``clip_model_path`` overrides the auto-scan.

### Metrics

| | 0.4.2 | 0.5.0 |
|-|-|-|
| Tests | 2351 | 2411 (+60) |
| Coverage | ~89% | ~89% |
| Ollama message-level parity | tools + keep_alive + format | + images + content parts |
| Vision models supported | 0 | Gemma 3, Gemma 4, LLaVA 1.5/1.6, Qwen2-VL, Qwen2.5-VL, Moondream (via llama-cpp) |

Remaining parity items (system/think override, copy, Modelfile
ingestion, blobs) land in 0.5.x and 0.6.x.

## [0.4.2] - 2026-04-17

**Phase 3 of OLLAMA_PARITY_PLAN — structured outputs.** Every client
library that requests JSON-constrained generation (instructor,
LangChain OutputParsers, LlamaIndex Pydantic programs, the Anthropic
Claude SDK's ``tool_use``) now flows through HFL with zero patches.

### Added — Ollama ``format``

``POST /api/generate`` and ``POST /api/chat`` accept:

- ``format: "json"`` → free-form JSON.
- ``format: { ...JSON Schema... }`` → strict schema conformance.
- ``format: "GBNF:<body>"`` → raw GBNF grammar passthrough for
  advanced users.

The field is validated at the router boundary (depth ≤10, total
properties ≤200, regex patterns ≤1024 chars) so abusive schemas
fail fast with 400 instead of hanging the grammar compiler.

### Added — OpenAI ``response_format``

``POST /v1/chat/completions`` accepts the full OpenAI JSON-mode
envelope:

- ``{"type": "text"}`` → unconstrained.
- ``{"type": "json_object"}`` → free-form JSON.
- ``{"type": "json_schema", "json_schema": {"name": "...", "schema":
  {...}}}`` → strict schema conformance. The inner ``schema`` is
  unwrapped and validated.

### Internal

- New ``GenerationConfig.response_format`` field (``str | dict |
  None``) carries the normalised constraint from router to engine.
- ``LlamaCppEngine.chat`` maps the field to llama-cpp-python's
  native ``response_format`` (for ``json``/schema) or ``grammar``
  (for raw GBNF). Older llama-cpp versions that don't support those
  kwargs fall back gracefully — the TypeError path strips the
  kwargs and retries, so the engine still produces unconstrained
  text rather than 500ing.
- New module ``hfl.api.structured_outputs`` — normalisation for
  both Ollama and OpenAI shapes plus the depth/property/pattern
  validator. Standalone unit-testable.

### Tests

- 33 new tests across ``test_structured_outputs.py`` (schema
  validator, OpenAI/Ollama envelope normalisation) and
  ``test_routes_structured_outputs.py`` (field flows from HTTP body
  through to ``engine.chat``'s GenerationConfig).

### Metrics

| | 0.4.1 | 0.4.2 |
|-|-|-|
| Tests | 2318 | 2351 (+33) |
| Ollama ``format`` on /api/generate+/api/chat | ❌ | ✅ |
| OpenAI ``response_format`` | ❌ | ✅ |
| JSON Schema DoS guard (depth/props/patterns) | ❌ | ✅ |

Remaining parity items (P0-6 vision, Modelfile ingestion, blobs,
copy, system/think overrides, metrics) land in 0.5.x.

## [0.4.1] - 2026-04-17

**Phase 2 of OLLAMA_PARITY_PLAN is complete — embeddings are live.**
Every RAG pipeline (LangChain, LlamaIndex, ChromaDB, pgvector) that
speaks the Ollama or OpenAI embedding API can now point its base URL
at HFL and just work.

### Added — embedding endpoints

- **``POST /api/embed``** (Ollama preferred): single string or list
  of strings → ``{embeddings: [[...], ...], model, total_duration,
  load_duration, prompt_eval_count}``. Accepts ``truncate``,
  ``dimensions`` (Matryoshka), ``keep_alive``, ``options``. Input
  bounds: ≤1024 strings per batch, ≤2 MiB per string, dimensions
  1-8192.
- **``POST /api/embeddings``** (legacy alias): ``{model, prompt}``
  → ``{embedding: [...]}``. Kept for older ollama-python releases
  and some LangChain versions.
- **``POST /v1/embeddings``** (OpenAI-compatible): strict OpenAI
  envelope (``object: "list"``, ``data[].object: "embedding"``,
  ``data[].index``, ``usage.prompt_tokens``/``total_tokens``),
  supports ``encoding_format: "base64"`` via little-endian float32
  packing, accepts token-list inputs (``[int]`` / ``[[int]]``)
  with documented lossy fallback to space-separated strings.

### Added — embedding engine hierarchy

- **``hfl.engine.embedding_engine.EmbeddingEngine``** — abstract
  base with a single method: ``embed(inputs, *, truncate,
  dimensions) -> EmbeddingResult``.
- **``LlamaCppEmbeddingEngine``** — wraps llama-cpp-python with
  ``embedding=True``. Same extra, different construction mode. Auto
  native-dim detection via ``Llama.n_embd()``, char-count fallback
  for token accounting when ``tokenize`` raises.
- **``TransformersEmbeddingEngine``** — AutoModel + AutoTokenizer
  with attention-masked mean pooling and L2-normalisation, matching
  sentence-transformers defaults. Auto-selects CUDA / MPS / CPU.

### Changed

- ``SUPPORTED_MODEL_TYPES`` in ``hfl.converter.formats`` now
  includes ``ModelType.EMBEDDING``. The existing
  ``EMBEDDING_ARCHITECTURES`` table (BERT / Nomic / Jina / BGE /
  GTE / E5 / MXBAI / Stella / Arctic-Embed) now grants those models
  runnable status at ``/api/embed`` entry.

### Internal

- Embedding requests bypass the LLM dispatcher (``max_inflight=1``)
  because embeds are stateless and batchable — concurrent RAG
  queries no longer block each other.
- Model loader keeps embed engines in a dedicated ``state._embed_engine``
  slot so they don't collide with chat residency.

### Metrics

| | 0.4.0 | 0.4.1 |
|-|-|-|
| Tests | 2283 | 2318 (+35) |
| Coverage | 89.05% | 88.39% |
| Ollama REST endpoints | 10/16 | 13/16 |
| RAG frameworks working out of the box | 0 | LangChain, LlamaIndex, ChromaDB, etc. |

Remaining Ollama-parity items (P0-5 structured outputs, P0-6
vision, Modelfile ingestion, blobs, copy) land in 0.4.x and 0.5.x
releases — tracked in ``OLLAMA_PARITY_PLAN.md``.

## [0.4.0] - 2026-04-17

**Phase 1 of OLLAMA_PARITY_PLAN is complete.** HFL now speaks the
operational Ollama contract that Open WebUI, ollama-python,
LangChain and LibreChat rely on. A client pointing its
``OLLAMA_HOST`` at HFL gets the same endpoints, the same JSON
shapes, and the same CLI verbs as a real Ollama server for every
management operation (list, show, ps, pull, stop, keep_alive).

Six new REST endpoints + four new CLI commands, 78 new tests, zero
regressions on the 2137-test baseline from 0.3.5.

### Added — REST endpoints

- **``GET /api/ps``** — list running models with
  ``name``/``model``/``size``/``digest``/``details``/``expires_at``/``size_vram``.
  Reflects the server's resident LLM + TTS in the Ollama shape.
  Digest prefers ``manifest.file_hash`` and falls back to a
  deterministic hash over identity so the field is never empty.
  ``size_vram`` is sourced from ``engine.memory_used_bytes()`` when
  the backend exposes it, else from the manifest's on-disk size.
- **``POST /api/show``** — full Ollama-parity envelope:
  ``modelfile`` (rendered Modelfile text), ``parameters`` (multiline
  key/value), ``template`` (chat template), ``details``,
  ``model_info`` with GGUF-style keys (``general.architecture``,
  ``<arch>.context_length``, …), ``capabilities`` and ``license``.
  Unknown model → 404 ``ModelNotFoundError``.
- **``POST /api/pull``** — real endpoint (previously only the CLI
  had this). NDJSON progress stream matching Ollama's sequence:
  ``pulling manifest`` → ``downloading`` (with heartbeats) →
  ``verifying sha256 digest`` → ``writing manifest`` →
  ``success``. ``stream=false`` returns a single JSON envelope;
  errors collapse to ``{"status":"error","error":"..."}``.
- **``POST /api/stop``** — graceful unload by name, or for all
  resident engines when ``model`` is omitted. Unload runs in a
  background task so the HTTP response is not gated on teardown.
  Idempotent (second stop returns ``{"status":"not_loaded"}``);
  clears the keep_alive deadline as a side effect.

### Added — request fields

- ``keep_alive`` on ``/api/generate`` and ``/api/chat``. Accepts
  every Ollama-compatible form: ``"5m"``, ``"30s"``, ``"1h30m"``,
  raw numbers (``10`` / ``10.0``), ``0`` (unload after this request),
  ``-1`` (keep loaded indefinitely), ``null`` (default). Malformed
  values fail fast with 400 before the dispatcher is engaged.
  ``keep_alive=0`` schedules a background unload via
  ``state.cleanup`` so the event loop stays responsive.
  ``/api/ps``'s ``expires_at`` field (R13) lights up from the
  resulting deadline.

### Added — CLI

- ``hfl ps`` — NAME / ID / SIZE / PROCESSOR / UNTIL table,
  column-for-column parity with ``ollama ps``.
- ``hfl show <model>`` — summary panel with architecture,
  parameters, quantization, format, context, size, capabilities,
  license. Flags ``--modelfile`` / ``--parameters`` / ``--template``
  / ``--license`` scope the output to a single section, like
  ``ollama show --<section>``.
- ``hfl stop [model]`` — unload one model, or everything when the
  argument is omitted. Connects to the running server over HTTP;
  helpful error when the server is not up.

### Added — capability detector

- ``src/hfl/models/capabilities.py`` maps a manifest to Ollama's
  taxonomy: ``completion``, ``tools``, ``insert``, ``vision``,
  ``embedding``, ``thinking``. Parametrised tests cover 30+ real
  model names across the Qwen, Llama, Mistral, Gemma (2/3/4),
  Mixtral, LLaVA, Gemma-3 multimodal, Pixtral, Nomic, BGE, Jina,
  E5, DeepSeek-R1 and GPT-OSS families.

### Added — Modelfile renderer

- ``src/hfl/converter/modelfile.py`` compiles a ``ModelManifest`` back
  to a deterministic Modelfile string (``FROM`` / ``TEMPLATE`` /
  ``SYSTEM`` / ``PARAMETER`` / ``ADAPTER`` / ``LICENSE``). Byte-stable
  output so snapshot tests don't flake; handles stop-string escaping
  for quotes and backslashes. Consumed by ``/api/show`` and
  ``hfl show --modelfile``.

### Added — duration parser

- ``src/hfl/utils/duration.py`` implements Go-style duration parsing
  (subset that Ollama accepts): hour/minute/second/ms/us/µs/ns
  components, plain numbers as seconds, sentinels for "never expire"
  (-1) and "unload immediately" (0). Rejects booleans, "1d", "5minutes"
  and negative durations other than -1 — every one of those would be
  a silent behaviour-divergence from Ollama.

### Internal

- ``ServerState.keep_alive_deadline_for()`` and
  ``set_keep_alive_deadline()`` — per-model deadline storage keyed by
  name so hot-swaps preserve the field.
- All new routes wired via ``server.py`` with the existing auth +
  rate-limit + CORS + body-size middleware stack untouched.

### Metrics

| | 0.3.5 | 0.4.0 |
|-|-|-|
| Tests | 2137 | 2283 (+146) |
| Coverage | 89.01% | ~89% |
| Ollama REST endpoints covered | 4/16 | 10/16 |
| Ollama CLI commands covered | 5/11 | 8/11 |

Remaining Ollama-parity items (P0-1 embeddings, P0-5 structured
outputs, P0-6 vision, Modelfile ingestion, blobs, copy) are tracked
in ``OLLAMA_PARITY_PLAN.md`` and land in subsequent 0.4.x / 0.5.x
releases.

## [0.3.5] - 2026-04-17

Major internal overhaul closing the full backlog of the 2026-04-15
architecture / security / test-quality audit. Seven focused
refactors + two targeted test rounds; 24 new tests, 0 removed
regressions. Public behaviour is the same for well-formed clients;
three error envelopes changed shape — see "Breaking envelope
changes" below.

### Performance / reliability

- **``engine.unload()`` now runs off the event-loop thread**
  (``src/hfl/api/state.py``). ``set_llm_engine``, ``set_tts_engine``
  and ``cleanup`` wrap the synchronous teardown in
  ``asyncio.to_thread`` so ``/healthz``, ``/metrics`` and in-flight
  streams are no longer starved while a large model is being released
  (seconds on GPU / Metal). Guarded by four new concurrency tests in
  ``tests/test_state_concurrency.py::TestUnloadOffLoop`` — thread-id
  based, deterministic (30/30 runs), no timing thresholds.
- **``ModelPool.get_or_load`` polling loop replaced with
  ``asyncio.Event``** (``src/hfl/engine/model_pool.py``).
  ``_loading`` is now ``dict[str, asyncio.Event]`` instead of
  ``set[str]``; waiters ``await event.wait()`` with a 300 s cap and
  wake immediately when the owner's ``finally`` block ``set()``s the
  event. Old behaviour (3000 × 0.1 s polling) is gone; wake-up
  latency dropped from ~100 ms worst-case to one event-loop tick.
  ``TestModelPoolEventBasedWait`` pins the new contract (Event type,
  no ``asyncio.sleep(>=0.05)`` on the wait-path).

### Security

- **Cancel-safety stress test for the inference dispatcher**
  (``tests/test_dispatcher.py``). 200 random cancellations sweep
  every phase of ``InferenceDispatcher.slot()``; after the storm, a
  fresh ``slot()`` must succeed within 2 s, else a semaphore permit
  leaked. Confirms Python 3.10+ ``asyncio.Semaphore.acquire``
  cancel-safety holds.

### Configuration

- **5 magic-number timeouts lifted to ``HFLConfig``** with env-var
  overrides (``src/hfl/config.py``):
  - ``HFL_STREAM_QUEUE_PUT_TIMEOUT`` (default 60 s) — was hard-coded
    in ``async_wrapper.py``, ``vllm_engine.py``, ``streaming.py``.
  - ``HFL_STREAM_QUEUE_GET_TIMEOUT`` (default 30 s).
  - ``HFL_VLLM_ERROR_PUT_TIMEOUT`` (default 10 s).
  - ``HFL_VLLM_SHUTDOWN_JOIN_TIMEOUT`` (default 5 s).
  - ``HFL_REGISTRY_SQLITE_TIMEOUT`` (default 30 s).
- **HF_TOKEN platform-limitation note** added to
  ``src/hfl/config.py`` (immutable ``str`` → cannot be zeroed in
  memory; mitigations documented).

### Refactor / cleanup

- **28 ``HTTPException`` raises migrated to ``HFLError`` subclasses**
  in ``api/model_loader.py``, ``api/routes_tts.py``, and the
  validation paths of ``api/helpers.py``. Exception taxonomy:
  - ``ModelNotFoundError`` (new: ``status_code=404``).
  - ``ModelTypeMismatchError`` (new, carries ``model_name``,
    ``expected``, ``got``).
  - ``ModelNotReadyError`` (was already 503).
  - ``ValidationError`` (from ``hfl.exceptions.APIError`` — 400).
  - ``GenerationTimeoutError`` grows an optional ``operation`` label.
  The global handler now produces the standard envelope
  ``{"error": ..., "code": "<ExceptionClass>", "details": ...}`` for
  all of these, ending three ad-hoc 400-body shapes.
- **``prepare_stream_response`` helper** (``src/hfl/api/helpers.py``)
  extracts the ``acquire-slot + 429-pass-through + StreamingResponse``
  pattern duplicated in 5 streaming endpoints across OpenAI, Ollama
  and Anthropic routes.

### Tests

- **Targeted coverage** for previously uncovered error paths:
  - ``model_loader`` post-load cleanup (2 tests).
  - ``middleware._get_client_ip`` with invalid X-Forwarded-For (1).
  - ``routes_tts`` type-mismatch path (1).
  - ``model_pool`` polling retry / double-load race / lock-guarded
    cache hit / unload-failure logging (5).
  - ``prepare_stream_response`` happy + rejection paths (2).
  - CORS construction-time validator (4).
- **Tighter contracts** in ``tests/test_routes_health.py`` — 5
  ``*_returns_200`` tests upgraded to also assert body shape.
- **New pytest markers** ``slow`` and ``integration`` registered in
  ``pyproject.toml``; ``tests/stress/*`` classes annotated with
  ``@pytest.mark.slow``.

### Breaking envelope changes

Three JSON responses changed from ad-hoc dicts to the standard
envelope. If your client reads ``response.json()["detail"]``, add a
fallback to ``response.json().get("error")``:

- ``ModelNotFoundError`` (was ``{"detail": "Model not found: X"}``,
  now ``{"error": "Model not found: X", "code": "ModelNotFoundError",
  "details": "Use 'hfl list' ..."}``).
- ``ModelTypeMismatchError`` (was
  ``{"detail": {"code": "MODEL_TYPE_MISMATCH", "expected": ...,
  "got": ...}}``, now ``{"error": "Model 'X' is not a Y model",
  "code": "ModelTypeMismatchError", "details": "..."}``).
- ``ValidationError`` in options/request conversion (was
  ``{"detail": "..."}``, now standard envelope with
  ``code="ValidationError"``).

### Internal

- Python 3.16-ready: no remaining ``asyncio.iscoroutinefunction``
  callers (R1 fix in 0.3.3).

### Metrics

| | 0.3.4 | 0.3.5 |
|-|-|-|
| Tests | 2113 | 2137 |
| Coverage | 88.18% | 89.01% |
| `model_pool` branch coverage | 81% | 90% |
| `engine.unload` on event-loop thread | yes | no |
| Dispatcher cancel-safety test | no | yes (200 cycles) |
| Magic-number timeouts tunable | no | yes (5 env vars) |

## [0.3.4] - 2026-04-17

Tighter input validation and a misconfiguration guard for CORS. Closes
items from the second-pass security audit; no behaviour changes for
well-formed clients.

### Security

- **`seed` field now bounded to unsigned 32-bit** on OpenAI
  `ChatCompletionRequest` and `CompletionRequest` (`ge=0, le=2**32-1`).
  Previously unbounded; could pass integer-overflow values into
  backends that expect uint32.
- **`stop` sequences bounded** on OpenAI chat + completion: at most 10
  entries, each at most 256 characters. Prevents a client from forcing
  quadratic-per-token stop-sequence matching.
- **Anthropic `stop_sequences` bounded** (max 10 entries, 256 chars
  each via `field_validator`).
- **Anthropic `metadata` bounded**: at most 64 keys, key length
  ≤128 chars, string values ≤1024 chars. Prevents DoS via a
  multi-megabyte metadata dict.
- **TTS `voice` and `language` fields** now have `max_length` (128 and
  32 respectively) in both OpenAI and native TTS request schemas.
- **CORS misconfiguration rejected at construction**: `HFLConfig`
  raises `ValueError` when `cors_allow_credentials=True` is paired
  with wildcard origins (`cors_allow_all=True` or
  `cors_origins=["*"]`). Previously the combination was accepted
  silently even though every browser rejects it (W3C Fetch §3.2.1).

### Docs

- README.md / README.es.md version references updated from the stale
  "v0.3.0 alpha" text. The CORS-is-permissive bullet was also wrong
  (CORS defaults have been restrictive since 0.3.0); replaced with the
  current opt-in model.

### Tests

- Added boundary tests for `RequestBodyLimitMiddleware` (exact-at-limit
  accepted, one byte over rejected — guards against `>` vs `>=` drift).
- Added 4 tests for the new CORS validator.
- New pytest markers `slow` and `integration` registered in
  `pyproject.toml` so future filesystem / timing-dependent tests can
  be tagged and filtered on CI.

## [0.3.3] - 2026-04-17

Operational hardening release. Closes remaining issues from the
architecture review, removes dead code paths that had accumulated in
`api/helpers.py` during the 0.3.x line, and adds a request-body-size
guard that was previously missing.

### Security

- **Request body size limit** (`src/hfl/api/middleware.py`,
  `src/hfl/api/server.py`, `src/hfl/config.py`). Added
  `RequestBodyLimitMiddleware` which rejects requests whose
  `Content-Length` exceeds `config.max_request_bytes` (default 10 MiB,
  override with `HFL_MAX_REQUEST_BYTES=<bytes>`; set to `0` to
  disable). The limit runs before auth and rate-limit so oversized
  payloads are rejected with `413 PAYLOAD_TOO_LARGE` without consuming
  auth work or rate-limit tokens. Previously a malicious client could
  send a multi-gigabyte prompt and force the server to buffer it.

### Fixed

- **Python 3.16 compatibility — `asyncio.iscoroutinefunction`
  deprecation** (`src/hfl/utils/retry.py`, `src/hfl/core/tracing.py`).
  Switched both call sites to `inspect.iscoroutinefunction`. The
  asyncio wrapper is slated for removal in 3.16 and emitted
  `DeprecationWarning` on Python 3.14+, polluting test output and
  posing a near-term upgrade blocker.
- **Stale `@pytest.mark.xfail` marker on `_has_cuda`**
  (`tests/test_selector.py`). The marker was added when pytest's full
  suite re-imported torch in a way that broke the check; the
  underlying issue is long-gone and the test has been XPASSing for
  releases. Removed the marker so CI stays strict about regressions
  here.

### Removed

- **Dead model-loading helpers in `api/helpers.py`**
  (`src/hfl/api/helpers.py`, `tests/test_helpers.py`,
  `tests/test_routes_native.py`). `ensure_llm_loaded`,
  `ensure_tts_loaded`, and `run_async_with_timeout` were superseded by
  the locked `ServerState.ensure_llm_loaded` / `.ensure_tts_loaded`
  methods and `api/model_loader.py` several releases ago, but the old
  copies and their tests lingered. The old helpers had two subtle
  issues vs. the replacements: no per-model locking, and
  `engine.load()` called synchronously in the event loop instead of
  via `asyncio.to_thread`. Removed to avoid future regressions from
  someone accidentally reaching for the wrong entry point. Also
  trimmed the test that patched `hfl.api.helpers.get_registry` (it
  now patches `hfl.api.model_loader.get_registry`, matching where the
  real import lives).

### Tests

- 2107 passing (was 2113 — 14 removed with the dead helpers, 8 added
  for the new body-size middleware + env-var guard).
- Coverage held at 88.8% (was 88.8%).

## [0.3.2] - 2026-04-13

Completes Gemma 4 support by teaching HFL to parse the family's
native tool-call format. Without this fix, calling a tool with
``tools=[...]`` on a Gemma 4 model returned no structured tool_calls
and the model would hallucinate a fabricated tool response in the
content field.

### Fixed

- **Gemma 4 tool calls were dropped and the model hallucinated
  results** (`src/hfl/api/tool_parsers.py`,
  `src/hfl/engine/llama_cpp.py`). Gemma 4 emits tool calls in a
  split-pipe DSL that is not JSON:
  ``<|tool_call>call:NAME{key:<|"|>string<|"|>,num:42}<tool_call|>``.
  Strings are bracketed by the dedicated ``<|"|>`` token (ID 110 in
  the Gemma 4 vocabulary), keys are bare identifiers, and numbers /
  booleans / null are written without quotes. llama-cpp-python 0.3.x
  has no parser for this format, so ``message.tool_calls`` came back
  as ``None`` and the DSL landed raw in ``content``.
  - New ``parse_gemma4`` in ``hfl.api.tool_parsers``. Splits the body
    on the ``<|"|>`` delimiter and walks alternating outside / inside
    segments so colons inside string values (e.g. URLs) don't confuse
    the bare-key transformer. Handles nested objects, numbers,
    booleans and ``null``; falls back to empty arguments rather than
    dropping a malformed call entirely so the caller can still see
    which function was invoked.
  - ``_detect_family`` now returns ``"gemma4"`` for model names
    containing ``gemma-4`` / ``gemma4`` / ``gemma 4``, and
    ``dispatch`` routes such calls through the new parser. Earlier
    Gemma versions (2, 3) are deliberately NOT routed — they use a
    different output format and would be mis-parsed.
- **Model hallucinated a tool response and kept generating after the
  call** (`src/hfl/engine/llama_cpp.py`). Without a stop token on the
  ``<tool_call|>`` marker, the model emitted ``<|tool_response>``
  tokens and synthesised a fake result. ``LlamaCppEngine`` now builds
  the ``stop`` list via a new ``_build_stop_list()`` helper that
  appends ``<tool_call|>`` whenever ``tools`` is non-empty and the
  architecture is ``gemma4``. Caller-supplied stops are preserved.
- **Channel-marker filter was eating tool payload before it reached
  the parser** (`src/hfl/engine/llama_cpp.py`). The non-streaming
  regex and the streaming state machine both used to strip
  ``<|tool>`` / ``<|tool_call>`` / ``<|tool_response>`` and their
  closers as generic "open" / "close" markers. That removed the
  envelope before ``parse_gemma4`` could see it, so routes_native's
  ``parse_tool_calls`` call site found nothing and returned zero tool
  calls even when the model had emitted one.
  - ``_GEMMA4_OPEN_MARKER`` / ``_GEMMA4_CLOSE_MARKER`` regexes now
    exclude the tool group entirely (``<|channel|turn>`` only).
  - ``_GEMMA4_STREAM_MARKERS`` drops the tool entries so the stream
    filter lets them pass through as plain text (character-by-
    character fallthrough) and the route can re-parse the accumulated
    stream at ``done: true``.

### Tests

- 10 new tests in ``tests/test_tool_parsers.py`` covering:
  - Real-world single call captured from the bartowski GGUF during
    the incident.
  - Truncated-by-``stop`` variant where ``<tool_call|>`` was consumed
    and the regex must anchor at end-of-string.
  - Numeric / boolean / null values.
  - Nested object arguments.
  - String values with internal colons (URL regression guard).
  - Passthrough of tool-free replies.
  - Multiple tool calls in one generation.
  - Malformed body → empty arguments but function name surfaced.
  - ``dispatch`` routing by model-name substring (gemma-4 → parser,
    gemma-2 → NOT routed).

## [0.3.1] - 2026-04-13

Stability fixes for the Gemma 4 family, triggered by a real incident
where loading `gemma-4-31B-it-Q4_K_M` kernel-panicked an M3 Max twice
with a ``watchdog timeout`` (all 128 GiB of unified memory became
wired by Metal for the fp16 KV cache + flash-attn scratch of the
auto-detected 262144-token context). Also unblocks the CI type-check
job on Python 3.12.

### Fixed

- **Gemma 4 kernel panics on load** (`src/hfl/engine/llama_cpp.py`).
  Added three layers of defence in `LlamaCppEngine.load()`:
  - `_ARCHITECTURE_CTX_CAP` caps `n_ctx` to 8192 for `gemma3` and
    `gemma4` when the caller doesn't pass an explicit override,
    instead of letting llama-cpp-python auto-detect the 262144-token
    context from the GGUF header.
  - `_ARCHITECTURE_NO_FLASH_ATTN` forces `flash_attn=False` for
    `gemma4` unless the caller explicitly opts in, because
    llama-cpp-python's flash-attention Metal kernel is still
    crash-prone on this arch.
  - `_preflight_memory_check` estimates weights + KV cache against
    available system RAM and raises `OutOfMemoryError` **before** the
    `Llama` constructor runs when the load would exceed
    `_MEMORY_SAFETY_FRACTION` (85 %). The estimator is GQA-aware —
    it reads `attention.head_count` / `.head_count_kv` from the GGUF
    and uses `n_kv_heads * head_dim` instead of `embedding_length`,
    so heavy-GQA models like Gemma 4 31B (8:1 ratio) aren't falsely
    rejected. Falls back to the conservative upper bound when GQA
    metadata is missing. Set `HFL_DISABLE_MEMORY_PREFLIGHT=1` to
    bypass.
- **Gemma 4 channel markers leaking into chat output**
  (`src/hfl/engine/llama_cpp.py`). Gemma 4's native output format
  uses split-pipe reasoning delimiters (`<|channel>thought<channel|>`,
  `<|turn>...<turn|>`, `<|think>...<think|>`) and always prepends an
  empty thought channel when `enable_thinking` is False. Added a
  character-level streaming filter (`_Gemma4StreamFilter`) and its
  non-streaming counterpart (`_strip_gemma4_channel_markers`) that
  strip these markers from `chat()` and `chat_stream()` output for
  the `gemma4` architecture. The streaming filter is a state machine
  that holds the buffer until the longest possible marker match is
  determined, so markers split across token chunks (the common case
  when llama-cpp-python streams one token at a time) are still
  caught correctly. No-op for other architectures.
- **Static `_ARCHITECTURE_CHAT_FORMAT` override corrupting
  well-packaged GGUFs** (`src/hfl/engine/llama_cpp.py`). The override
  (added so community GGUFs that forget to embed
  `tokenizer.chat_template` don't fall through to llama-cpp-python's
  Llama-2 `[INST]` fallback) was also firing on bartowski / unsloth /
  lmstudio-community GGUFs that ship the correct Jinja template,
  downgrading their Gemma 4 format to Gemma 2 and silently breaking
  the prompt side. `load()` now probes the GGUF for
  `tokenizer.chat_template` and only applies the static override when
  it's missing. The embedded template is always preferred.
- **CI type-check job on Python 3.12 failing with pre-existing mypy
  errors** (`src/hfl/utils/retry.py`, `src/hfl/logging_config.py`).
  - `retry.py` dispatches to an `async_wrapper` for coroutine
    functions but the outer decorator is generic over
    `Callable[P, T]`, which mypy can't specialise to
    `Callable[P, Awaitable[T]]`. Cast `func` once inside the async
    branch so mypy can type-check the `await` correctly.
  - `logging_config.py` assigned `StructuredFormatter()` and
    `PrettyFormatter()` to the same variable in an if/else; added an
    explicit `logging.Formatter` annotation so the two branches
    don't fight over the inferred type.

### Tests

- New `tests/test_llama_cpp_preflight.py` (45 tests) covering:
  - Architecture-based `n_ctx` cap for `gemma3`/`gemma4` and explicit
    override precedence.
  - `flash_attn` disable for `gemma4` with explicit override
    precedence.
  - Preflight refusal before `Llama()` is constructed (explicit
    exploding stub verifies the constructor is never reached).
  - `HFL_DISABLE_MEMORY_PREFLIGHT` bypass.
  - `psutil`-missing graceful degradation (arch caps still apply).
  - GQA-aware vs. naive estimator with the real numbers from
    `bartowski/google_gemma-4-31B-it-GGUF` (60 layers, 5376 embed
    dim, 32/4 GQA, 262144 max context).
  - Channel marker filter in non-streaming, streaming (chunks split
    at marker boundaries), and single-character streaming modes.
  - Embedded chat_template deference vs. static override fallback.
- Project coverage rose to 89.18 % (up from 16.84 % on the paths
  this change touches), all 2131 tests pass on Python 3.10, 3.11,
  and 3.12 across Ubuntu and macOS CI matrices.

## [0.3.0] - 2026-04-13

Full implementation of the **HFL tool-calling specification**: structured
function calling over the Ollama wire protocol, an in-server inference
dispatcher with bounded queue, and operational hardening of the error
envelope / rate-limit / health surface. HFL can now drive
agent-style tool-calling loops (`write_wiki`, `read_raw`, `commit`, …)
end to end without any client-side workaround.

### Added

- **Structured tool calling** (spec §2, §4, §6)
  - `ChatRequest.tools` and `tool_choice` fields on `/api/chat`
  - `OllamaChatMessage` accepts `role="tool"`, `tool_calls`, and `name`
  - `ChatMessage` and `GenerationResult` carry `tool_calls` through the
    engine layer; `chat()` / `chat_stream()` accept a `tools=` kwarg
  - `TransformersEngine` forwards `tools` to the tokenizer's
    `apply_chat_template`, so qwen/llama3/mistral templates emit their
    native tool-call markers
  - `LlamaCppEngine` passes `tools` to `create_chat_completion` and
    normalises returned `arguments` strings to parsed dicts
  - New `hfl.api.tool_parsers` module with per-family parsers:
    - Qwen `<tool_call>...</tool_call>`
    - Llama 3 `<|python_tag|>...<|eom_id|>` and
      `<function=name>{...}</function>` (normalises `parameters` →
      `arguments`)
    - Mistral `[TOOL_CALLS][...]`
    - Generic fallback for `{"tool_call": {...}}` and
      `{"name": "...", "arguments": {...}}` envelopes
  - `/api/chat` non-streaming and streaming both emit canonical
    `message.tool_calls` with `content=""` when tools are invoked,
    matching Ollama's wire protocol

- **Inference dispatcher** (spec §5.3 — concurrency / queueing)
  - New `hfl.engine.dispatcher` module providing
    `InferenceDispatcher`, `QueueFullError`, `QueueTimeoutError`,
    `DispatcherSnapshot`
  - Bounded concurrency (`max_inflight`, default 1) with a bounded
    wait queue (`max_queued`, default 16) and acquire timeout
    (`acquire_timeout`, default 60 s)
  - Cancellation-safe: slots are always released on exception,
    timeout, or cancellation
  - Streaming endpoints pre-acquire a slot and hold it for the whole
    generator lifetime, so a long stream cannot be stamped on by a
    concurrent request
  - Global singleton wired through `hfl.core.container` and accessible
    via `hfl.core.get_dispatcher()`
  - Config: `HFL_QUEUE_ENABLED`, `HFL_QUEUE_MAX_INFLIGHT`,
    `HFL_QUEUE_MAX_SIZE`, `HFL_QUEUE_ACQUIRE_TIMEOUT`
  - All three API surfaces (Ollama, OpenAI, Anthropic) share one
    dispatcher, so a slow call on `/api/chat` correctly blocks
    `/v1/chat/completions` and `/v1/messages`

- **Operational hardening** (spec §5.1, §5.2, §5.4, §5.5)
  - `ErrorDetail` gains `category` and `retryable` fields so clients
    can decide retry vs dead-letter without parsing prose. Codes are
    mapped via `_ERROR_POLICY` and propagated by every factory and
    by `HFLHTTPException`
  - Rate-limit headers now include `X-RateLimit-Reset` (epoch) and
    `X-RateLimit-Window` (seconds) on every response; 429s return the
    structured envelope
  - New error codes: `QUEUE_FULL` (rate_limit, retryable),
    `QUEUE_TIMEOUT` (engine, retryable)
  - New `GET /healthz` endpoint returning `status`, `models_loaded`,
    `queue_depth`, `queue_in_flight`, `uptime_seconds` (200 / 503).
    `/healthz` is in `PUBLIC_ENDPOINTS` so orchestrators can always
    probe it
  - Deterministic auth on `/api/tags`: always requires the API key
    when one is configured
  - `X-Queue-Depth`, `X-Queue-In-Flight`, `X-Queue-Max-Inflight`,
    `X-Queue-Max-Size` headers on every response for live
    backpressure observability

- **Tests** — 8 new suites, 124 new tests, all green:
  - `test_schema_tool_calling.py` (13)
  - `test_engine_tools.py` (11)
  - `test_tool_parsers.py` (22)
  - `test_tool_calling_acceptance.py` (10 — spec §6 T1–T7 parametrised
    over qwen3, llama3, mistral, and the non-standard envelope)
  - `test_operational_contract.py` (7)
  - `test_dispatcher.py` (23)
  - `test_concurrency_contract.py` (11)
  - `test_concurrency_regression_safety.py` (5 — soak / stability /
    mixed endpoints / recovery after queue full)

### Changed

- `APIKeyMiddleware` 401 response now returns the structured envelope
  with `code=UNAUTHORIZED`, `category=auth`, `retryable=False`
- Rate-limit 429 response (both middleware and `rate_limit_exceeded`
  factory) now returns the structured envelope
- `CHAT_REQUEST.messages` role set expanded from
  `system|user|assistant` to `system|user|assistant|tool`
- CLI version/debug tests read `hfl.__version__` dynamically instead
  of hardcoding the version string

### Fixed

- `tests/test_cli.py::TestVersionCommand::test_version` and
  `tests/test_cli.py::TestDebugCommand::test_debug_shows_hfl_version`
  no longer regress on every version bump

### Compliance

- HFL now fulfils **every rule** of the HFL tool-calling spec
  (`hfl-tool-calling-spec.md`): C1–C8 of §2 plus §5.1–§5.5 of the
  operational section. `test_tool_calling_acceptance.py::TestT1…T7`
  act as the end-to-end acceptance suite and must stay green.

## [0.2.0] - 2026-03-18

### Added

- Anthropic Messages API compatibility (`POST /v1/messages`) so
  Claude Code and other Anthropic-SDK clients can use HFL as a
  backend
- System tray icon (`hfl[tray]` extra)
- `hfl help extras` command

### Fixed

- Rate limiter no longer leaks between tests (TTS test flakiness)
- Auto-detect context size from GGUF metadata instead of hard-coding
- Tray icon no longer stays yellow on auto-start
- CI: formatting, mypy, import ordering, starlette / python-multipart
  CVE pin-ups

## [0.1.0] - 2026-02-19

### Added

- **CLI Commands**
  - `hfl pull <model>` - Download models from HuggingFace Hub
  - `hfl run <model>` - Interactive chat with a model
  - `hfl serve` - Start API server (OpenAI + Ollama compatible)
  - `hfl list` - List downloaded models
  - `hfl search <query>` - Search HuggingFace Hub with pagination
  - `hfl inspect <model>` - Show model details
  - `hfl rm <model>` - Delete a model
  - `hfl alias <model> <alias>` - Set model aliases
  - `hfl login` / `hfl logout` - HuggingFace authentication

- **API Endpoints**
  - OpenAI-compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/models`
  - Ollama-compatible: `/api/chat`, `/api/generate`, `/api/tags`

- **Inference Backends**
  - llama.cpp (GGUF models, CPU/GPU)
  - HuggingFace Transformers (safetensors, GPU)
  - vLLM (production, GPU)

- **Model Conversion**
  - Automatic safetensors to GGUF conversion
  - Quantization support (Q2_K through F16)
  - Provenance tracking for conversions

- **Legal Compliance**
  - License verification before download
  - License risk classification
  - AI output disclaimers
  - Gating system respect
  - Privacy-safe token handling

### Security

- Tokens never persisted to disk
- API server binds to localhost by default
- Network exposure requires confirmation

[0.3.0]: https://github.com/ggalancs/hfl/releases/tag/v0.3.0
[0.2.0]: https://github.com/ggalancs/hfl/releases/tag/v0.2.0
[0.1.0]: https://github.com/ggalancs/hfl/releases/tag/v0.1.0
