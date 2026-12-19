# Angie

Angie plays a Game Boy Advance game through mGBA on Windows. A local vision model sees screenshots, proposes short button sequences and describes what changed. You can watch the decisions, pause the loop or step through a single turn from a browser.

## Verification and launcher limitation

The clean Windows install passed 263 automated tests. The controller also completed one turn with a local Qwen3.5-0.8B vision model, the Lua bridge and simulated emulator callbacks over loopback. It returned to pause and shut down its model server. This checks the controller and inference path with synthetic input.

**Live gameplay is unverified.** In two tests with mGBA 0.10.5, the launcher stopped when the emulator lost foreground focus before the bridge was ready. The guard prevents keyboard input from reaching an unrelated window. Keep it enabled. If the launcher stops, use the manual setup below. The default 4B profile and the alternative launch profiles still need live testing.

## Try the monitor

Use 64-bit Python 3.11 or later in PowerShell from the checkout. The editable install lets the runtime find the prompt and writable data folder beside the source. Pillow is the Python runtime dependency.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\angie --help
.\.venv\Scripts\angie ui
```

Open http://127.0.0.1:8766 and stop the server with Ctrl+C. An empty session list is expected on first use. This mode needs no emulator, model or ROM.

## Play locally

1. Put a portable Windows mGBA 0.10.5 distribution with Lua scripting in `mgba/`. Keep [the bridge](mgba/scripts/angie_bridge.lua). Create an empty `mgba/portable.ini` and merge [the scripting shortcut](mgba/qt.ini.example) into `mgba/qt.ini` with mGBA closed. Keep your existing settings.
2. Place exactly one legally obtained `.gba` file in `roms/`. Back up your saves. The ROM hash separates game memories. The agent can change game state.
3. Install a multimodal llama.cpp server and its matching DLLs in `llama/`. The default launcher expects `llama/llama-server.exe`, `models/Qwen3.5-4B-Q4_K_M.gguf` and `models/mmproj-F16.gguf`. Obtain compatible weights and their matching vision projector separately. Review each provider's terms. No weights, game data or external runtimes are bundled.
4. Close other mGBA sessions. Run `.\Start-Angie.cmd -CheckOnly`, then `.\Start-Angie.cmd`. Let the launcher finish sending the scripting shortcut before switching windows. Play starts paused. Choose **Step** to test one turn, **Resume** for continuous input or **Stop** to close the session. The alternative 9B, Gemma4 and Qwen3.6 scripts specify their own model files and memory profiles.

### Manual bridge setup

If window automation fails, start mGBA with the game and open Tools → Scripting. Create `agent/data/captures` first. Set `ANGIE_ROOT` in Lua to the absolute checkout directory with forward slashes, then run `dofile(ANGIE_ROOT .. "/mgba/scripts/angie_bridge.lua")`. In PowerShell run `.\.venv\Scripts\angie run --ui`. The runtime can start its configured server. With a server already running, `angie check` reports health and attempts a capture.

## How a turn works

```mermaid
flowchart LR
  G[mGBA + Lua] -->|Frame and capture| P[Python controller]
  P -->|Screenshot and context| M[Local llama.cpp]
  M -->|Proposed actions| P
  P -->|Validated input| G
  P --> S[(SQLite journal)]
  S --> U[Browser monitor]
  U -->|Pause or step| P
```

The bridge listens on loopback port 8765. The Python controller checks screen stability and selection state, then releases and evaluates each press separately. A stale observation or unexpected interface can interrupt a plan. The model endpoint defaults to loopback port 8080. The monitor reads local events and sends controls to Python.

For a conservative first session, set `$env:ANGIE_MAX_SEQUENCE_PRESSES = "1"` before launching. The default is five. See [configuration](agent/src/angie/config.py) and [the starting prompt](agent/config/system_prompt.txt). Use `angie memory search "stairs"` from the activated environment to inspect earlier turns.

## Limits and development

Windows console APIs, emulator UI automation and GPU memory requirements limit portability. Model output can be wrong and small cursor changes can be missed. Loopback assumes trusted local processes. Keep these ports private. Screenshots, game details, model responses and memory under `agent/data/` may contain personal information and are stored unencrypted. Inspect before sharing logs.

Run `.\.venv\Scripts\python -m unittest discover -s tests`. Tests use synthetic inputs and mocks. Real gameplay also requires checking a capture, a single input, pause and shutdown with your own assets. Only one controller should run at a time.

## License

Original project code is available under the [MIT License](LICENSE). Third-party dependencies and external assets retain their own terms.
