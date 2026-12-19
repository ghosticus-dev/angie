# Angie

Angie is an early experimental build that asks whether a single vision-capable large language model can learn to play a complex video game using screenshots, a retro controller and minimal pre-written tools.

The model sees a Game Boy Advance screen through mGBA on Windows. It can try a direction, press a button or wait, then look at the next screen. If walking north leads to a locked door, for example, Angie can record the result and recall it when she returns. The challenge is deciding what to try next without a pre-written walkthrough.

## What “learning” means here

Angie stores observations, attempted actions and outcomes in a local journal. The same model can use that history to revise a plan on a later turn. Its weights stay fixed. Whether those memories translate into sustained progress through a game is still an open question.

The model gets a small set of controls. The surrounding Python code checks frame freshness, tracks menu selections, limits button sequences and interrupts repeated actions. Those hand-written rules can influence play. The browser monitor lets you inspect a decision, pause or step through a turn.

## Verification and launcher limitation

The clean Windows install passed 263 automated tests. The controller also completed one turn with a local Qwen3.5-0.8B vision model, the Lua bridge and simulated emulator callbacks over loopback. It returned to pause and shut down its model server. This checks the controller and inference path with synthetic input.

**Live gameplay is unverified.** In two tests with mGBA 0.10.5, the launcher stopped when the emulator lost foreground focus before the bridge was ready. The guard prevents keyboard input from reaching an unrelated window. Keep it enabled. If the launcher stops, use the manual setup below.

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
3. Install a multimodal llama.cpp build with its matching DLLs in `llama/`. Follow [Choose a vision model](#choose-a-vision-model) below before starting the emulator.

## Choose a vision model

Copy the [example launcher](Start-Angie.example.cmd) once from the repository root. The copy is ignored by Git so you can keep local paths in it. If you already have a customized launcher, merge the example settings into your copy.

```powershell
Copy-Item .\Start-Angie.example.cmd .\Start-Angie.cmd -Confirm
```

Angie sends screenshots to a local llama.cpp server. Choose a vision-capable model that your server build supports. Obtain the language weights and the **matching vision projector** from the model publisher or the same compatible GGUF conversion. The projector converts images into input the language model can use. A text-only model cannot gain vision by adding an arbitrary projector. Identical projector filenames across model releases do not establish compatibility.

Edit the three paths near the top of your copy. Keep the quotes and use one folder per model to avoid mixing up projectors. The example uses the following files.

| Setting | Example path from the checkout | Purpose |
| --- | --- | --- |
| `ANGIE_SERVER_EXECUTABLE` | `llama/llama-server.exe` | llama.cpp server |
| `ANGIE_SERVER_MODEL` | `models/vision/Qwen3.5-0.8B-Q4_K_M.gguf` | Language weights passed with `-m` |
| `ANGIE_SERVER_MMPROJ` | `models/vision/mmproj-F16.gguf` | Vision projector passed with `--mmproj` |

To switch models, stop Angie and any separately managed server using its endpoint. Update **both** model paths in `Start-Angie.cmd`. For example, replace the two lines with the following, substituting your actual filenames. In a batch file, `%~dp0` is the folder containing the launcher. Absolute paths also work.

```bat
set "ANGIE_SERVER_MODEL=%~dp0models\second-model\weights.gguf"
set "ANGIE_SERVER_MMPROJ=%~dp0models\second-model\mmproj.gguf"
```

The example starts on CPU. To use a GPU-enabled server, raise `ANGIE_SERVER_GPU_LAYERS` gradually. Set `ANGIE_SERVER_MMPROJ_OFFLOAD=1` to offload the projector if memory allows. The model must support the selected context. Angie accepts 16384, 32768 or 65536 tokens with one server slot. The example keeps the client and server contexts equal. Keep input tokens plus reserve within that total. Review the model license before use. No weights or external runtimes are bundled.

### Check vision before playing

From the repository root, supply a local PNG with recognizable content. This check needs no ROM or emulator. It runs a real observation without sending controller input.

```powershell
.\Start-Angie.cmd -ModelCheck ".\sample screenshot.png"
```

Replace the filename with your image. Without an image argument, the check uses `agent/data/captures/current.png`. Check that the printed description matches what you see. A successful request alone cannot establish visual accuracy. The local report in `agent/data/backend-checks/report.json` can include private paths and model output. If loading fails, check the file pairing, server support and memory budget before retrying.

### Start and stop

Close other mGBA sessions. Run `.\Start-Angie.cmd -CheckOnly` to check the emulator setup, ROM, backend files and memory. Then run `.\Start-Angie.cmd` and leave the emulator in focus while the launcher loads the script. Play starts paused. Choose **Step** for one turn, **Resume** for continuous input or **Stop** to close the session. You can also run [Stop-Angie.cmd](Stop-Angie.cmd) for any model using the default monitor port.

### Manual bridge setup

If window automation fails, start mGBA with the game and open Tools → Scripting. Create `agent/data/captures` first. Set `ANGIE_ROOT` in Lua to the absolute checkout directory with forward slashes, then run `dofile(ANGIE_ROOT .. "/mgba/scripts/angie_bridge.lua")`. In PowerShell run `.\Start-Angie.cmd -Manual` to use the same model settings without window automation. Open http://127.0.0.1:8766 in your browser. With a server already running, `angie check` reports health and attempts a capture.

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
