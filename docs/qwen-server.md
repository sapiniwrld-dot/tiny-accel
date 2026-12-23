# Running the Qwen server on a Mac

Needs Apple Silicon, the Xcode Command Line Tools (`xcode-select --install`),
[uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com). Ollama is
only used to download the weights.

```bash
git clone https://github.com/sapiniwrld-dot/tiny-accel.git ~/tiny-accel
cd ~/tiny-accel
ollama pull qwen3.5:4b
uv run --group qwen python -m tiny_accel.qwen_server
```

The model must be stored as safetensors with NVFP4 weights, which is what
Ollama 0.40.25 downloaded on an M2. If the server says the model "is not
stored as safetensors", Ollama picked its GGUF version, which is not
supported.

These steps have only been run on an 8 GB M2 MacBook Air so far.

## Free memory decides the speed

The server holds about 0.9 GB. Another ~2 GB of weights is file cache, which
macOS drops when other apps need memory and then rereads from disk. Measured
on the 8 GB M2 with other apps open, 2026-12-23:

| Weights | Same short request | Read from disk |
|---|---:|---:|
| Still cached | 0.4 s | 2 MB |
| Dropped | 4.2 s | 1,938 MB |

In the worst cases the weights were dropped again and again during one answer,
and it took more than 60 s. Don't keep a model loaded in Ollama at the same
time.

## Start at login

```bash
L=com.tiny-accel.qwen-server; F=~/Library/LaunchAgents/$L.plist
cat > "$F" <<END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$L</string>
  <key>ProgramArguments</key>
  <array>
    <string>$(command -v uv)</string>
    <string>run</string><string>--frozen</string>
    <string>--group</string><string>qwen</string>
    <string>python</string><string>-m</string><string>tiny_accel.qwen_server</string>
  </array>
  <key>WorkingDirectory</key><string>$HOME/tiny-accel</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$HOME/Library/Logs/tiny-accel-qwen.log</string>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/tiny-accel-qwen.log</string>
</dict>
</plist>
END
launchctl bootstrap gui/$(id -u) "$F"
```

Stop it with `launchctl bootout gui/$(id -u)/com.tiny-accel.qwen-server`; a
plain `kill` makes macOS start it again. It returns at the next login unless
the plist is deleted.

## Connecting a client

Point any OpenAI-compatible client at `http://127.0.0.1:11435/v1` with model
`qwen3.5:4b`. For sade-bot, set this in its `.env`:

```
LOCAL_MODEL_BASE_URL=http://127.0.0.1:11435/v1
```

The server has no password. To use it from another computer, prefer an SSH
tunnel (`ssh -N -L 11435:127.0.0.1:11435 user@mac-mini`) over `--host`, which
would open it to everyone on the network.
