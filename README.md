# NexusAI Studio Core

Standalone Android Studio project for a small on-device character-level demo engine and an OpenAI-compatible API/data collection UI.

## Build

```bash
gradle :app:assembleDebug
```

Or download the debug APK from `dist/app-debug.apk`, run the **Build NexusAI Studio Core APK** GitHub Actions workflow, or use the public repository release/artifact.

## Important limitations

- The trainable local engine is a tiny character-level demonstration model with 128×64 + 64×128 = 16,384 F32 parameters. The selected parameter count, memory, FLOPs and ETA are estimates only; they do not configure or train a corresponding large model.
- The GGUF exporter writes a structurally valid GGUF v3 container with little-endian metadata, aligned F32 tensor descriptors, tokenizer metadata and the actual 16,384 demo weights. It uses the custom `nexus` architecture; llama.cpp does not implement that architecture, so the file is not a Llama/GPT model and requires a Nexus runtime.
- API keys are entered at runtime and are not persisted. Custom HTTP endpoints are enabled for local servers; use HTTPS for remote endpoints.
- Internet data collection must respect the source website's terms and robots policies.
