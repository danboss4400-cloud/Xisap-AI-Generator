# NexusAI Studio Core

Standalone Android Studio project for a small on-device character-level demo engine and an OpenAI-compatible API/data collection UI.

## Build

```bash
gradle :app:assembleDebug
```

Or download the debug APK from `dist/app-debug.apk`, run the **Build NexusAI Studio Core APK** GitHub Actions workflow, or use the public repository release/artifact.

## Important limitations

- The trainable local engine is a tiny character-level demonstration model. The selected parameter count, memory, FLOPs and ETA are estimates only; they do not configure or train a corresponding large model.
- The included GGUF export UI does not create a complete, interoperable model GGUF. Do not use generated output as a real llama.cpp model.
- API keys are entered at runtime and are not persisted. Custom HTTP endpoints are enabled for local servers; use HTTPS for remote endpoints.
- Internet data collection must respect the source website's terms and robots policies.
