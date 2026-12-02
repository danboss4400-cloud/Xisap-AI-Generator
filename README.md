# NexusAI Studio Core

Standalone Android Studio project for a small on-device character-level demo engine and an OpenAI-compatible API/data collection UI.

## Build

```bash
gradle :app:assembleDebug
```

Or download the debug APK from `dist/app-debug.apk`, run the **Build NexusAI Studio Core APK** GitHub Actions workflow, or use the public repository release/artifact.

## GGUF that runs in llama.cpp, Ollama and LM Studio

Use **«Выбрать .gguf и сохранить в Downloads»** on the last tab. The app reads the GGUF header, shows the architecture, version, tensor and metadata counts, then copies the file byte-for-byte into `Downloads`. Nothing is rewritten, so the architecture, tensors and tokenizer stay untouched and the result loads in normal GGUF runtimes.

Importing a real GGUF is the only way this app produces a file that `llama.cpp` can execute: GGUF is a container, and loadability depends on the architecture, hyperparameters, tokenizer and the full tensor set stored inside.

## Important limitations

- The trainable local engine is a tiny character-level demonstration model with 128×64 + 64×128 = 16,384 F32 parameters. The selected parameter count, memory, FLOPs and ETA are estimates only; they do not configure or train a corresponding large model.
- The in-app demo export still writes the custom `nexus` architecture. It is a valid GGUF container, but llama.cpp has no `nexus` implementation, so that file only loads with a Nexus runtime. Use the import button for a llama.cpp-compatible file.
- API keys are entered at runtime and are not persisted. Custom HTTP endpoints are enabled for local servers; use HTTPS for remote endpoints.
- Internet data collection must respect the source website's terms and robots policies.
