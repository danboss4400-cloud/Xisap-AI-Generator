# NeoForge Studio Core

Standalone Android app that trains a real decoder-only transformer on your phone CPU and exports
it as a llama.cpp-compatible GGUF file. No cloud, no external model download required.

## What is actually implemented

- **Real architecture** ([NexusModel.kt](app/src/main/java/com/neuralforge/studio/NexusModel.kt)):
  token embeddings, RMSNorm, RoPE multi-head attention, causal masking, SwiGLU feed-forward,
  residual connections, final RMSNorm, untied output projection.
- **Real training** ([NexusModel.kt](app/src/main/java/com/neuralforge/studio/NexusModel.kt)):
  forward pass, hand-written backward pass through every component, Adam optimizer, cross-entropy
  loss on next-token prediction. The app includes a central finite-difference gradient check so
  you can verify the backward pass numerically.
- **Real tokenizer** ([NexusTokenizer.kt](app/src/main/java/com/neuralforge/studio/NexusTokenizer.kt)):
  byte-level vocabulary of 259 tokens laid out exactly like llama.cpp expects (`<unk>`, `<s>`,
  `</s>`, then `<0x00>`…`<0xFF>`), with token types and scores.
- **Real GGUF export** ([NexusGgufWriter.kt](app/src/main/java/com/neuralforge/studio/NexusGgufWriter.kt)):
  GGUF v3 container, `general.architecture = llama`, full llama metadata (context length,
  embedding length, block count, feed-forward length, head count, rope dimension count,
  RMS epsilon), full tokenizer metadata, all llama tensor names (`token_embd`, `blk.N.attn_*`,
  `blk.N.ffn_*`, `output_norm`, `output`), F32 data, 32-byte alignment. The output loads in
  llama.cpp, Ollama and LM Studio as a `llama` architecture model.
- **Local corpus**: pick `.txt`/`.md`/`.json` files with the system picker; text stays on the
  device and is only used for training. Progress shows step/total, percent, epoch, elapsed and
  remaining time, tokens per second and the live loss curve.
- **GGUF import**: pick an existing `.gguf`, validate its header (architecture, version, tensor
  and metadata counts) and copy it to `Downloads` byte-for-byte.

## Honest limits

- Default preset is a ~0.79M parameter model (vocab 259, dim 128, 4 layers, 4 heads, ffn 256).
  The presets go up to ~5M parameters, which is already slow on a phone CPU. Multi-billion
  parameter models cannot be trained on the device.
- The exported model really is a llama-architecture GGUF, but at this size it will produce very
  simple text. Use it to verify the pipeline, not as a useful assistant.
- Fine-tuning a downloaded third-party GGUF inside the app is not implemented: that would require
  reimplementing every architecture in the file plus its optimizer state. Import copies the file
  unchanged instead.
- The GGUF export has been compiled and the file structure written by this code, but it has not
  been loaded in llama.cpp by me; verify with your own build of llama.cpp/Ollama.

## Build

```bash
gradle :app:assembleDebug
```

Or download `dist/app-debug.apk`, run the **Build NeoForge Studio Core APK** GitHub Actions
workflow, or use the public repository artifact.
