package com.neuralforge.studio

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.BufferedOutputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.text.Normalizer

/**
 * Writes a real llama.cpp-compatible GGUF v3 file from a trained [NexusModel].
 *
 * The container follows the llama architecture exactly: metadata keys, tokenizer metadata and
 * tensor names/dimensions match what llama.cpp, Ollama and LM Studio expect, so the exported
 * model loads as a normal `llama` model in those runtimes.
 *
 * Memory layout: each tensor is stored row-major with the fastest-changing dimension first
 * (ggml ne order), and the data blob is padded to 32 bytes.
 */
object NexusGgufWriter {
    /** Size of the most recently written export, in bytes. 0 before the first export. */
    @Volatile
    var lastExportBytes: Long = 0L
        private set

    private const val ALIGNMENT = 32

    private const val GGUF_METADATA_VALUE_TYPE_UINT32 = 4
    private const val GGUF_METADATA_VALUE_TYPE_INT32 = 5
    private const val GGUF_METADATA_VALUE_TYPE_FLOAT32 = 6
    private const val GGUF_METADATA_VALUE_TYPE_STRING = 8
    private const val GGUF_METADATA_VALUE_TYPE_ARRAY = 9

    private class KVWriter(val out: DataOutputStream) {
        fun string(value: String) {
            val bytes = value.toByteArray(Charsets.UTF_8)
            out.writeLong(bytes.size.toLong())
            out.write(bytes)
        }
        fun uint32(value: Int) = out.writeInt(value)
        fun int32(value: Int) = out.writeInt(value)
        fun float32(value: Float) = out.writeFloat(value)
    }

    private class TensorDef(
        val name: String,
        val ne: LongArray,
        val values: FloatArray,
        val ggmlType: Int = 0,
        val offset: Long
    )

    fun export(context: Context, model: NexusModel, modelName: String): Result<String> = runCatching {
        val config = model.config
        require(config.dim % config.heads == 0) { "dim должен делиться на heads" }
        require(NexusTokenizer.VOCAB_SIZE == config.vocabSize) { "Размер словаря должен быть 259" }
        val weights = model.weights
        val tensors = ArrayList<TensorDef>()
        var offset = 0L
        fun add(name: String, ne: LongArray, values: FloatArray) {
            tensors.add(TensorDef(name, ne, values, offset = offset))
            offset += align(values.size * 4L)
        }
        add("token_embd.weight", longArrayOf(config.dim.toLong(), config.vocabSize.toLong()), flatten(weights.tokEmb))
        for (layer in 0 until config.layers) {
            val prefix = "blk.$layer"
            add("$prefix.attn_norm.weight", longArrayOf(config.dim.toLong()), weights.attnNorm[layer])
            add("$prefix.attn_q.weight", longArrayOf(config.dim.toLong(), config.dim.toLong()), flatten(weights.wq[layer]))
            add("$prefix.attn_k.weight", longArrayOf(config.dim.toLong(), config.dim.toLong()), flatten(weights.wk[layer]))
            add("$prefix.attn_v.weight", longArrayOf(config.dim.toLong(), config.dim.toLong()), flatten(weights.wv[layer]))
            add("$prefix.attn_output.weight", longArrayOf(config.dim.toLong(), config.dim.toLong()), flatten(weights.wo[layer]))
            add("$prefix.ffn_norm.weight", longArrayOf(config.dim.toLong()), weights.ffnNorm[layer])
            add("$prefix.ffn_gate.weight", longArrayOf(config.ffnDim.toLong(), config.dim.toLong()), flatten(weights.wGate[layer]))
            add("$prefix.ffn_up.weight", longArrayOf(config.ffnDim.toLong(), config.dim.toLong()), flatten(weights.wUp[layer]))
            add("$prefix.ffn_down.weight", longArrayOf(config.dim.toLong(), config.ffnDim.toLong()), flatten(weights.wDown[layer]))
        }
        add("output_norm.weight", longArrayOf(config.dim.toLong()), weights.outNorm)
        add("output.weight", longArrayOf(config.vocabSize.toLong(), config.dim.toLong()), flatten(weights.wOut))

        val metadata = ArrayList<Pair<String, MetaValue>>()
        metadata.add("general.architecture" to MetaValue.Str("llama"))
        metadata.add("general.name" to MetaValue.Str(modelName))
        metadata.add("general.file_type" to MetaValue.U32(0))
        metadata.add("general.alignment" to MetaValue.U32(ALIGNMENT))
        metadata.add("llama.context_length" to MetaValue.U32(config.contextLength))
        metadata.add("llama.embedding_length" to MetaValue.U32(config.dim))
        metadata.add("llama.block_count" to MetaValue.U32(config.layers))
        metadata.add("llama.feed_forward_length" to MetaValue.U32(config.ffnDim))
        metadata.add("llama.attention.head_count" to MetaValue.U32(config.heads))
        metadata.add("llama.rope.dimension_count" to MetaValue.U32(config.headDim))
        metadata.add("llama.attention.layer_norm_rms_epsilon" to MetaValue.F32(1e-5f))
        metadata.add("tokenizer.ggml.model" to MetaValue.Str("llama"))
        metadata.add("tokenizer.ggml.bos_token_id" to MetaValue.U32(NexusTokenizer.BOS_ID))
        metadata.add("tokenizer.ggml.eos_token_id" to MetaValue.U32(NexusTokenizer.EOS_ID))
        metadata.add("tokenizer.ggml.unknown_token_id" to MetaValue.U32(NexusTokenizer.UNKNOWN_ID))
        metadata.add("tokenizer.ggml.tokens" to MetaValue.StrArray(NexusTokenizer.tokens))
        metadata.add("tokenizer.ggml.scores" to MetaValue.F32Array(NexusTokenizer.scores))
        metadata.add("tokenizer.ggml.token_type" to MetaValue.I32Array(NexusTokenizer.tokenType))

        val temp = File.createTempFile("nexus-export-", ".gguf", context.cacheDir)
        try {
            DataOutputStream(BufferedOutputStream(FileOutputStream(temp))).use { out ->
                val kv = KVWriter(out)
                kv.string("GGUF")
                out.writeInt(3)
                out.writeLong(tensors.size.toLong())
                out.writeLong(metadata.size.toLong())
                metadata.forEach { (key, value) ->
                    kv.string(key)
                    when (value) {
                        is MetaValue.Str -> { out.writeInt(GGUF_METADATA_VALUE_TYPE_STRING); kv.string(value.value) }
                        is MetaValue.U32 -> { out.writeInt(GGUF_METADATA_VALUE_TYPE_UINT32); out.writeInt(value.value) }
                        is MetaValue.I32 -> { out.writeInt(GGUF_METADATA_VALUE_TYPE_INT32); out.writeInt(value.value) }
                        is MetaValue.F32 -> { out.writeInt(GGUF_METADATA_VALUE_TYPE_FLOAT32); out.writeFloat(value.value) }
                        is MetaValue.StrArray -> {
                            out.writeInt(GGUF_METADATA_VALUE_TYPE_ARRAY)
                            out.writeInt(GGUF_METADATA_VALUE_TYPE_STRING)
                            out.writeLong(value.values.size.toLong())
                            value.values.forEach(kv::string)
                        }
                        is MetaValue.F32Array -> {
                            out.writeInt(GGUF_METADATA_VALUE_TYPE_ARRAY)
                            out.writeInt(GGUF_METADATA_VALUE_TYPE_FLOAT32)
                            out.writeLong(value.values.size.toLong())
                            value.values.forEach { out.writeFloat(it) }
                        }
                        is MetaValue.I32Array -> {
                            out.writeInt(GGUF_METADATA_VALUE_TYPE_ARRAY)
                            out.writeInt(GGUF_METADATA_VALUE_TYPE_INT32)
                            out.writeLong(value.values.size.toLong())
                            value.values.forEach { out.writeInt(it) }
                        }
                    }
                }
                tensors.forEach { tensor ->
                    kv.string(tensor.name)
                    out.writeInt(tensor.ne.size)
                    tensor.ne.forEach { out.writeLong(it) }
                    out.writeInt(tensor.ggmlType)
                    out.writeLong(tensor.offset)
                }
                var written = out.size()
                while (written % ALIGNMENT != 0) { out.writeByte(0); written++ }
                tensors.forEach { tensor ->
                    tensor.values.forEach { out.writeFloat(it) }
                    written += tensor.values.size * 4
                    val remainder = written % ALIGNMENT
                    if (remainder != 0) {
                        repeat(ALIGNMENT - remainder) { out.writeByte(0) }
                        written += ALIGNMENT - remainder
                    }
                }
                out.flush()
            }
            publishToDownloads(context, temp, modelName)
        } finally {
            lastExportBytes = temp.length()
            temp.delete()
        }
    }

    private sealed interface MetaValue {
        data class Str(val value: String) : MetaValue
        data class U32(val value: Int) : MetaValue
        data class I32(val value: Int) : MetaValue
        data class F32(val value: Float) : MetaValue
        data class StrArray(val values: List<String>) : MetaValue
        data class F32Array(val values: List<Float>) : MetaValue
        data class I32Array(val values: List<Int>) : MetaValue
    }

    private fun flatten(matrix: Array<FloatArray>): FloatArray {
        val out = FloatArray(matrix.size * matrix[0].size)
        var index = 0
        for (row in matrix) { row.copyInto(out, index); index += row.size }
        return out
    }

    private fun align(value: Long) = ((value + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT

    private fun publishToDownloads(context: Context, source: File, modelName: String): String {
        val safe = Normalizer.normalize(modelName, Normalizer.Form.NFKD)
            .replace(Regex("[^A-Za-z0-9._-]+"), "_")
            .trim('_', '.', '-')
            .ifBlank { "NexusModel" }
        val fileName = "$safe-llama-f32-v${System.currentTimeMillis() / 1000}.gguf"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: error("Не удалось создать файл в Downloads")
            try {
                context.contentResolver.openOutputStream(uri, "w")?.use { output ->
                    source.inputStream().use { it.copyTo(output, 1 shl 16) }
                } ?: error("Не удалось открыть файл в Downloads")
                context.contentResolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
                return "Downloads/$fileName"
            } catch (error: Exception) {
                context.contentResolver.delete(uri, null, null)
                throw error
            }
        }
        val dir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: error("Downloads недоступен")
        val target = File(dir, fileName)
        source.copyTo(target, overwrite = true)
        return target.absolutePath
    }
}
