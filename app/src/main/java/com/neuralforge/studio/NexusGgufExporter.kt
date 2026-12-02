package com.neuralforge.studio

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.Normalizer

/**
 * Writes a structurally valid GGUF v3 file for this app's custom `nexus` architecture.
 * GGUF readers can inspect the metadata and tensors. llama.cpp does not implement the
 * custom `nexus` inference architecture; this file is not a Llama/GPT model conversion.
 */
object NexusGgufExporter {
    private const val ALIGNMENT = 32L
    private const val GGML_TYPE_F32 = 0
    private const val META_UINT32 = 4
    private const val META_INT32 = 5
    private const val META_STRING = 8
    private const val META_ARRAY = 9

    data class Weights(val vocabSize: Int, val hiddenSize: Int, val input: FloatArray, val output: FloatArray)

    private class LeWriter {
        private val bytes = ByteArrayOutputStream()
        val size: Int get() = bytes.size()
        fun u32(value: Int) { bytes.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(value).array()) }
        fun u64(value: Long) { bytes.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(value).array()) }
        fun f32(value: Float) { bytes.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(value).array()) }
        fun raw(value: ByteArray) { bytes.write(value) }
        fun string(value: String) {
            val encoded = value.toByteArray(Charsets.UTF_8)
            u64(encoded.size.toLong())
            raw(encoded)
        }
        fun padTo(alignment: Int) { while (size % alignment != 0) bytes.write(0) }
        fun toByteArray(): ByteArray = bytes.toByteArray()
    }

    private sealed interface MetaValue {
        data class Text(val value: String) : MetaValue
        data class UInt(val value: Int) : MetaValue
        data class Int32(val value: Int) : MetaValue
        data class Strings(val values: List<String>) : MetaValue
    }

    private data class Tensor(val name: String, val dimensions: LongArray, val values: FloatArray, val relativeOffset: Long)

    fun export(context: Context, modelName: String, weights: Weights): Result<String> = runCatching {
        require(modelName.isNotBlank()) { "Имя модели пустое" }
        require(weights.vocabSize > 1 && weights.hiddenSize > 1) { "Недопустимые размеры матриц" }
        require(weights.input.size == weights.vocabSize * weights.hiddenSize) { "Размер входной матрицы не совпадает" }
        require(weights.output.size == weights.hiddenSize * weights.vocabSize) { "Размер выходной матрицы не совпадает" }
        require(weights.input.all(Float::isFinite) && weights.output.all(Float::isFinite)) { "Веса содержат NaN или бесконечность" }

        val inputBytes = floatsToLittleEndian(weights.input)
        val outputBytes = floatsToLittleEndian(weights.output)
        val inputOffset = 0L
        val outputOffset = align(inputBytes.size.toLong(), ALIGNMENT)
        val tensors = listOf(
            Tensor("nexus.token_embedding.weight", longArrayOf(weights.hiddenSize.toLong(), weights.vocabSize.toLong()), weights.input, inputOffset),
            Tensor("nexus.output.weight", longArrayOf(weights.vocabSize.toLong(), weights.hiddenSize.toLong()), weights.output, outputOffset)
        )
        val tokens = (0 until weights.vocabSize).map { index ->
            when (index) {
                0 -> "<unk>"
                1 -> "<eos>"
                else -> "byte:${(index - 2).toString(16).padStart(2, '0')}"
            }
        }
        val metadata = listOf(
            "general.architecture" to MetaValue.Text("nexus"),
            "general.name" to MetaValue.Text(modelName),
            "general.description" to MetaValue.Text("Custom character-level NexusAI model. Requires a Nexus architecture runtime."),
            "general.alignment" to MetaValue.UInt(ALIGNMENT.toInt()),
            "general.file_type" to MetaValue.UInt(0),
            "nexus.vocab_size" to MetaValue.UInt(weights.vocabSize),
            "nexus.hidden_size" to MetaValue.UInt(weights.hiddenSize),
            "nexus.context_length" to MetaValue.UInt(1),
            "nexus.tensor_data_layout" to MetaValue.Text("reference"),
            "tokenizer.ggml.model" to MetaValue.Text("nexus-byte-char"),
            "tokenizer.ggml.tokens" to MetaValue.Strings(tokens),
            "nexus.format_version" to MetaValue.Int32(1),
            "nexus.training_state" to MetaValue.Text("exported weights"),
            "nexus.tensor_type" to MetaValue.Text("F32")
        )

        val header = LeWriter()
        header.raw(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte()))
        header.u32(3)
        header.u64(tensors.size.toLong())
        header.u64(metadata.size.toLong())
        metadata.forEach { (key, value) ->
            header.string(key)
            when (value) {
                is MetaValue.Text -> { header.u32(META_STRING); header.string(value.value) }
                is MetaValue.UInt -> { header.u32(META_UINT32); header.u32(value.value) }
                is MetaValue.Int32 -> { header.u32(META_INT32); header.u32(value.value) }
                is MetaValue.Strings -> {
                    header.u32(META_ARRAY)
                    header.u32(META_STRING)
                    header.u64(value.values.size.toLong())
                    value.values.forEach(header::string)
                }
            }
        }
        tensors.forEach { tensor ->
            header.string(tensor.name)
            header.u32(tensor.dimensions.size)
            tensor.dimensions.forEach(header::u64)
            header.u32(GGML_TYPE_F32)
            header.u64(tensor.relativeOffset)
        }
        header.padTo(ALIGNMENT.toInt())
        val headerBytes = header.toByteArray()

        val tempFile = File.createTempFile("nexus-", ".gguf", context.cacheDir)
        try {
            FileOutputStream(tempFile).use { fileOut ->
                DataOutputStream(fileOut).use { out ->
                    out.write(headerBytes)
                    out.write(inputBytes)
                    repeat((outputOffset - inputBytes.size).toInt()) { out.writeByte(0) }
                    out.write(outputBytes)
                    out.flush()
                    fileOut.fd.sync()
                }
            }
            saveToDownloads(context, tempFile, modelName)
        } finally {
            tempFile.delete()
        }
    }

    private fun saveToDownloads(context: Context, source: File, modelName: String): String {
        val safeName = Normalizer.normalize(modelName, Normalizer.Form.NFKD)
            .replace(Regex("[^A-Za-z0-9._-]+"), "_")
            .trim('_', '.', '-')
            .ifBlank { "NexusModel" }
        val fileName = "${safeName}-custom-nexus-f32-v1.0.gguf"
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
                context.contentResolver.openOutputStream(uri, "w")?.use { output -> source.inputStream().use { it.copyTo(output) } }
                    ?: error("Не удалось открыть файл в Downloads")
                val published = ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }
                context.contentResolver.update(uri, published, null, null)
                return "Downloads/$fileName"
            } catch (error: Exception) {
                context.contentResolver.delete(uri, null, null)
                throw error
            }
        }
        val legacyDir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS)
            ?: error("Downloads storage недоступно")
        val target = File(legacyDir, fileName)
        source.copyTo(target, overwrite = true)
        return target.absolutePath
    }

    private fun floatsToLittleEndian(values: FloatArray): ByteArray {
        val buffer = ByteBuffer.allocate(values.size * Float.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach(buffer::putFloat)
        return buffer.array()
    }

    private fun align(value: Long, alignment: Long): Long = ((value + alignment - 1) / alignment) * alignment
}
