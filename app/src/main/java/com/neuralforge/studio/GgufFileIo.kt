package com.neuralforge.studio

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import java.io.EOFException
import java.io.File
import java.io.InputStream
import java.text.Normalizer

/**
 * Imports an existing GGUF file (Llama, Mistral, Qwen, ...) and copies it to Downloads
 * byte-for-byte. Because nothing in the container is rewritten, the result keeps the
 * architecture, tensors and tokenizer of the input and stays loadable by llama.cpp,
 * Ollama, LM Studio and other GGUF runtimes.
 */
data class GgufSummary(
    val fileName: String,
    val architecture: String,
    val version: Int,
    val tensorCount: Long,
    val metadataCount: Long,
    val sizeBytes: Long
)

object GgufFileIo {
    private const val MAGIC = 0x46554747 // "GGUF" as little-endian uint32
    private const val MAX_STRING = 1 shl 20
    private const val COPY_BUFFER = 1 shl 16

    private class Reader(private val input: InputStream) {
        private fun readFully(length: Int): ByteArray {
            val buffer = ByteArray(length)
            var offset = 0
            while (offset < length) {
                val read = input.read(buffer, offset, length - offset)
                if (read < 0) throw EOFException("Unexpected end of GGUF header")
                offset += read
            }
            return buffer
        }
        fun u8(): Int = readFully(1)[0].toInt() and 0xFF
        fun u16(): Int = u8() or (u8() shl 8)
        fun u32(): Long = (u8().toLong()) or (u8().toLong() shl 8) or (u8().toLong() shl 16) or (u8().toLong() shl 24)
        fun u64(): Long {
            var value = 0L
            for (shift in 0 until 8) value = value or (u8().toLong() shl (shift * 8))
            return value
        }
        fun skip(length: Long) {
            var remaining = length
            val buffer = ByteArray(COPY_BUFFER)
            while (remaining > 0) {
                val chunk = minOf(remaining, buffer.size.toLong()).toInt()
                val read = input.read(buffer, 0, chunk)
                if (read < 0) throw EOFException("Unexpected end of GGUF metadata")
                remaining -= read
            }
        }
        fun string(limit: Long = MAX_STRING.toLong()): String {
            val length = u64()
            require(length in 0..limit) { "Invalid GGUF string length: $length" }
            return String(readFully(length.toInt()), Charsets.UTF_8)
        }
    }

    private fun skipValue(reader: Reader, type: Long) {
        when (type) {
            0L, 1L, 7L -> reader.u8()
            2L, 3L -> reader.u16()
            4L, 5L, 6L -> reader.u32()
            10L, 11L, 12L -> reader.u64()
            8L -> reader.string()
            9L -> {
                val elementType = reader.u32()
                val count = reader.u64()
                require(count >= 0) { "Invalid GGUF array length" }
                if (elementType == 8L) {
                    repeat(count.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()) { reader.string() }
                } else {
                    val elementSize = when (elementType) {
                        0L, 1L, 7L -> 1L
                        2L, 3L -> 2L
                        4L, 5L, 6L -> 4L
                        10L, 11L, 12L -> 8L
                        else -> throw IllegalArgumentException("Unsupported GGUF array element type: $elementType")
                    }
                    reader.skip(elementSize * count)
                }
            }
            else -> throw IllegalArgumentException("Unsupported GGUF metadata type: $type")
        }
    }

    fun inspect(context: Context, uri: Uri): Result<GgufSummary> = runCatching {
        val fileName = displayName(context, uri)
        val size = sizeOf(context, uri)
        context.contentResolver.openInputStream(uri)?.use { stream ->
            val reader = Reader(stream)
            val magic = reader.u32()
            require(magic == MAGIC.toLong()) { "Это не GGUF-файл (magic не совпадает)" }
            val version = reader.u32().toInt()
            require(version in 1..3) { "Неподдерживаемая версия GGUF: $version" }
            val tensorCount = reader.u64()
            val metadataCount = reader.u64()
            require(tensorCount >= 0 && metadataCount >= 0) { "Повреждённый заголовок GGUF" }
            var architecture = ""
            repeat(metadataCount.coerceAtMost(100_000L).toInt()) {
                val key = reader.string()
                val type = reader.u32()
                if (key == "general.architecture" && type == 8L) architecture = reader.string() else skipValue(reader, type)
            }
            GgufSummary(fileName, architecture.ifBlank { "unknown" }, version, tensorCount, metadataCount, size)
        } ?: error("Не удалось открыть выбранный файл")
    }

    fun importToDownloads(context: Context, uri: Uri, summary: GgufSummary): Result<String> = runCatching {
        val name = safeFileName(summary.fileName)
        val temp = File.createTempFile("gguf-import-", ".gguf", context.cacheDir)
        try {
            context.contentResolver.openInputStream(uri)?.use { input ->
                temp.outputStream().use { output -> input.copyTo(output, COPY_BUFFER) }
            } ?: error("Не удалось прочитать выбранный файл")
            require(temp.length() > 0) { "Выбранный файл пустой" }
            publish(context, temp, name)
        } finally {
            temp.delete()
        }
    }

    private fun publish(context: Context, source: File, fileName: String): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val target = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: error("Не удалось создать файл в Downloads")
            try {
                context.contentResolver.openOutputStream(target, "w")?.use { output ->
                    source.inputStream().use { it.copyTo(output, COPY_BUFFER) }
                } ?: error("Не удалось открыть файл в Downloads")
                context.contentResolver.update(target, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
                return "Downloads/$fileName"
            } catch (error: Exception) {
                context.contentResolver.delete(target, null, null)
                throw error
            }
        }
        val dir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: error("Downloads storage недоступно")
        val target = File(dir, fileName)
        source.copyTo(target, overwrite = true)
        return target.absolutePath
    }

    private fun displayName(context: Context, uri: Uri): String {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val value = cursor.getString(0)
                if (!value.isNullOrBlank()) return value
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "imported.gguf"
    }

    private fun sizeOf(context: Context, uri: Uri): Long =
        context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst() && !cursor.isNull(0)) cursor.getLong(0) else 0L
        } ?: 0L

    private fun safeFileName(raw: String): String {
        val base = Normalizer.normalize(raw, Normalizer.Form.NFKD)
            .replace(Regex("[^A-Za-z0-9._-]+"), "_")
            .trim('_', '.', '-')
            .ifBlank { "imported" }
        return if (base.endsWith(".gguf", ignoreCase = true)) base else "$base.gguf"
    }
}
