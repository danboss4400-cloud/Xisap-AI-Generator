package com.neuralforge.studio

/**
 * Byte-level tokenizer whose vocabulary layout matches what llama.cpp expects for a llama
 * architecture model:
 *
 *   0 "<unk>"  token type UNKNOWN (2)
 *   1 "<s>"    token type BEGIN (3)
 *   2 "</s>"   token type END (3)
 *   3..258    "<0x00>".."<0xFF>" token type BYTE (6)
 *
 * Encoding maps every UTF-8 byte to its own token id, so any text is representable without
 * merges or a trained BPE. Decoding reassembles the bytes and drops control tokens.
 */
object NexusTokenizer {
    const val UNKNOWN_ID = 0
    const val BOS_ID = 1
    const val EOS_ID = 2
    const val BYTE_OFFSET = 3
    const val VOCAB_SIZE = 259

    val tokens: List<String> = buildList {
        add("<unk>")
        add("<s>")
        add("</s>")
        for (code in 0 until 256) add("<0x" + code.toString(16).padStart(2, '0') + ">")
    }

    val tokenType: List<Int> = buildList {
        add(2); add(3); add(3)
        repeat(256) { add(6) }
    }

    val scores: List<Float> = buildList {
        add(0f); add(0f); add(0f)
        repeat(256) { add(0f) }
    }

    fun encode(text: String): IntArray {
        if (text.isEmpty()) return IntArray(0)
        val bytes = text.toByteArray(Charsets.UTF_8)
        val ids = IntArray(bytes.size)
        for (index in bytes.indices) ids[index] = BYTE_OFFSET + (bytes[index].toInt() and 0xFF)
        return ids
    }

    fun encodeWithBos(text: String, maxLength: Int): IntArray {
        val body = encode(text)
        val limit = (maxLength - 1).coerceAtLeast(0)
        val trimmed = if (body.size > limit) body.copyOfRange(0, limit) else body
        return IntArray(trimmed.size + 1).also {
            it[0] = BOS_ID
            trimmed.copyInto(it, 1)
        }
    }

    fun decode(ids: List<Int>): String {
        val bytes = ArrayList<Byte>(ids.size)
        for (id in ids) {
            if (id in BYTE_OFFSET until VOCAB_SIZE) bytes.add((id - BYTE_OFFSET).toByte())
        }
        return bytes.toByteArray().decodeToString()
    }

    fun displayToken(id: Int): String {
        if (id !in tokens.indices) return "<?>"
        val token = tokens[id]
        if (!token.startsWith("<0x")) return token
        val code = token.substring(3, 5).toInt(16)
        return if (code in 32..126) code.toChar().toString() else "\\x" + token.substring(3, 5)
    }
}
