package com.neuralforge.studio

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream

/**
 * Local persistence for a trained [NexusModel] so training can be continued later on new data
 * ("вот готовая модель, дообучи её ещё").
 *
 * Format: magic + version + config + raw little-endian F32 blocks in a fixed order.
 */
object NexusModelStore {
    private const val MAGIC = "NXSM"
    private const val VERSION = 1

    fun save(model: NexusModel, file: File) {
        val config = model.config
        file.parentFile?.mkdirs()
        DataOutputStream(FileOutputStream(file).buffered()).use { out ->
            out.write(MAGIC.toByteArray())
            out.writeInt(VERSION)
            out.writeInt(config.vocabSize)
            out.writeInt(config.dim)
            out.writeInt(config.layers)
            out.writeInt(config.heads)
            out.writeInt(config.ffnDim)
            out.writeInt(config.contextLength)
            out.writeLong(model.trainedSteps)
            fun floats(values: FloatArray) = values.forEach(out::writeFloat)
            fun matrix(values: Array<FloatArray>) = values.forEach { row -> row.forEach(out::writeFloat) }
            model.weights.tokEmb.forEach { row -> row.forEach(out::writeFloat) }
            floats(model.weights.outNorm)
            model.weights.wOut.forEach { row -> row.forEach(out::writeFloat) }
            repeat(config.layers) { layer ->
                floats(model.weights.attnNorm[layer])
                matrix(model.weights.wq[layer])
                matrix(model.weights.wk[layer])
                matrix(model.weights.wv[layer])
                matrix(model.weights.wo[layer])
                floats(model.weights.ffnNorm[layer])
                matrix(model.weights.wGate[layer])
                matrix(model.weights.wUp[layer])
                matrix(model.weights.wDown[layer])
            }
            out.flush()
        }
    }

    /** Loads a model whose config matches [config]; returns null when the file is absent or stale. */
    fun load(file: File, config: NexusConfig): NexusModel? {
        if (!file.exists()) return null
        DataInputStream(FileInputStream(file).buffered()).use { input ->
            val magic = ByteArray(4).also { input.readFully(it) }.decodeToString()
            if (magic != MAGIC) return null
            val version = input.readInt()
            if (version != VERSION) return null
            val vocabSize = input.readInt()
            val dim = input.readInt()
            val layers = input.readInt()
            val heads = input.readInt()
            val ffnDim = input.readInt()
            val contextLength = input.readInt()
            val trainedSteps = input.readLong()
            val fileConfig = NexusConfig(vocabSize, dim, layers, heads, ffnDim, contextLength)
            if (fileConfig != config) return null
            val model = NexusModel(config)
            fun floats(size: Int) = FloatArray(size) { input.readFloat() }
            fun matrix(rows: Int, cols: Int) = Array(rows) { FloatArray(cols) { input.readFloat() } }
            repeat(config.vocabSize) { v -> repeat(config.dim) { d -> model.weights.tokEmb[v][d] = input.readFloat() } }
            repeat(config.dim) { i -> model.weights.outNorm[i] = input.readFloat() }
            repeat(config.vocabSize) { v -> repeat(config.dim) { d -> model.weights.wOut[v][d] = input.readFloat() } }
            repeat(config.layers) { layer ->
                repeat(config.dim) { i -> model.weights.attnNorm[layer][i] = input.readFloat() }
                repeat(config.dim) { o -> repeat(config.dim) { i -> model.weights.wq[layer][o][i] = input.readFloat() } }
                repeat(config.dim) { o -> repeat(config.dim) { i -> model.weights.wk[layer][o][i] = input.readFloat() } }
                repeat(config.dim) { o -> repeat(config.dim) { i -> model.weights.wv[layer][o][i] = input.readFloat() } }
                repeat(config.dim) { o -> repeat(config.dim) { i -> model.weights.wo[layer][o][i] = input.readFloat() } }
                repeat(config.dim) { i -> model.weights.ffnNorm[layer][i] = input.readFloat() }
                repeat(config.ffnDim) { o -> repeat(config.dim) { i -> model.weights.wGate[layer][o][i] = input.readFloat() } }
                repeat(config.ffnDim) { o -> repeat(config.dim) { i -> model.weights.wUp[layer][o][i] = input.readFloat() } }
                repeat(config.dim) { o -> repeat(config.ffnDim) { i -> model.weights.wDown[layer][o][i] = input.readFloat() } }
            }
            model.trainedSteps = trainedSteps.toLong()
            return model
        }
    }
}
