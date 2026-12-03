package com.neuralforge.studio

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Real decoder-only mini-Llama transformer implemented in pure Kotlin.
 *
 * Pipeline: byte tokenizer -> token embeddings -> N x (RMSNorm -> RoPE multi-head attention ->
 * residual -> RMSNorm -> SwiGLU feed-forward -> residual) -> final RMSNorm -> output projection ->
 * softmax cross-entropy on the next token.
 *
 * Forward and backward are both written by hand, so the model is actually trainable on a phone
 * CPU. Tensor names and hyperparameters follow llama.cpp conventions, so NexusGgufWriter can emit
 * a file that loads as a normal `llama` architecture model.
 *
 * Default size is deliberately tiny: about 0.79M parameters (vocab 259, dim 128, 4 layers,
 * 4 heads, ffn 256), roughly 50 MB of live tensors during training. That fits in phone RAM.
 */
data class NexusConfig(
    val vocabSize: Int = 259,
    val dim: Int = 128,
    val layers: Int = 4,
    val heads: Int = 4,
    val ffnDim: Int = 256,
    val contextLength: Int = 192
) {
    val headDim: Int get() = dim / heads
    val parameterCount: Long
        get() {
            val perLayer = 2L * dim + 4L * dim * dim + 3L * dim * ffnDim
            return 2L * vocabSize * dim + perLayer * layers
        }
    val liveTensorBytes: Long get() = parameterCount * 4 * 4
}

class NexusWeights(config: NexusConfig) {
    val config = config
    val tokEmb = Array(config.vocabSize) { FloatArray(config.dim) { gauss() * 0.02f } }
    val outNorm = FloatArray(config.dim) { 1f }
    val wOut = Array(config.vocabSize) { FloatArray(config.dim) { gauss() * 0.02f } }
    val attnNorm = Array(config.layers) { FloatArray(config.dim) { 1f } }
    val ffnNorm = Array(config.layers) { FloatArray(config.dim) { 1f } }
    val wq = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) { gauss() * 0.02f } } }
    val wk = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) { gauss() * 0.02f } } }
    val wv = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) { gauss() * 0.02f } } }
    val wo = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) { gauss() * 0.02f } } }
    val wGate = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) { gauss() * 0.02f } } }
    val wUp = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) { gauss() * 0.02f } } }
    val wDown = Array(config.layers) { Array(config.dim) { FloatArray(config.ffnDim) { gauss() * 0.02f } } }
}

class NexusGradients(config: NexusConfig) {
    val tokEmb = Array(config.vocabSize) { FloatArray(config.dim) }
    val outNorm = FloatArray(config.dim)
    val wOut = Array(config.vocabSize) { FloatArray(config.dim) }
    val attnNorm = Array(config.layers) { FloatArray(config.dim) }
    val ffnNorm = Array(config.layers) { FloatArray(config.dim) }
    val wq = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wk = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wv = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wo = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wGate = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) } }
    val wUp = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) } }
    val wDown = Array(config.layers) { Array(config.dim) { FloatArray(config.ffnDim) } }

    fun zero() {
        tokEmb.forEach { it.fill(0f) }
        outNorm.fill(0f)
        wOut.forEach { it.fill(0f) }
        attnNorm.forEach { it.fill(0f) }
        ffnNorm.forEach { it.fill(0f) }
        wq.forEach { layer -> layer.forEach { it.fill(0f) } }
        wk.forEach { layer -> layer.forEach { it.fill(0f) } }
        wv.forEach { layer -> layer.forEach { it.fill(0f) } }
        wo.forEach { layer -> layer.forEach { it.fill(0f) } }
        wGate.forEach { layer -> layer.forEach { it.fill(0f) } }
        wUp.forEach { layer -> layer.forEach { it.fill(0f) } }
        wDown.forEach { layer -> layer.forEach { it.fill(0f) } }
    }
}

class NexusMoments(config: NexusConfig) {
    val tokEmb = Array(config.vocabSize) { FloatArray(config.dim) }
    val tokEmbV = Array(config.vocabSize) { FloatArray(config.dim) }
    val outNorm = FloatArray(config.dim); val outNormV = FloatArray(config.dim)
    val wOut = Array(config.vocabSize) { FloatArray(config.dim) }
    val wOutV = Array(config.vocabSize) { FloatArray(config.dim) }
    val attnNorm = Array(config.layers) { FloatArray(config.dim) }
    val attnNormV = Array(config.layers) { FloatArray(config.dim) }
    val ffnNorm = Array(config.layers) { FloatArray(config.dim) }
    val ffnNormV = Array(config.layers) { FloatArray(config.dim) }
    val wq = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wqV = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wk = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wkV = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wv = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wvV = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wo = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val woV = Array(config.layers) { Array(config.dim) { FloatArray(config.dim) } }
    val wGate = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) } }
    val wGateV = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) } }
    val wUp = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) } }
    val wUpV = Array(config.layers) { Array(config.ffnDim) { FloatArray(config.dim) } }
    val wDown = Array(config.layers) { Array(config.dim) { FloatArray(config.ffnDim) } }
    val wDownV = Array(config.layers) { Array(config.dim) { FloatArray(config.ffnDim) } }
}

private fun gauss(): Float =
    (Random.nextFloat() + Random.nextFloat() + Random.nextFloat() +
            Random.nextFloat() + Random.nextFloat() + Random.nextFloat() - 3f) * 0.5f

private const val RMS_EPS = 1e-5f

class LayerCache(val config: NexusConfig) {
    lateinit var residualIn: Array<FloatArray>
    lateinit var normedA: Array<FloatArray>
    lateinit var q: Array<FloatArray>
    lateinit var k: Array<FloatArray>
    lateinit var v: Array<FloatArray>
    lateinit var attnOut: Array<FloatArray>
    lateinit var residualAfterAttn: Array<FloatArray>
    lateinit var normedF: Array<FloatArray>
    lateinit var gate: Array<FloatArray>
    lateinit var up: Array<FloatArray>
    lateinit var swiglu: Array<FloatArray>
    lateinit var scores: Array<Array<FloatArray>>
}

class ForwardCache {
    var length = 0
    lateinit var finalNormed: Array<FloatArray>
    val layers = ArrayList<LayerCache>()
}

class NexusModel(val config: NexusConfig = NexusConfig()) {
    val weights = NexusWeights(config)
    var trainedSteps = 0L

    private fun rmsNorm(x: FloatArray, g: FloatArray): FloatArray {
        var sum = 0f
        for (value in x) sum += value * value
        val inv = 1f / sqrt(sum / x.size + RMS_EPS)
        return FloatArray(x.size) { i -> x[i] * inv * g[i] }
    }

    private fun rmsNormBackward(
        dy: Array<FloatArray>, x: Array<FloatArray>, g: FloatArray, dg: FloatArray
    ): Array<FloatArray> {
        val n = x.size
        val dim = x[0].size
        val dx = Array(n) { FloatArray(dim) }
        for (t in 0 until n) {
            var sumSq = 0f
            for (value in x[t]) sumSq += value * value
            val inv = 1f / sqrt(sumSq / dim + RMS_EPS)
            val factor = inv * inv * inv / dim
            var dot = 0f
            for (i in 0 until dim) dot += dy[t][i] * g[i] * x[t][i]
            for (i in 0 until dim) {
                dg[i] += dy[t][i] * inv * x[t][i]
                dx[t][i] = inv * g[i] * dy[t][i] - factor * x[t][i] * dot
            }
        }
        return dx
    }

    private fun ropeApply(vector: Array<FloatArray>, position: Int, head: Int, inverse: Boolean) {
        val headDim = config.headDim
        val offset = head * headDim
        val sign = if (inverse) -1f else 1f
        val row = vector[position]
        for (pair in 0 until headDim / 2) {
            val freq = 1f / 10000f.pow(2f * pair / headDim.toFloat())
            val angle = sign * position * freq
            val cos = kotlin.math.cos(angle)
            val sin = kotlin.math.sin(angle)
            val a = row[offset + pair]
            val b = row[offset + headDim / 2 + pair]
            row[offset + pair] = a * cos - b * sin
            row[offset + headDim / 2 + pair] = a * sin + b * cos
        }
    }

    private fun softmaxRow(scores: FloatArray, limit: Int) {
        var max = Float.NEGATIVE_INFINITY
        for (s in 0..limit) if (scores[s] > max) max = scores[s]
        var sum = 0f
        for (s in 0..limit) { val e = exp(scores[s] - max); scores[s] = e; sum += e }
        for (s in 0..limit) scores[s] /= sum
    }

    fun forward(tokens: IntArray): Pair<ForwardCache, Array<FloatArray>> {
        val cache = ForwardCache()
        val length = tokens.size
        cache.length = length
        val dim = config.dim
        val headDim = config.headDim
        var hidden = Array(length) { t -> weights.tokEmb[tokens[t]].copyOf() }
        repeat(config.layers) { layer ->
            val layerCache = LayerCache(config)
            layerCache.residualIn = hidden.map { it.copyOf() }.toTypedArray()
            layerCache.normedA = Array(length) { t -> rmsNorm(hidden[t], weights.attnNorm[layer]) }
            val q = Array(length) { t -> linear(weights.wq[layer], layerCache.normedA[t]) }
            val k = Array(length) { t -> linear(weights.wk[layer], layerCache.normedA[t]) }
            val v = Array(length) { t -> linear(weights.wv[layer], layerCache.normedA[t]) }
            for (position in 0 until length) for (head in 0 until config.heads) {
                ropeApply(q, position, head, inverse = false)
                ropeApply(k, position, head, inverse = false)
            }
            layerCache.q = q; layerCache.k = k; layerCache.v = v
            layerCache.scores = Array(config.heads) { Array(length) { FloatArray(length) } }
            val headsOut = Array(length) { FloatArray(dim) }
            for (head in 0 until config.heads) {
                val offset = head * headDim
                for (t in 0 until length) {
                    val row = layerCache.scores[head][t]
                    for (s in 0..t) {
                        var dot = 0f
                        for (d in 0 until headDim) dot += q[t][offset + d] * k[s][offset + d]
                        row[s] = dot / sqrt(headDim.toDouble()).toFloat()
                    }
                    softmaxRow(row, t)
                    for (s in 0..t) {
                        val weight = row[s]
                        for (d in 0 until headDim) headsOut[t][offset + d] += weight * v[s][offset + d]
                    }
                }
            }
            layerCache.attnOut = headsOut
            val attnProj = Array(length) { t -> linear(weights.wo[layer], headsOut[t]) }
            hidden = Array(length) { t -> add(layerCache.residualIn[t], attnProj[t]) }
            layerCache.residualAfterAttn = hidden.map { it.copyOf() }.toTypedArray()
            layerCache.normedF = Array(length) { t -> rmsNorm(hidden[t], weights.ffnNorm[layer]) }
            val gate = Array(length) { t -> linear(weights.wGate[layer], layerCache.normedF[t]) }
            val up = Array(length) { t -> linear(weights.wUp[layer], layerCache.normedF[t]) }
            val swiglu = Array(length) { t -> FloatArray(config.ffnDim) { f -> silu(gate[t][f]) * up[t][f] } }
            layerCache.gate = gate; layerCache.up = up; layerCache.swiglu = swiglu
            val down = Array(length) { t -> linearFrom(weights.wDown[layer], swiglu[t]) }
            hidden = Array(length) { t -> add(layerCache.residualAfterAttn[t], down[t]) }
            cache.layers.add(layerCache)
        }
        cache.finalNormed = Array(length) { t -> rmsNorm(hidden[t], weights.outNorm) }
        val logits = Array(length) { t -> linear(weights.wOut, cache.finalNormed[t]) }
        return cache to logits
    }

    /** Mean next-token cross-entropy. Fills [grads]. */
    fun lossAndGradients(tokens: IntArray, grads: NexusGradients): Float {
        grads.zero()
        val (cache, logits) = forward(tokens)
        val length = tokens.size
        val dim = config.dim
        val ffn = config.ffnDim
        val headDim = config.headDim
        val positions = (length - 1).coerceAtLeast(1)
        val dHidden = Array(length) { FloatArray(dim) }
        val dLogits = Array(length) { FloatArray(config.vocabSize) }
        var totalLoss = 0f
        for (t in 0 until positions) {
            val target = tokens[t + 1]
            val row = logits[t]
            var max = Float.NEGATIVE_INFINITY
            for (value in row) if (value > max) max = value
            var sum = 0f
            for (v in row.indices) { val e = exp(row[v] - max); row[v] = e; sum += e }
            var prob = 0f
            for (v in row.indices) { row[v] /= sum; if (v == target) prob = row[v] }
            totalLoss += -ln(prob + 1e-9f)
            val scale = 1f / positions
            for (v in row.indices) dLogits[t][v] = row[v] * scale
            dLogits[t][target] -= scale
        }
        for (t in 0 until positions) {
            val gradients = dLogits[t]
            val normed = cache.finalNormed[t]
            for (o in 0 until config.vocabSize) {
                val value = gradients[o]
                if (value == 0f) continue
                val wRow = weights.wOut[o]
                val gRow = grads.wOut[o]
                for (j in 0 until dim) {
                    dHidden[t][j] += value * wRow[j]
                    gRow[j] += value * normed[j]
                }
            }
        }
        var dh = rmsNormBackward(dHidden, cache.finalNormed, weights.outNorm, grads.outNorm)

        for (layer in config.layers - 1 downTo 0) {
            val layerCache = cache.layers[layer]
            // 1) residual split: residualAfterAttn + Down(SwiGLU(FFN(RMSNorm(residualAfterAttn))))
            val dResidualAfterAttn = Array(length) { t -> FloatArray(dim) { dh[t][it] } }
            // 2) FFN branch
            val dDown = Array(length) { FloatArray(ffn) }
            for (t in 0 until length) {
                val error = dh[t]
                for (i in 0 until dim) {
                    val value = error[i]
                    val wRow = weights.wDown[layer][i]
                    val gRow = grads.wDown[layer][i]
                    for (f in 0 until ffn) {
                        dDown[t][f] += value * wRow[f]
                        gRow[f] += value * layerCache.swiglu[t][f]
                    }
                }
            }
            val dGate = Array(length) { FloatArray(ffn) }
            val dUp = Array(length) { FloatArray(ffn) }
            for (t in 0 until length) for (f in 0 until ffn) {
                val pre = layerCache.gate[t][f]
                val s = sigmoid(pre)
                val upstream = dDown[t][f]
                dGate[t][f] = upstream * layerCache.up[t][f] * (s + pre * s * (1f - s))
                dUp[t][f] = upstream * pre * s
            }
            val dNormedF = Array(length) { FloatArray(dim) }
            for (t in 0 until length) {
                val gateRow = dGate[t]; val upRow = dUp[t]
                val gateW = weights.wGate[layer]; val upW = weights.wUp[layer]
                val gateG = grads.wGate[layer]; val upG = grads.wUp[layer]
                val normed = layerCache.normedF[t]
                for (o in 0 until ffn) {
                    val g = gateRow[o]; val u = upRow[o]
                    if (g == 0f && u == 0f) continue
                    val gateRowW = gateW[o]; val upRowW = upW[o]
                    val gateRowG = gateG[o]; val upRowG = upG[o]
                    for (i in 0 until dim) {
                        dNormedF[t][i] += g * gateRowW[i] + u * upRowW[i]
                        gateRowG[i] += g * normed[i]
                        upRowG[i] += u * normed[i]
                    }
                }
            }
            val dFromFfn = rmsNormBackward(dNormedF, layerCache.normedF, weights.ffnNorm[layer], grads.ffnNorm[layer])
            for (t in 0 until length) for (i in 0 until dim) dResidualAfterAttn[t][i] += dFromFfn[t][i]
            // 3) attention output projection
            val dHeads = Array(length) { FloatArray(dim) }
            for (t in 0 until length) {
                val error = dResidualAfterAttn[t]
                for (i in 0 until dim) {
                    val value = error[i]
                    if (value == 0f) continue
                    val wRow = weights.wo[layer][i]
                    val gRow = grads.wo[layer][i]
                    for (j in 0 until dim) {
                        dHeads[t][j] += value * wRow[j]
                        gRow[j] += value * layerCache.attnOut[t][j]
                    }
                }
            }
            // 4) attention core (softmax backward, RoPE inverse, q/k/v grads)
            val dQ = Array(length) { FloatArray(dim) }
            val dK = Array(length) { FloatArray(dim) }
            val dV = Array(length) { FloatArray(dim) }
            val scale = 1f / sqrt(headDim.toDouble()).toFloat()
            for (head in 0 until config.heads) {
                val offset = head * headDim
                for (t in 0 until length) {
                    val probabilities = layerCache.scores[head][t]
                    val grad = dHeads[t]
                    var sumWeighted = 0f
                    for (r in 0..t) {
                        var dot = 0f
                        for (d in 0 until headDim) dot += grad[offset + d] * layerCache.v[r][offset + d]
                        sumWeighted += probabilities[r] * dot
                    }
                    for (s in 0..t) {
                        var dot = 0f
                        for (d in 0 until headDim) dot += grad[offset + d] * layerCache.v[s][offset + d]
                        val ds = probabilities[s] * (dot - sumWeighted)
                        if (ds == 0f) continue
                        for (d in 0 until headDim) {
                            dQ[t][offset + d] += ds * layerCache.k[s][offset + d] * scale
                            dK[s][offset + d] += ds * layerCache.q[t][offset + d] * scale
                            dV[s][offset + d] += probabilities[s] * grad[offset + d]
                        }
                    }
                }
            }
            for (position in 0 until length) for (head in 0 until config.heads) {
                ropeApply(dQ, position, head, inverse = true)
                ropeApply(dK, position, head, inverse = true)
            }
            for (t in 0 until length) {
                val qGrad = dQ[t]; val kGrad = dK[t]; val vGrad = dV[t]
                val normed = layerCache.normedA[t]
                for (o in 0 until dim) {
                    val dq = qGrad[o]; val dk = kGrad[o]; val dv = vGrad[o]
                    if (dq == 0f && dk == 0f && dv == 0f) continue
                    val qW = weights.wq[layer][o]; val kW = weights.wk[layer][o]; val vW = weights.wv[layer][o]
                    val qG = grads.wq[layer][o]; val kG = grads.wk[layer][o]; val vG = grads.wv[layer][o]
                    for (i in 0 until dim) {
                        qG[i] += dq * normed[i]
                        kG[i] += dk * normed[i]
                        vG[i] += dv * normed[i]
                    }
                }
            }
            val dQkv = Array(length) { t ->
                FloatArray(dim) { i ->
                    var acc = 0f
                    for (o in 0 until dim) {
                        acc += dQ[t][o] * weights.wq[layer][o][i] +
                                dK[t][o] * weights.wk[layer][o][i] +
                                dV[t][o] * weights.wv[layer][o][i]
                    }
                    acc
                }
            }
            val dNormedA = rmsNormBackward(dQkv, layerCache.normedA, weights.attnNorm[layer], grads.attnNorm[layer])
            val dPrev = Array(length) { t ->
                FloatArray(dim) { i -> dResidualAfterAttn[t][i] + dNormedA[t][i] }
            }
            dh = dPrev
        }
        for (t in 0 until length) {
            val token = tokens[t]
            val row = grads.tokEmb[token]
            for (j in 0 until dim) row[j] += dh[t][j]
        }
        return totalLoss / positions
    }

    private val lastGradients = NexusGradients(config)
    private val lastMoments = NexusMoments(config)

    fun adamStep(tokens: IntArray, lr: Float): Float {
        val loss = lossAndGradients(tokens, lastGradients)
        trainedSteps++
        val biasCorrection1 = 1f - 0.9f.pow(trainedSteps.toInt())
        val biasCorrection2 = 1f - 0.999f.pow(trainedSteps.toInt())
        fun update(param: FloatArray, grad: FloatArray, m: FloatArray, v: FloatArray) {
            for (i in param.indices) {
                val g = grad[i]
                m[i] = 0.9f * m[i] + 0.1f * g
                v[i] = 0.999f * v[i] + 0.001f * g * g
                val mhat = m[i] / biasCorrection1
                val vhat = v[i] / biasCorrection2
                param[i] -= lr * mhat / (sqrt(vhat) + 1e-8f)
            }
        }
        fun update2(param: Array<FloatArray>, grad: Array<FloatArray>, m: Array<FloatArray>, v: Array<FloatArray>) {
            for (r in param.indices) update(param[r], grad[r], m[r], v[r])
        }
        for (i in weights.tokEmb.indices) update(weights.tokEmb[i], lastGradients.tokEmb[i], lastMoments.tokEmb[i], lastMoments.tokEmbV[i])
        update2(weights.wOut, lastGradients.wOut, lastMoments.wOut, lastMoments.wOutV)
        update(weights.outNorm, lastGradients.outNorm, lastMoments.outNorm, lastMoments.outNormV)
        for (l in 0 until config.layers) {
            update(weights.attnNorm[l], lastGradients.attnNorm[l], lastMoments.attnNorm[l], lastMoments.attnNormV[l])
            update(weights.ffnNorm[l], lastGradients.ffnNorm[l], lastMoments.ffnNorm[l], lastMoments.ffnNormV[l])
            update2(weights.wq[l], lastGradients.wq[l], lastMoments.wq[l], lastMoments.wqV[l])
            update2(weights.wk[l], lastGradients.wk[l], lastMoments.wk[l], lastMoments.wkV[l])
            update2(weights.wv[l], lastGradients.wv[l], lastMoments.wv[l], lastMoments.wvV[l])
            update2(weights.wo[l], lastGradients.wo[l], lastMoments.wo[l], lastMoments.woV[l])
            update2(weights.wGate[l], lastGradients.wGate[l], lastMoments.wGate[l], lastMoments.wGateV[l])
            update2(weights.wUp[l], lastGradients.wUp[l], lastMoments.wUp[l], lastMoments.wUpV[l])
            update2(weights.wDown[l], lastGradients.wDown[l], lastMoments.wDown[l], lastMoments.wDownV[l])
        }
        return loss
    }

    fun lossOnly(tokens: IntArray): Float {
        val (_, logits) = forward(tokens)
        var total = 0f
        for (t in 0 until tokens.size - 1) {
            val row = logits[t]
            var max = Float.NEGATIVE_INFINITY
            for (value in row) if (value > max) max = value
            var sum = 0f
            for (v in row.indices) { val e = exp(row[v] - max); row[v] = e; sum += e }
            val target = tokens[t + 1]
            var prob = 0f
            for (v in row.indices) { row[v] /= sum; if (v == target) prob = row[v] }
            total += -ln(prob + 1e-9f)
        }
        return total / (tokens.size - 1)
    }

    fun generate(seed: List<Int>, maxTokens: Int, temperature: Float = 0.8f): List<Int> {
        val tokens = seed.toMutableList()
        repeat(maxTokens) {
            if (tokens.size >= config.contextLength) return@repeat
            val window = tokens.takeLast(config.contextLength).toIntArray()
            val (_, logits) = forward(window)
            val last = logits[logits.size - 1]
            var max = Float.NEGATIVE_INFINITY
            for (value in last) if (value > max) max = value
            val weightsRow = FloatArray(last.size) { i -> exp((last[i] - max) / temperature.coerceAtLeast(0.05f)) }
            var sum = 0f
            for (value in weightsRow) sum += value
            var r = Random.nextFloat() * sum
            var picked = 0
            for (v in weightsRow.indices) { r -= weightsRow[v]; if (r <= 0f) { picked = v; break } }
            if (picked == 2) return@repeat
            tokens.add(picked)
        }
        return tokens
    }

    /**
     * Deterministic decoding (argmax) used for validation. Unlike sampling it always picks the
     * most likely token, so the same model and prompt always produce the same answer.
     */
    @Synchronized
    fun greedyGenerate(seed: List<Int>, maxTokens: Int): List<Int> {
        val tokens = seed.toMutableList()
        repeat(maxTokens) {
            if (tokens.size >= config.contextLength) return@repeat
            val window = tokens.takeLast(config.contextLength).toIntArray()
            val (_, logits) = forward(window)
            val last = logits[logits.size - 1]
            var bestIndex = 0
            var bestValue = Float.NEGATIVE_INFINITY
            for (index in last.indices) if (last[index] > bestValue) { bestValue = last[index]; bestIndex = index }
            if (bestIndex == 2) return@repeat
            tokens.add(bestIndex)
        }
        return tokens
    }

    private class Probe(val name: String, val param: FloatArray, val grads: () -> FloatArray, val index: Int)

    /**
     * Central finite-difference check: compares the analytic gradient in [lastGradients] against
     * the loss computed by the forward pass. Run this before trusting training.
     */
    fun gradientCheck(tokens: IntArray): String {
        lossAndGradients(tokens, lastGradients)
        val report = StringBuilder()
        report.append("Численная проверка градиентов\n")
        report.append("Base loss: ").append("%.5f".format(lossOnly(tokens))).append("\n")
        val epsilon = 1e-3f
        var worst = 0f
        var worstName = "-"
        val probes = listOf(
            Probe("tokEmb", weights.tokEmb[5], { lastGradients.tokEmb[5] }, 4),
            Probe("tokEmb", weights.tokEmb[9], { lastGradients.tokEmb[9] }, 7),
            Probe("outNorm", weights.outNorm, { lastGradients.outNorm }, 3),
            Probe("wOut", weights.wOut[4], { lastGradients.wOut[4] }, 5),
            Probe("attnNorm", weights.attnNorm[0], { lastGradients.attnNorm[0] }, 1),
            Probe("ffnNorm", weights.ffnNorm[0], { lastGradients.ffnNorm[0] }, 1),
            Probe("wq", weights.wq[0][2], { lastGradients.wq[0][2] }, 3),
            Probe("wk", weights.wk[0][2], { lastGradients.wk[0][2] }, 3),
            Probe("wv", weights.wv[0][2], { lastGradients.wv[0][2] }, 3),
            Probe("wo", weights.wo[0][2], { lastGradients.wo[0][2] }, 3),
            Probe("wGate", weights.wGate[0][3], { lastGradients.wGate[0][3] }, 2),
            Probe("wUp", weights.wUp[0][3], { lastGradients.wUp[0][3] }, 2),
            Probe("wDown", weights.wDown[0][1], { lastGradients.wDown[0][1] }, 4)
        )
        probes.forEach { probe ->
            val original = probe.param[probe.index]
            probe.param[probe.index] = original + epsilon
            val up = lossOnly(tokens)
            probe.param[probe.index] = original - epsilon
            val down = lossOnly(tokens)
            probe.param[probe.index] = original
            val numeric = (up - down) / (2f * epsilon)
            val analytic = probe.grads()[probe.index]
            val error = kotlin.math.abs(analytic - numeric)
            if (error > worst) { worst = error; worstName = "${probe.name}[${probe.index}]" }
            report.append("${probe.name}[${probe.index}] analytic=")
                .append("%.6f".format(analytic)).append(" numeric=").append("%.6f".format(numeric))
                .append(" err=").append("%.2e".format(error)).append("\n")
        }
        report.append("Максимальное расхождение: ").append("%.2e".format(worst))
            .append(" (").append(worstName).append(")")
        return report.toString()
    }
}

private fun linear(matrix: Array<FloatArray>, vector: FloatArray): FloatArray {
    val out = FloatArray(matrix.size)
    for (o in matrix.indices) {
        val row = matrix[o]
        var sum = 0f
        for (i in vector.indices) sum += row[i] * vector[i]
        out[o] = sum
    }
    return out
}

private fun linearFrom(matrix: Array<FloatArray>, vector: FloatArray): FloatArray {
    val out = FloatArray(matrix.size)
    for (o in matrix.indices) {
        val row = matrix[o]
        var sum = 0f
        for (i in vector.indices) sum += row[i] * vector[i]
        out[o] = sum
    }
    return out
}

private fun add(a: FloatArray, b: FloatArray): FloatArray = FloatArray(a.size) { a[it] + b[it] }
private fun silu(x: Float): Float = x / (1f + exp(-x))
private fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))
