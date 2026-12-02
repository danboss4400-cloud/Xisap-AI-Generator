package com.neuralforge.studio

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.ui.platform.LocalContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.net.URLEncoder
import java.util.concurrent.TimeUnit
import kotlin.math.*
import kotlin.random.Random

/** Hardware estimates are estimates, not measurements or guarantees. */
object PocoX6ProHardware {
    const val DEVICE_NAME = "Poco X6 Pro (Dimensity 8300 Ultra)"
    const val EFFECTIVE_GFLOPS_FP32 = 48.0
    const val THROTTLING_FACTOR = 0.72
    const val AVAILABLE_APP_RAM_GB = 5.5
}

enum class ModelArch(val title: String, val desc: String, val memMultiplier: Float, val flopsFactor: Float) {
    TRANSFORMER("Transformer (Llama-3 style)", "RoPE + SwiGLU + GQA. Стандарт для LLM.", 1f, 6f),
    MAMBA("Mamba-2 (State Space Model)", "Линейная сложность O(N), экономит память.", .75f, 4.2f),
    MOE("Mixtral MoE (8x Experts)", "Разреженная активация экспертов.", 1.4f, 2.2f),
    RWKV("RWKV-v6 (Linear Attention)", "Гибрид RNN и Transformer.", .65f, 3.8f),
    LSTM("Bi-LSTM + Cross-Attention", "Рекуррентная сеть для последовательностей.", .5f, 3f),
    CNN_1D("WaveNet / 1D-ResNet", "Сверточная сеть для паттернов.", .4f, 2.5f)
}
enum class OptimizerType(val memOverhead: Float) { AdamW(2f), Lion(1f), SGD_Momentum(1f), Adafactor(.5f) }
enum class QuantizationType(val bits: Int) { FP32(32), FP16(16), INT8(8), INT4(4) }
data class TrainingSample(val input: String, val target: String)

enum class AgentStatus(val label: String, val color: Color) {
    IDLE("Готов к работе", Color(0xFF9E9E9E)),
    CHECKING_NET("Проверка интернета и API…", Color(0xFFFFAB40)),
    CURL_FETCHING("cURL загружает источник…", Color(0xFF00E5FF)),
    AI_PARSING("AI API обрабатывает текст…", Color(0xFF7C4DFF)),
    TRAINING("Локальное демо-обучение…", Color(0xFF00E676)),
    ERROR("Ошибка операции", Color(0xFFFF5252))
}

/** Small character-level demonstration model. It does not train the configured large model. */
class MicroNeuralEngine {
    private val vocabSize = 128
    private val hiddenSize = 64
    private val w1 = Array(vocabSize) { FloatArray(hiddenSize) { (Random.nextFloat() - .5f) * .2f } }
    private val w2 = Array(hiddenSize) { FloatArray(vocabSize) { (Random.nextFloat() - .5f) * .2f } }

    @Synchronized fun trainStep(samples: List<TrainingSample>, lr: Float): Pair<Float, Float> {
        if (samples.isEmpty()) return 2.5f to .05f
        var loss = 0f; var correct = 0; var count = 0
        for (sample in samples) {
            val text = "${sample.input} -> ${sample.target}"
            for (i in 0 until text.length - 1) {
                val x = text[i].code.coerceIn(0, vocabSize - 1)
                val y = text[i + 1].code.coerceIn(0, vocabSize - 1)
                val h = FloatArray(hiddenSize) { j -> tanh(w1[x][j]) }
                val logits = FloatArray(vocabSize) { k -> (0 until hiddenSize).sumOf { j -> (h[j] * w2[j][k]).toDouble() }.toFloat() }
                val maxLogit = logits.maxOrNull() ?: 0f
                val probs = FloatArray(vocabSize) { k -> exp((logits[k] - maxLogit).coerceIn(-20f, 20f)) }
                val denom = probs.sum().coerceAtLeast(1e-9f)
                for (k in probs.indices) probs[k] /= denom
                loss += -ln(probs[y] + 1e-9f)
                if (probs.indices.maxByOrNull { probs[it] } == y) correct++
                count++
                val d = probs.copyOf(); d[y] -= 1f
                val dh = FloatArray(hiddenSize)
                for (j in 0 until hiddenSize) {
                    var g = 0f
                    for (k in 0 until vocabSize) { g += d[k] * w2[j][k]; w2[j][k] -= lr * d[k] * h[j] }
                    dh[j] = g * (1f - h[j] * h[j]); w1[x][j] -= lr * dh[j]
                }
            }
        }
        return (loss / count.coerceAtLeast(1)) to (correct.toFloat() / count.coerceAtLeast(1))
    }

    @Synchronized fun exportWeights(): NexusGgufExporter.Weights {
        val input = FloatArray(vocabSize * hiddenSize)
        val output = FloatArray(hiddenSize * vocabSize)
        for (row in 0 until vocabSize) w1[row].copyInto(input, row * hiddenSize)
        for (row in 0 until hiddenSize) w2[row].copyInto(output, row * vocabSize)
        return NexusGgufExporter.Weights(vocabSize, hiddenSize, input, output)
    }

    @Synchronized fun generate(prompt: String, maxTokens: Int = 70, temp: Float = .7f): String {
        if (prompt.isEmpty()) return ""
        val result = StringBuilder(prompt); var current = prompt.last()
        repeat(maxTokens) {
            val x = current.code.coerceIn(0, vocabSize - 1)
            val h = FloatArray(hiddenSize) { j -> tanh(w1[x][j]) }
            val logits = FloatArray(vocabSize) { k -> (0 until hiddenSize).sumOf { j -> (h[j] * w2[j][k]).toDouble() }.toFloat() / temp.coerceAtLeast(.1f) }
            val maxLogit = logits.maxOrNull() ?: 0f
            val probs = FloatArray(vocabSize) { k -> exp((logits[k] - maxLogit).coerceIn(-20f, 20f)) }
            val denom = probs.sum().coerceAtLeast(1e-9f); for (i in probs.indices) probs[i] /= denom
            val r = Random.nextFloat(); var cumulative = 0f; var next = 32
            for (i in 32 until vocabSize) { cumulative += probs[i]; if (r <= cumulative) { next = i; break } }
            current = next.toChar(); result.append(current)
        }
        return result.toString()
    }
}

fun formatDuration(seconds: Double): String = when {
    !seconds.isFinite() -> "∞"
    seconds < 1 -> "${(seconds * 1000).toInt()} мс"
    seconds < 60 -> "${"%.1f".format(seconds)} сек"
    seconds < 3600 -> "${"%.1f".format(seconds / 60)} мин"
    seconds < 86400 -> "${"%.1f".format(seconds / 3600)} ч"
    seconds < 31536000 -> "${"%.1f".format(seconds / 86400)} дн"
    else -> "${"%.1f".format(seconds / 31536000)} лет"
}
fun formatParamLabel(millions: Double): String = when {
    millions < 1 -> "${(millions * 1000).toInt()}K"
    millions < 1000 -> "${"%.1f".format(millions)}M"
    else -> "${"%.2f".format(millions / 1000)}B"
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NeuralForgeScreen() {
    var tab by remember { mutableIntStateOf(0) }
    val scope = rememberCoroutineScope()
    val client = remember { OkHttpClient.Builder().connectTimeout(8, TimeUnit.SECONDS).readTimeout(25, TimeUnit.SECONDS).build() }
    var arch by remember { mutableStateOf(ModelArch.TRANSFORMER) }
    var params by remember { mutableDoubleStateOf(50.0) }
    var paramText by remember { mutableStateOf("50") }
    var sliderPos by remember { mutableFloatStateOf(log10(50.0).toFloat()) }
    var epochs by remember { mutableIntStateOf(10) }
    var tokensPerSample by remember { mutableIntStateOf(128) }
    var optimizer by remember { mutableStateOf(OptimizerType.AdamW) }
    var quant by remember { mutableStateOf(QuantizationType.INT4) }
    var lr by remember { mutableFloatStateOf(.005f) }
    var lora by remember { mutableStateOf(true) }
    var endpoint by remember { mutableStateOf("https://anyrouter.dev/v1/chat/completions") }
    var apiKey by remember { mutableStateOf("") }
    var teacherModel by remember { mutableStateOf("gpt-4o-mini") }
    var agentStatus by remember { mutableStateOf(AgentStatus.IDLE) }
    var internetAvailable by remember { mutableStateOf<Boolean?>(null) }
    var apiAvailable by remember { mutableStateOf<Boolean?>(null) }
    var lastNetworkCheck by remember { mutableStateOf("Проверка ещё не выполнялась") }
    var networkCheckNonce by remember { mutableIntStateOf(0) }
    var query by remember { mutableStateOf("Нейросети и машинное обучение") }
    var scraped by remember { mutableStateOf("Введи тему или ссылку, чтобы собрать данные.") }
    var fetching by remember { mutableStateOf(false) }
    val dataset = remember { mutableStateListOf(
        TrainingSample("Привет, кто ты?", "Я демонстрационная нейросеть."),
        TrainingSample("Какой процессор стоит в Poco X6 Pro?", "MediaTek Dimensity 8300 Ultra."),
        TrainingSample("Как работает LoRA?", "Обучаются низкоранговые матрицы.")
    ) }
    val engine = remember { MicroNeuralEngine() }
    var training by remember { mutableStateOf(false) }
    var step by remember { mutableIntStateOf(0) }
    var epoch by remember { mutableIntStateOf(0) }
    val losses = remember { mutableStateListOf<Float>() }
    val accuracies = remember { mutableStateListOf<Float>() }
    val logs = remember { mutableStateListOf("[INFO] NexusAI Studio Core готов. Локально обучается только MicroNeuralEngine.") }
    var prompt by remember { mutableStateOf("Привет") }
    var output by remember { mutableStateOf("") }
    var temperature by remember { mutableFloatStateOf(.7f) }
    val androidContext = LocalContext.current
    var exportBusy by remember { mutableStateOf(false) }
    var exportStatus by remember { mutableStateOf("GGUF сохранит фактические 16K параметров демо-модели. Поле масштаба — только оценка и не меняет размер весов.") }
    var importBusy by remember { mutableStateOf(false) }
    var importStatus by remember { mutableStateOf("Импорт ещё не выполнялся. Выбери готовый .gguf для копии в Downloads.") }

    fun log(message: String) {
        logs.add(0, message)
        if (logs.size > 120) logs.removeAt(logs.lastIndex)
    }
    fun setParams(value: Double) {
        params = value.coerceAtLeast(.01)
        paramText = if (params >= 10) params.toLong().toString() else "%.2f".format(params)
        sliderPos = log10(params).toFloat().coerceIn(-2f, 5f)
    }

    val ggufPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) {
            importStatus = "Файл не выбран"
        } else {
            importBusy = true
            scope.launch {
                val outcome = withContext(Dispatchers.IO) {
                    GgufFileIo.inspect(androidContext, uri).mapCatching { summary ->
                        summary to GgufFileIo.importToDownloads(androidContext, uri, summary).getOrThrow()
                    }
                }
                outcome.onSuccess { (summary, path) ->
                    importStatus = "Скопирован ${summary.fileName}: arch=${summary.architecture}, GGUF v${summary.version}, тензоров ${summary.tensorCount}, metadata ${summary.metadataCount}, ${summary.sizeBytes / (1024 * 1024)} МБ → $path. Байты не изменены."
                    log("[GGUF IMPORT] $importStatus")
                    Toast.makeText(androidContext, "Сохранено: $path", Toast.LENGTH_LONG).show()
                }.onFailure { error ->
                    importStatus = "Ошибка импорта: ${error.message}"
                    log("[GGUF IMPORT ERROR] ${error.message}")
                    Toast.makeText(androidContext, importStatus, Toast.LENGTH_LONG).show()
                }
                importBusy = false
            }
        }
    }

    val weightMb = params * (quant.bits / 8.0) * arch.memMultiplier
    val ramGb = if (lora) weightMb / 1024 * (1.15 + .05 * optimizer.memOverhead) else weightMb / 1024 * (2 + optimizer.memOverhead)
    val datasetTokens = (dataset.size * tokensPerSample).coerceAtLeast(512)
    val flopsEpoch = params * 1e6 * datasetTokens * arch.flopsFactor * (if (lora) .65 else 1.0)
    val swapping = ramGb > PocoX6ProHardware.AVAILABLE_APP_RAM_GB
    val speed = PocoX6ProHardware.EFFECTIVE_GFLOPS_FP32 * 1e9 * PocoX6ProHardware.THROTTLING_FACTOR * (if (swapping) .055 else 1.0)
    val secondsEpoch = flopsEpoch / speed
    val totalSeconds = secondsEpoch * epochs
    val layers = (2 * ln(params + 1) * 2.2).toInt().coerceAtLeast(2)
    val hidden = sqrt(params * 1e6 / (12 * layers)).toInt().coerceAtLeast(64)

    LaunchedEffect(endpoint, networkCheckNonce) {
        while (isActive) {
            if (!training && !fetching) agentStatus = AgentStatus.CHECKING_NET
            try {
                val result = withContext(Dispatchers.IO) {
                    val internetOk = try {
                        val request = Request.Builder().url("https://connectivitycheck.gstatic.com/generate_204").get().build()
                        client.newCall(request).execute().use { it.code in 200..399 }
                    } catch (_: Exception) { false }
                    val endpointUrl = endpoint.trim()
                    val apiOk = if (endpointUrl.startsWith("https://") || endpointUrl.startsWith("http://")) {
                        try {
                            val request = Request.Builder().url(endpointUrl).head().build()
                            client.newCall(request).execute().use { it.code < 500 }
                        } catch (_: Exception) { false }
                    } else false
                    Triple(internetOk, apiOk, if (apiOk) "Endpoint ответил на HEAD" else "API не ответил на HEAD; проверка может быть ограничена роутером")
                }
                internetAvailable = result.first
                apiAvailable = result.second
                lastNetworkCheck = result.third
            } catch (e: Exception) {
                internetAvailable = false
                apiAvailable = false
                lastNetworkCheck = "Проверка недоступна: ${e.message ?: "ошибка сети"}"
            }
            if (!training && !fetching && agentStatus == AgentStatus.CHECKING_NET) agentStatus = AgentStatus.IDLE
            delay(30_000)
        }
    }

    LaunchedEffect(training) {
        if (training) {
            agentStatus = AgentStatus.TRAINING
            log("[NOTICE] RAM и ETA — приблизительные оценки. Большая конфигурация не обучается этим локальным движком.")
            log("[TRAIN] Демонстрационный MicroNeuralEngine обучается на CPU.")
            while (training) {
                delay(110)
                step++
                if (step % 10 == 0) epoch++
                val (loss, acc) = withContext(Dispatchers.Default) { engine.trainStep(dataset.toList(), lr * 10) }
                losses.add(loss); accuracies.add(acc)
                if (losses.size > 60) losses.removeAt(0)
                if (accuracies.size > 60) accuracies.removeAt(0)
                if (step % 5 == 0) log("[STEP $step] Loss ${"%.4f".format(loss)} | Acc ${"%.1f".format(acc * 100)}%")
            }
        } else if (agentStatus == AgentStatus.TRAINING) {
            agentStatus = AgentStatus.IDLE
        }
    }

    Scaffold(topBar = {
        TopAppBar(title = { Column {
            Text("NEXUSAI STUDIO CORE", fontWeight = FontWeight.Bold, fontSize = 16.sp, color = MaterialTheme.colorScheme.primary)
            Text("${formatParamLabel(params)} params • ETA: ${formatDuration(totalSeconds)}", fontSize = 11.sp)
        } }, actions = {
            AssistChip(onClick = { tab = 4 }, label = { Text("${"%.2f".format(ramGb)} GB", color = if (swapping) Color(0xFFFF5252) else Color(0xFF00E5FF)) })
        })
    }, bottomBar = {
        NavigationBar {
            listOf("Модель", "AI Поиск", "Обучение", "Тест ИИ", "X6 Pro").forEachIndexed { index, label ->
                val icons = listOf(Icons.Default.Tune, Icons.Default.TravelExplore, Icons.Default.Timeline, Icons.Default.Chat, Icons.Default.Speed)
                NavigationBarItem(selected = tab == index, onClick = { tab = index }, icon = { Icon(icons[index], null) }, label = { Text(label, fontSize = 10.sp) })
            }
        }
    }) { padding ->
        Column(Modifier.padding(padding).fillMaxSize()) {
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = androidx.compose.foundation.BorderStroke(1.dp, agentStatus.color)
            ) {
                Row(Modifier.padding(12.dp).fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Box(Modifier.size(14.dp).background(agentStatus.color, CircleShape))
                    Column(Modifier.weight(1f)) {
                        Text(agentStatus.label, color = agentStatus.color, fontWeight = FontWeight.Bold, fontSize = 13.sp)
                        Text("Интернет: ${internetAvailable?.let { if (it) "доступен" else "нет связи" } ?: "проверяю"} • API: ${apiAvailable?.let { if (it) "отвечает" else "нет ответа" } ?: "проверяю"}", fontSize = 11.sp, color = Color.Gray)
                        Text(lastNetworkCheck, fontSize = 10.sp, color = Color.Gray)
                    }
                    TextButton(onClick = { networkCheckNonce++ }) { Text("Проверить") }
                }
            }
            Box(Modifier.weight(1f).fillMaxWidth()) {
                when (tab) {
                    0 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Масштаб модели (конфигурация, не обучаемый размер)", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Card(Modifier.fillMaxWidth().border(1.dp, Color(0xFF00E5FF), RoundedCornerShape(12.dp))) {
                            Column(Modifier.padding(12.dp)) {
                                Text("Расчётная RAM: ${"%.2f".format(ramGb)} ГБ${if (swapping) " — оценка выше лимита" else ""}")
                                Text("1 эпоха: ${formatDuration(secondsEpoch)} | $epochs эпох: ${formatDuration(totalSeconds)}", fontWeight = FontWeight.Bold)
                                Text("Это грубая оценка; большие модели на телефоне не обучаются.", fontSize = 11.sp, color = Color.Gray)
                            }
                        }
                        Text("Параметры: ${formatParamLabel(params)}")
                        Slider(sliderPos, { setParams(10.0.pow(it.toDouble())) }, valueRange = -2f..5f)
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            OutlinedTextField(paramText, { text -> paramText = text; text.toDoubleOrNull()?.takeIf { it > 0 }?.let { params = it; sliderPos = log10(it).toFloat().coerceIn(-2f, 5f) } }, label = { Text("Точно (млн)") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), modifier = Modifier.weight(1.3f))
                            FilledTonalButton(onClick = { setParams(params / 10) }, modifier = Modifier.weight(.7f)) { Text("÷10") }
                            FilledTonalButton(onClick = { setParams(params * 10) }, modifier = Modifier.weight(.7f)) { Text("×10") }
                            FilledTonalButton(onClick = { setParams(params + 100) }, modifier = Modifier.weight(.8f)) { Text("+100M", fontSize = 11.sp) }
                        }
                        Text("Эпохи: $epochs")
                        Slider(epochs.toFloat(), { epochs = it.toInt().coerceAtLeast(1) }, valueRange = 1f..100f)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { StatBadge("Слои: $layers", Modifier.weight(1f)); StatBadge("Hidden: $hidden", Modifier.weight(1f)); StatBadge("Веса: ${"%.1f".format(weightMb)} МБ", Modifier.weight(1f)) }
                        HorizontalDivider(); Text("Архитектура", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        ModelArch.entries.forEach { item -> Card(onClick = { arch = item }, modifier = Modifier.fillMaxWidth().border(1.dp, if (arch == item) MaterialTheme.colorScheme.primary else Color.Transparent, RoundedCornerShape(10.dp))) { Column(Modifier.padding(10.dp)) { Text(item.title, fontWeight = FontWeight.Bold); Text(item.desc, fontSize = 11.sp, color = Color.Gray) } } }
                        Text("Квантование")
                        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) { QuantizationType.entries.forEach { q -> FilterChip(quant == q, { quant = q }, label = { Text(q.name) }) } }
                        Row(verticalAlignment = Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Text("LoRA / Rank 16", fontWeight = FontWeight.Bold); Text("Параметр оценки памяти; движок не реализует QLoRA.", fontSize = 11.sp, color = Color.Gray) }; Switch(lora, { lora = it }) }
                        Text("Оптимизатор оценки")
                        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) { OptimizerType.entries.forEach { item -> FilterChip(optimizer == item, { optimizer = item }, label = { Text(item.name) }) } }
                    }
                    1 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("NexusAI Studio Core • сбор данных и API", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Скачивает источник, затем отправляет текст в OpenAI-совместимый API. Этап и ошибки видны в статусе и логах.", fontSize = 11.sp, color = Color.Gray)
                        OutlinedTextField(endpoint, { endpoint = it }, label = { Text("API Endpoint: AnyRouter, OpenRouter, DeepSeek, Ollama") }, modifier = Modifier.fillMaxWidth())
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(apiKey, { apiKey = it }, label = { Text("API Key (необязательно)") }, modifier = Modifier.weight(1f))
                            OutlinedTextField(teacherModel, { teacherModel = it }, label = { Text("Модель") }, modifier = Modifier.weight(.8f))
                        }
                        OutlinedTextField(query, { query = it }, label = { Text("Тема или URL источника") }, modifier = Modifier.fillMaxWidth())
                        Button(enabled = !fetching, onClick = {
                            fetching = true
                            agentStatus = AgentStatus.CHECKING_NET
                            scope.launch {
                                try {
                                    log("[NET] Проверяю источник и начинаю сбор…")
                                    val text = withContext(Dispatchers.IO) {
                                        val sourceUrl = if (query.startsWith("http://") || query.startsWith("https://")) query else "https://ru.wikipedia.org/w/api.php?action=query&list=search&srsearch=${URLEncoder.encode(query, "UTF-8")}&format=json&utf8=1"
                                        withContext(Dispatchers.Main) { agentStatus = AgentStatus.CURL_FETCHING; log("[cURL] GET $sourceUrl") }
                                        val request = Request.Builder().url(sourceUrl).header("User-Agent", "NexusAI-Studio-Core/1.0").build()
                                        client.newCall(request).execute().use { response ->
                                            val body = response.body?.string().orEmpty()
                                            if (!response.isSuccessful) error("Источник HTTP ${response.code}: ${body.take(200)}")
                                            if (sourceUrl.contains("w/api.php")) {
                                                val hits = JSONObject(body).optJSONObject("query")?.optJSONArray("search") ?: JSONArray()
                                                (0 until hits.length()).joinToString(" ") { hits.getJSONObject(it).optString("title") + ": " + hits.getJSONObject(it).optString("snippet").replace(Regex("<[^>]*>"), " ") }
                                            } else body.replace(Regex("<script[\\s\\S]*?</script>|<style[\\s\\S]*?</style>|<[^>]*>"), " ").replace(Regex("\\s+"), " ").trim()
                                        }.take(2500)
                                    }
                                    scraped = text
                                    internetAvailable = true
                                    if (text.isNotBlank()) {
                                        agentStatus = AgentStatus.AI_PARSING
                                        log("[AI API] Отправляю ${text.length} символов на endpoint")
                                        val content = withContext(Dispatchers.IO) {
                                            val json = JSONObject().put("model", teacherModel).put("messages", JSONArray().put(JSONObject().put("role", "system").put("content", "Создай пять обучающих пар. Каждая строка строго Q: вопрос | A: ответ")).put(JSONObject().put("role", "user").put("content", text.take(1800))))
                                            val requestBuilder = Request.Builder().url(endpoint).post(json.toString().toRequestBody("application/json".toMediaType()))
                                                                                        if (apiKey.isNotBlank()) requestBuilder.header("Authorization", "Bearer $apiKey")
                                            client.newCall(requestBuilder.build()).execute().use { response ->
                                                val responseBody = response.body?.string().orEmpty()
                                                if (!response.isSuccessful) error("API HTTP ${response.code}: ${responseBody.take(250)}")
                                                JSONObject(responseBody).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
                                            }
                                        }
                                        var added = 0
                                        content.lineSequence().filter { it.contains("|") }.forEach { line ->
                                            val pair = line.split("|", limit = 2)
                                            if (pair.size == 2) { dataset.add(TrainingSample(pair[0].substringAfter("Q:").trim(), pair[1].substringAfter("A:").trim())); added++ }
                                        }
                                        apiAvailable = true
                                        log("[AI API] Ответ получен; добавлено примеров: $added")
                                    } else {
                                        val chunks = text.split(Regex("[.!?]\\s+")).filter { it.length > 15 }
                                        for (i in 0 until chunks.lastIndex step 2) dataset.add(TrainingSample(chunks[i].take(100), chunks[i + 1].take(120)))
                                        log("[LOCAL] Данные скачаны; добавлено локальных пар: ${chunks.size / 2}")
                                    }
                                } catch (e: Exception) {
                                    agentStatus = AgentStatus.ERROR
                                    val message = e.message ?: "Неизвестная ошибка"
                                    if (message.contains("API HTTP")) apiAvailable = false else internetAvailable = false
                                    log("[ERROR] $message")
                                } finally {
                                    fetching = false
                                    if (agentStatus != AgentStatus.ERROR) agentStatus = AgentStatus.IDLE
                                }
                            }
                        }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.CloudSync, null); Spacer(Modifier.width(8.dp)); Text(if (fetching) "Обработка…" else "Собрать данные и отправить через API")
                        }
                        Text("Без API key заголовок авторизации не отправляется. Для удалённых сервисов используйте HTTPS.", fontSize = 11.sp, color = Color.Gray)
                        Card(Modifier.fillMaxWidth()) { Column(Modifier.padding(12.dp)) { Text("Примеров: ${dataset.size}", fontWeight = FontWeight.Bold); Text(scraped.take(500), fontSize = 11.sp, fontFamily = FontFamily.Monospace, color = Color.Gray) } }
                    }
                    2 -> Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            Button(onClick = { training = !training }, modifier = Modifier.weight(1f), colors = ButtonDefaults.buttonColors(containerColor = if (training) Color(0xFFFF5252) else MaterialTheme.colorScheme.primary)) { Icon(if (training) Icons.Default.Stop else Icons.Default.PlayArrow, null); Text(if (training) "Стоп" else "Старт") }
                            OutlinedButton(onClick = { losses.clear(); accuracies.clear(); step = 0; epoch = 0; log("[SYSTEM] Прогресс сброшен") }) { Text("Сброс") }
                        }
                        Text("Это обучает только маленький локальный MicroNeuralEngine; выбранное число параметров — конфигурационная оценка.", fontSize = 11.sp, color = Color.Gray)
                        Text("Learning Rate: ${"%.5f".format(lr)}")
                        Slider(lr, { lr = it }, valueRange = .0001f.. .02f)
                        Card(Modifier.fillMaxWidth().height(165.dp)) {
                            Column(Modifier.padding(12.dp)) {
                                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) { Text("Loss ${"%.3f".format(losses.lastOrNull() ?: 0f)}", color = Color.Red); Text("Epoch $epoch • Step $step"); Text("Acc ${"%.1f".format((accuracies.lastOrNull() ?: 0f) * 100)}%", color = Color.Green) }
                                Canvas(Modifier.fillMaxSize()) {
                                    if (losses.size > 1) {
                                        val maxLoss = (losses.maxOrNull() ?: 1f).coerceAtLeast(1f); val dx = size.width / (losses.size - 1); val lp = Path(); val ap = Path()
                                        losses.forEachIndexed { i, v -> val x = i * dx; val y = size.height - v / maxLoss * size.height; if (i == 0) lp.moveTo(x, y) else lp.lineTo(x, y) }
                                        accuracies.forEachIndexed { i, v -> val x = i * dx; val y = size.height - v.coerceIn(0f, 1f) * size.height; if (i == 0) ap.moveTo(x, y) else ap.lineTo(x, y) }
                                        drawPath(lp, Color(0xFFFF5252), style = Stroke(4f)); drawPath(ap, Color(0xFF00E676), style = Stroke(4f))
                                    }
                                }
                            }
                        }
                        LazyColumn(Modifier.fillMaxSize().background(Color(0xFF090C10), RoundedCornerShape(8.dp)).padding(8.dp)) { items(logs) { Text(it, fontFamily = FontFamily.Monospace, fontSize = 11.sp, color = Color(0xFF8B949E)) } }
                    }
                    3 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Локальная генерация (символьное демо)", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        OutlinedTextField(prompt, { prompt = it }, label = { Text("Промпт") }, modifier = Modifier.fillMaxWidth())
                        Text("Temperature: ${"%.2f".format(temperature)}"); Slider(temperature, { temperature = it }, valueRange = .1f..1.5f)
                        Button(onClick = { output = engine.generate(prompt, 80, temperature) }, modifier = Modifier.fillMaxWidth()) { Text("Сгенерировать") }
                        Text("Демо-модель: 128×64 + 64×128 = 16 384 F32 параметра. Выбранные 50M/1B — только оценка, не размер реальных весов.", fontSize = 11.sp, color = Color.Gray)
                        HorizontalDivider()
                        Text("GGUF для llama.cpp / Ollama / LM Studio", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Выбери готовый .gguf (Llama, Mistral, Qwen). Файл копируется байт-в-байт в Downloads: архитектура, тензоры и tokenizer не меняются, поэтому он открывается в обычных GGUF-программах.", fontSize = 11.sp, color = Color.Gray)
                        Button(enabled = !importBusy, onClick = { ggufPicker.launch(arrayOf("*/*")) }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.FileOpen, null); Spacer(Modifier.width(8.dp)); Text(if (importBusy) "Копирую…" else "Выбрать .gguf и сохранить в Downloads")
                        }
                        Text(importStatus, fontSize = 11.sp, color = Color.Gray)
                        HorizontalDivider()
                        Text("Веса демо-движка (custom nexus, не llama.cpp)", fontWeight = FontWeight.Bold)
                        Text("Этот блок сериализует 16 384 веса демо-модели в собственный контейнер nexus. Обычные GGUF-рантаймы его не загрузят.", fontSize = 11.sp, color = Color.Gray)
                        Button(enabled = !exportBusy, onClick = {
                            exportBusy = true
                            scope.launch {
                                val result = withContext(Dispatchers.IO) {
                                    NexusGgufExporter.export(androidContext, "NexusAI-${formatParamLabel(params)}", engine.exportWeights())
                                }
                                result.onSuccess { path ->
                                    exportStatus = "Экспортирован валидный GGUF v3 для custom architecture 'nexus': $path. Это не Llama модель."
                                    log("[GGUF] $exportStatus")
                                    Toast.makeText(androidContext, "GGUF сохранён: $path", Toast.LENGTH_LONG).show()
                                }.onFailure { error ->
                                    exportStatus = "Ошибка GGUF экспорта: ${error.message}"
                                    log("[GGUF ERROR] ${error.message}")
                                    Toast.makeText(androidContext, exportStatus, Toast.LENGTH_LONG).show()
                                }
                                exportBusy = false
                            }
                        }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.FileDownload, null); Spacer(Modifier.width(8.dp)); Text(if (exportBusy) "Экспортирую…" else "Экспортировать веса демо-модели (nexus)")
                        }
                        Text(exportStatus, fontSize = 11.sp, color = Color.Gray)
                        Card(Modifier.fillMaxSize()) { Text(output.ifEmpty { "Здесь появится ответ модели…" }, Modifier.padding(16.dp), fontFamily = FontFamily.Monospace) }
                    }
                    else -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("Аппаратный профиль — ориентировочные значения", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        MetricRow("Устройство:", PocoX6ProHardware.DEVICE_NAME)
                        MetricRow("Вычислительная мощность:", "${PocoX6ProHardware.EFFECTIVE_GFLOPS_FP32} GFLOPS (оценка)")
                        MetricRow("Установленная конфигурация:", formatParamLabel(params))
                        MetricRow("Размер весов (расчёт):", "${"%.2f".format(weightMb)} МБ (${quant.name})")
                        MetricRow("Память (расчёт):", "${"%.2f".format(ramGb)} ГБ")
                        MetricRow("Режим:", if (swapping) "Оценка превышает заданный лимит RAM" else "Ниже заданного лимита RAM")
                        MetricRow("Токенов датасета (оценка):", "$datasetTokens")
                        MetricRow("Время эпохи (оценка):", formatDuration(secondsEpoch))
                        MetricRow("Время всех эпох (оценка):", formatDuration(totalSeconds))
                    }
                }
            }
        }
    }
}

@Composable fun StatBadge(text: String, modifier: Modifier = Modifier) {
    Surface(color = Color(0xFF1F2937), shape = RoundedCornerShape(8.dp), modifier = modifier) {
        Text(text, Modifier.padding(8.dp), fontSize = 12.sp, fontWeight = FontWeight.Medium)
    }
}
@Composable fun MetricRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = Color.Gray, fontSize = 13.sp)
        Text(value, fontWeight = FontWeight.Bold, fontSize = 13.sp)
    }
}
