package com.neuralforge.studio

import android.content.Context
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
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
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.TimeUnit
import kotlin.math.ln

private data class CorpusFile(val name: String, val characters: Int, val preview: String)

private data class TrainingProgress(
    val running: Boolean = false,
    val step: Int = 0,
    val targetSteps: Int = 0,
    val epoch: Int = 0,
    val epochs: Int = 1,
    val loss: Float = 0f,
    val bestLoss: Float = Float.MAX_VALUE,
    val tokensPerSecond: Float = 0f,
    val elapsedSeconds: Float = 0f,
    val remainingSeconds: Float = 0f,
    val stage: String = "Готов к запуску"
)

private data class ModelSpec(val label: String, val detail: String, val dim: Int, val layers: Int, val heads: Int, val ffn: Int)

private data class ArchParam(
    val name: String,
    val value: String,
    val explanation: String
)

private val MODEL_PRESETS = listOf(
    ModelSpec("Tiny 0.8M", "dim 128, 4 слоя. Реальное обучение на CPU телефона.", 128, 4, 4, 256),
    ModelSpec("Small 2.4M", "dim 160, 5 слоёв. Медленнее, качество выше.", 160, 5, 5, 320),
    ModelSpec("Medium 5.4M", "dim 192, 6 слоёв. Тяжело для CPU, запускай на длинные сессии.", 192, 6, 6, 384)
)

/** Full instruction template sent to the AI API so it produces clean training pairs. */
private const val AI_INSTRUCTION_TEMPLATE = """Ты — генератор обучающих данных. По теме «%s» создай ровно %d независимых обучающих примеров для маленькой языковой модели.

Формат каждого примера — одна строка, строго так:
Q: <вопрос по теме, 5-25 слов> | A: <точный ответ, 1-3 предложения>

Требования:
- язык — русский, если тема не требует другого;
- только достоверные факты, без выдумок и без маркетинга;
- никаких повторов, markdown, нумерации, код-блоков и вступлений;
- ответ должен быть самодостаточным и законченным;
- выведи только строки примеров, ничего больше."""

private const val AI_REQUEST_COUNT = 12
private const val VALIDATION_COUNT = 8

private fun renderAiInstruction(topic: String, count: Int): String =
    String.format(AI_INSTRUCTION_TEMPLATE, topic.ifBlank { "общие знания" }, count)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NeoForgeApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val client = remember {
        OkHttpClient.Builder().connectTimeout(8, TimeUnit.SECONDS).readTimeout(40, TimeUnit.SECONDS).build()
    }

    var tab by remember { mutableIntStateOf(0) }
    var spec by remember { mutableStateOf(MODEL_PRESETS.first()) }
    var modelName by remember { mutableStateOf("NeoForge-Model") }
    var epochs by remember { mutableIntStateOf(3) }
    var learningRate by remember { mutableFloatStateOf(0.001f) }
    var internetOnline by remember { mutableStateOf<Boolean?>(null) }
    var statusNote by remember { mutableStateOf("Проверка сети…") }
    var networkAction by remember { mutableIntStateOf(0) }

    val corpus = remember { mutableStateListOf<CorpusFile>() }
    var corpusText by remember { mutableStateOf("") }
    val logs = remember { mutableStateListOf("[SYSTEM] NeoForge инициализирован.") }
    val lossHistory = remember { mutableStateListOf<Float>() }
    var progress by remember { mutableStateOf(TrainingProgress()) }
    var stopRequested by remember { mutableStateOf(false) }
    var generation by remember { mutableStateOf("") }
    var inferencePrompt by remember { mutableStateOf("Привет") }
    var temperature by remember { mutableFloatStateOf(0.7f) }
    var exportStatus by remember { mutableStateOf("Экспорт ещё не выполнялся") }
    var importInfo by remember { mutableStateOf("Импорт .gguf копирует файл в Downloads байт-в-байт") }
    var savedModelInfo by remember { mutableStateOf("Сохранённой модели нет") }

    var apiEndpoint by remember { mutableStateOf("https://anyrouter.dev/v1/chat/completions") }
    var apiKey by remember { mutableStateOf("") }
    var apiModel by remember { mutableStateOf("gpt-4o-mini") }
    var aiTopic by remember { mutableStateOf("") }
    var aiBusy by remember { mutableStateOf(false) }
    var aiStage by remember { mutableStateOf("AI-генератор датасета готов") }
    var aiLastResult by remember { mutableStateOf("") }
    var aiSamplesTotal by remember { mutableIntStateOf(0) }

    var agentRounds by remember { mutableIntStateOf(3) }
    var agentStepsPerRound by remember { mutableIntStateOf(40) }
    var agentCritique by remember { mutableStateOf(true) }
    var agentAutoStop by remember { mutableStateOf(true) }
    var agentTargetAccuracy by remember { mutableFloatStateOf(0.6f) }
    var validationScore by remember { mutableFloatStateOf(0f) }
    val validationSet = remember { mutableStateListOf<Pair<String, String>>() }
    val validationHistory = remember { mutableStateListOf<Float>() }
    val clipboard = LocalClipboardManager.current
    val modelRef = remember { mutableStateOf<NexusModel?>(null) }
    val modelFile = remember(context) { File(context.filesDir, "nexus_model.bin") }

    fun config(): NexusConfig =
        NexusConfig(vocabSize = 259, dim = spec.dim, layers = spec.layers, heads = spec.heads, ffnDim = spec.ffn, contextLength = (spec.dim * 1.5).toInt().coerceAtMost(256))

    fun log(message: String) {
        logs.add(0, message)
        if (logs.size > 150) logs.removeAt(logs.lastIndex)
    }

    LaunchedEffect(networkAction) {
        val online = withContext(Dispatchers.IO) {
            try {
                val request = Request.Builder().url("https://connectivitycheck.gstatic.com/generate_204").get().build()
                client.newCall(request).execute().use { it.code in 200..399 }
            } catch (_: Exception) { false }
        }
        internetOnline = online
        statusNote = if (online) "Интернет доступен" else "Офлайн-режим: работаем с локальными файлами"
    }

    LaunchedEffect(Unit) {
        savedModelInfo = when {
            !modelFile.exists() -> "Сохранённой модели нет"
            else -> {
                val loaded = withContext(Dispatchers.IO) { NexusModelStore.load(modelFile, config()) }
                if (loaded == null) "Сохранённая модель не подходит под текущую архитектуру"
                else "Сохранена: ${loaded.trainedSteps} шагов • ${spec.label}"
            }
        }
    }

    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.isNullOrEmpty()) return@rememberLauncherForActivityResult
        var addedChars = 0L
        var addedFiles = 0
        uris.forEach { uri ->
            val name = queryName(context, uri) ?: "file_$addedFiles"
            val text = readText(context, uri)
            if (text.isNotBlank()) {
                corpus.add(CorpusFile(name, text.length, text.take(120)))
                corpusText += (if (corpusText.isEmpty()) "" else "\n") + text
                addedChars += text.length
                addedFiles++
            }
        }
        log("[CORPUS] Добавлено файлов: $addedFiles, символов: $addedChars. Всего: ${corpusText.length}")
    }

    val ggufPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) { importInfo = "Файл не выбран"; return@rememberLauncherForActivityResult }
        scope.launch {
            val outcome = withContext(Dispatchers.IO) {
                val summary = GgufFileIo.inspect(context, uri).getOrElse { return@withContext Result.failure<Pair<GgufSummary, String>>(it) }
                GgufFileIo.importToDownloads(context, uri, summary).map { summary to it }
            }
            outcome.onSuccess { (summary, path) ->
                importInfo = "Скопировано в $path\narch=${summary.architecture}, GGUF v${summary.version}, тензоров: ${summary.tensorCount}, KV: ${summary.metadataCount}"
                log("[GGUF IMPORT] $importInfo")
            }.onFailure { error ->
                importInfo = "Ошибка импорта: ${error.message}"
                log("[GGUF IMPORT ERROR] ${error.message}")
            }
        }
    }

    fun addCorpusSample(title: String, body: String) {
        val sample = "$title\n$body"
        corpus.add(CorpusFile(title.take(48), sample.length, sample.take(120)))
        corpusText += (if (corpusText.isEmpty()) "" else "\n") + sample
        aiSamplesTotal++
    }

    /** Calls an OpenAI-compatible chat endpoint and returns the assistant message content. */
    suspend fun callAi(systemInstruction: String, userMessage: String, stageUpdate: (String) -> Unit): String =
        withContext(Dispatchers.IO) {
            stageUpdate("Отправляю запрос в ${apiModel}…")
            val payload = JSONObject().apply {
                put("model", apiModel)
                put("messages", JSONArray().apply {
                    put(JSONObject().put("role", "system").put("content", systemInstruction))
                    put(JSONObject().put("role", "user").put("content", userMessage))
                })
            }
            val builder = Request.Builder().url(apiEndpoint).post(payload.toString().toRequestBody("application/json".toMediaType()))
            if (apiKey.isNotBlank()) builder.header("Authorization", "Bearer $apiKey")
            val response = client.newCall(builder.build()).execute()
            val bodyText = response.body?.string().orEmpty()
            if (!response.isSuccessful) error("HTTP ${response.code}: ${bodyText.take(200)}")
            JSONObject(bodyText).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
        }

    val runAiGenerator: () -> Unit = {
        if (aiTopic.isBlank()) {
            aiStage = "Введи тему — без неё AI не поймёт, что генерировать"
        } else if (apiEndpoint.isBlank()) {
            aiStage = "Укажи API endpoint (OpenAI-совместимый)"
        } else {
            aiBusy = true
            aiStage = "Запускаю генератор"
            scope.launch {
                runCatching {
                    val instruction = renderAiInstruction(aiTopic, AI_REQUEST_COUNT)
                    val content = callAi(instruction, "Тема: $aiTopic. Выполни инструкцию.") { aiStage = it }
                    val parsed = parseAiSamples(content)
                    if (parsed.isEmpty()) {
                        aiStage = "AI ответил, но примеры не разобраны"
                        log("[AI API] Ответ без примеров: ${content.take(200)}")
                    } else {
                        parsed.forEach { addCorpusSample(it.first, it.second) }
                        aiLastResult = "Добавлено примеров: ${parsed.size} • всего сгенерировано AI: $aiSamplesTotal"
                        aiStage = "Готово: ${parsed.size} примеров в корпусе"
                        log("[AI API] Тема '$aiTopic': +${parsed.size} примеров, корпус ${corpusText.length} символов")
                    }
                }.onFailure { error ->
                    aiStage = "Ошибка AI API: ${error.message}"
                    log("[AI API ERROR] ${error.message}")
                }
                aiBusy = false
            }
        }
    }

    /** Loads the saved model, or creates a fresh one when nothing usable exists. */
    fun ensureModel(continued: Boolean): NexusModel {
        val existing = modelRef.value
        if (existing != null && continued) return existing
        if (continued) {
            val loaded = NexusModelStore.load(modelFile, config())
            if (loaded != null) {
                modelRef.value = loaded
                savedModelInfo = "Загружена модель: ${loaded.trainedSteps} шагов"
                log("[MODEL] Загружена сохранённая модель (${loaded.trainedSteps} шагов), дообучаем")
                return loaded
            }
            log("[MODEL] Сохранённой модели нет или другой архитектуры — начинаем с нуля")
        }
        val fresh = NexusModel(config())
        modelRef.value = fresh
        return fresh
    }

    fun saveModel() {
        val model = modelRef.value
        if (model == null) { savedModelInfo = "Нечего сохранять — сначала обучи"; return }
        val saved = runCatching { NexusModelStore.save(model, modelFile) }
        savedModelInfo = saved.fold(
            onSuccess = { "Сохранено: ${model.trainedSteps} шагов • ${spec.label} • ${modelName}" },
            onFailure = { "Ошибка сохранения: ${it.message}" }
        )
        log("[MODEL] $savedModelInfo")
    }

    fun rebuildChunks() = buildChunks(corpusText, config().contextLength)

    suspend fun trainOnCorpus(model: NexusModel, epochsCount: Int, label: String, maxSteps: Int = Int.MAX_VALUE) {
        val chunks = rebuildChunks()
        if (chunks.isEmpty()) { log("[TRAIN] Недостаточно текста для окна ${config().contextLength}"); return }
        val target = chunks.size * epochsCount
        val started = System.currentTimeMillis()
        var done = 0
        var loss = 0f
        var best = Float.MAX_VALUE
        stopRequested = false
        progress = TrainingProgress(running = true, targetSteps = target, epochs = epochsCount, stage = label)
        withContext(Dispatchers.Default) {
            for (epoch in 1..epochsCount) {
                for (chunk in chunks) {
                    if (stopRequested || done >= maxSteps) break
                    loss = model.adamStep(chunk, learningRate)
                    done++
                    if (loss < best) best = loss
                    if (done % 2 == 0 || done == 1) {
                        val elapsed = (System.currentTimeMillis() - started) / 1000f
                        val perStep = elapsed / done
                        withContext(Dispatchers.Main) {
                            lossHistory.add(loss)
                            if (lossHistory.size > 90) lossHistory.removeAt(0)
                            progress = TrainingProgress(
                                running = true, step = done, targetSteps = target, epoch = epoch,
                                loss = loss, bestLoss = best, tokensPerSecond = config().contextLength / perStep,
                                elapsedSeconds = elapsed, remainingSeconds = perStep * (target - done),
                                stage = label
                            )
                        }
                    }
                    if (done % 25 == 0) log("[TRAIN] шаг $done/$target эпоха $epoch loss ${"%.4f".format(loss)}")
                }
                if (stopRequested) break
            }
        }
        val stopped = stopRequested
        progress = progress.copy(running = false, stage = if (stopped) "Остановлено на шаге $done" else "Готово: loss ${"%.4f".format(loss)}")
        log("[TRAIN] ${if (stopped) "Остановлено" else "Завершено"}: шагов $done, loss ${"%.4f".format(loss)}, лучшее ${"%.4f".format(best)}")
        if (!stopped) {
            NexusModelStore.save(model, modelFile)
            savedModelInfo = "Автосохранено: ${model.trainedSteps} шагов суммарно"
            log("[MODEL] Веса автосохранены для дообучения")
        }
    }

    fun parsedPrompt(): String {
        val first = corpus.firstOrNull()?.preview?.take(60)
        return first?.let { it } ?: aiTopic.ifBlank { "Привет" }
    }

    /**
     * Agentic loop: AI генерирует данные → обучение → модель генерирует ответ →
     * AI проверяет и поправляет → исправления идут в корпус → повтор.
     */
    val runAgentCycle: () -> Unit = {
        if (aiTopic.isBlank()) {
            aiStage = "Для agent-режима нужна тема"
        } else if (apiEndpoint.isBlank()) {
            aiStage = "AI не сможет ни учить, ни проверять без API endpoint"
        } else {
            aiBusy = true
            scope.launch {
                try {
                    val model = ensureModel(continued = true)
                    var previousBest = 0f
                    var staleRounds = 0

                    if (validationSet.isEmpty()) {
                        aiStage = "AI готовит проверочный набор"
                        val validationInstruction = "Ты — экзаменатор. По теме «$aiTopic» составь $VALIDATION_COUNT проверочных вопросов с короткими однозначными ответами. Формат каждой строки строго: Q: <вопрос> | A: <краткий ответ>."
                        val validationRaw = callAi(validationInstruction, "Тема: $aiTopic") { aiStage = it }
                        validationSet.addAll(
                            parseAiSamples(validationRaw).map { pair ->
                                pair.first.removePrefix("Вопрос: ") to pair.second.removePrefix("Ответ: ")
                            }
                        )
                        log("[AGENT] Проверочный набор: ${validationSet.size} вопросов с эталонными ответами")
                    }

                    for (round in 1..agentRounds) {
                        aiStage = "Раунд $round/$agentRounds • AI собирает данные"
                        val instruction = renderAiInstruction(aiTopic, AI_REQUEST_COUNT)
                        val content = callAi(instruction, "Тема: $aiTopic. Выполни инструкцию.") { aiStage = "Раунд $round • $it" }
                        val parsed = parseAiSamples(content)
                        parsed.forEach { addCorpusSample(it.first, it.second) }
                        log("[AGENT] Раунд $round: AI дал ${parsed.size} обучающих примеров")

                        aiStage = "Раунд $round/$agentRounds • обучение"
                        if (rebuildChunks().isEmpty()) { log("[AGENT] Недостаточно текста, раунд пропущен"); break }
                        trainOnCorpus(model, 1, "Раунд $round/$agentRounds", maxSteps = agentStepsPerRound)

                        aiStage = "Раунд $round/$agentRounds • проверка модели"
                        val outcome = withContext(Dispatchers.Default) { NexusEvaluator.evaluate(model, validationSet) }
                        val score = outcome.score
                        validationHistory.add(score)
                        validationScore = score
                        log("[AGENT] Раунд $round • точность на проверочном наборе: ${"%.1f".format(score * 100)}% (ошибок: ${outcome.failures.size})")

                        if (agentCritique && outcome.failures.isNotEmpty()) {
                            aiStage = "Раунд $round/$agentRounds • AI чинит ошибки"
                            val report = outcome.failures.take(6).joinToString("\n") { failure ->
                                "Вопрос: ${failure.question}\nОтвет модели: ${failure.actual.ifBlank { "(пусто)" }}\nПравильный ответ: ${failure.expected}"
                            }
                            val fixInstruction = "Ты — репетитор. Ниже ответы маленькой модели, которые неверны или неполны. Составь $AI_REQUEST_COUNT улучшенных обучающих примеров по этим темам: вопрос можно перефразировать, ответ должен быть точным и полным. Формат каждой строки строго: Q: <вопрос> | A: <ответ>."
                            val fixRaw = callAi(fixInstruction, report) { aiStage = "Раунд $round • $it" }
                            val fixes = parseAiSamples(fixRaw)
                            fixes.forEach { fix ->
                                addCorpusSample("Поправка: ${fix.first.removePrefix("Вопрос: ").take(40)}", fix.second)
                            }
                            log("[AGENT] Раунд $round • AI исправил ${fixes.size} тем, корпус ${corpusText.length} символов")
                        }

                        if (score > previousBest + 0.01f) {
                            previousBest = score
                            staleRounds = 0
                        } else {
                            staleRounds++
                        }
                        if (agentAutoStop && score >= agentTargetAccuracy) {
                            log("[AGENT] Цель достигнута: ${"%.1f".format(score * 100)}% >= ${"%.0f".format(agentTargetAccuracy * 100)}%. Останавливаюсь.")
                            break
                        }
                        if (agentAutoStop && staleRounds >= 2) {
                            log("[AGENT] Улучшения нет 2 раунда подряд. Останавливаюсь.")
                            break
                        }
                    }
                    aiStage = "Agent-цикл завершён. Точность на проверке: ${"%.1f".format(validationScore * 100)}%"
                } catch (error: Exception) {
                    aiStage = "Ошибка agent-цикла: ${error.message}"
                    log("[AGENT ERROR] ${error.message}")
                } finally {
                    aiBusy = false
                }
            }
        }
    }

    fun parsedPrompt(): String {
        val first = corpus.firstOrNull()?.preview?.take(60)
        return first?.let { it } ?: aiTopic.ifBlank { "Привет" }
    }

    /**
     * Agentic loop: AI генерирует данные → обучение → модель генерирует ответ →
     * AI проверяет и поправляет → исправления идут в корпус → повтор.
     */
    val runAgentCycle: () -> Unit = {
        if (aiTopic.isBlank()) {
            aiStage = "Для agent-режима нужна тема"
        } else if (corpusText.isBlank() && apiEndpoint.isBlank()) {
            aiStage = "Добавь файлы или укажи API endpoint"
        } else {
            aiBusy = true
            scope.launch {
                try {
                    val model = ensureModel(continued = true)
                    for (round in 1..agentRounds) {
                        if (aiTopic.isNotBlank()) {
                            aiStage = "Раунд $round/$agentRounds • AI собирает данные"
                            val instruction = renderAiInstruction(aiTopic, AI_REQUEST_COUNT)
                            val content = callAi(instruction, "Тема: $aiTopic. Выполни инструкцию.") { aiStage = "Раунд $round • $it" }
                            val parsed = parseAiSamples(content)
                            parsed.forEach { addCorpusSample(it.first, it.second) }
                            log("[AGENT] Раунд $round: AI дал ${parsed.size} примеров")
                        }
                        aiStage = "Раунд $round/$agentRounds • обучение"
                        val chunkCount = rebuildChunks().size
                        if (chunkCount == 0) { log("[AGENT] Недостаточно текста, раунд пропущен"); break }
                        trainOnCorpus(model, 1, "Раунд $round/$agentRounds", maxSteps = agentStepsPerRound)

                        val samplePrompt = parsedPrompt()
                        val answer = withContext(Dispatchers.Default) {
                            NexusTokenizer.decode(model.generate(NexusTokenizer.encodeWithBos(samplePrompt, model.config.contextLength).toList(), 70, 0.7f))
                        }
                        log("[AGENT] Раунд $round • ответ модели: ${answer.take(140)}")

                        if (agentCritique && apiEndpoint.isNotBlank()) {
                            aiStage = "Раунд $round/$agentRounds • AI проверяет и поправляет"
                            val critiqueInstruction = "Ты — рецензент 학습ных данных. Ниже ответ маленькой модели по теме «$aiTopic». Найди фактические ошибки и запиши ${AI_REQUEST_COUNT} исправленных обучающих примеров. Формат каждой строки строго: Q: <вопрос> | A: <верный ответ>."
                            val critique = callAi(critiqueInstruction, "Ответ модели: $answer\nТема: $aiTopic") { aiStage = "Раунд $round • $it" }
                            val fixed = parseAiSamples(critique)
                            fixed.forEach { addCorpusSample("Поправка: ${it.first.removePrefix("Вопрос: ").take(40)}", it.second) }
                            log("[AGENT] Раунд $round • AI внёс ${fixed.size} поправок, корпус ${corpusText.length} символов")
                        }
                    }
                    aiStage = "Agent-цикл завершён (раундов: $agentRounds)"
                } finally {
                    aiBusy = false
                }
            }
        }
    }

    Scaffold(topBar = {
        TopAppBar(title = {
            Column {
                Text("NEOFORGE • ${modelName}", fontWeight = FontWeight.Bold, fontSize = 15.sp, color = MaterialTheme.colorScheme.primary)
                Text("${spec.label} • ${formatCount(config().parameterCount)} параметров • шагов: ${modelRef.value?.trainedSteps ?: 0} • проверка: ${"%.0f".format(validationScore * 100)}%", fontSize = 11.sp, color = Color(0xFF8B949E))
            }
        }, colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.surface))
    }, bottomBar = {
        NavigationBar {
            listOf(
                Icons.Default.Architecture to "Архитектура",
                Icons.Default.Folder to "Данные",
                Icons.Default.ModelTraining to "Обучение",
                Icons.Default.SaveAlt to "Модель",
                Icons.Default.Memory to "Железо"
            ).forEachIndexed { index, (icon, label) ->
                NavigationBarItem(selected = tab == index, onClick = { tab = index }, icon = { Icon(icon, null) }, label = { Text(label, fontSize = 10.sp) })
            }
        }
    }) { padding ->
        Column(Modifier.padding(padding).fillMaxSize()) {
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 8.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = androidx.compose.foundation.BorderStroke(1.dp, when {
                    progress.running -> Color(0xFF00E676)
                    aiBusy -> Color(0xFF7C4DFF)
                    internetOnline == false -> Color(0xFFFFAB40)
                    internetOnline == true -> Color(0xFF00E5FF)
                    else -> Color.Gray
                })
            ) {
                Row(Modifier.padding(12.dp).fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Box(Modifier.size(12.dp).background(when {
                        progress.running -> Color(0xFF00E676)
                        aiBusy -> Color(0xFF7C4DFF)
                        internetOnline == false -> Color(0xFFFFAB40)
                        internetOnline == true -> Color(0xFF00E5FF)
                        else -> Color.Gray
                    }, CircleShape))
                    Column(Modifier.weight(1f)) {
                        Text(
                            when {
                                progress.running -> "Идёт обучение"
                                aiBusy -> "AI работает"
                                else -> "Ожидание"
                            },
                            fontWeight = FontWeight.Bold, fontSize = 13.sp
                        )
                        Text(if (aiBusy) aiStage else if (progress.running) progress.stage else statusNote, fontSize = 11.sp, color = Color.Gray, maxLines = 2)
                    }
                    TextButton(onClick = { networkAction++ }) { Text("Сеть") }
                }
            }
            Box(Modifier.weight(1f).fillMaxWidth()) {
                when (tab) {
                    0 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Архитектура модели", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Это настоящий decoder-only трансформер. Каждый параметр конфигурации меняет ёмкость модели и скорость обучения. Маленькая модель учится быстро, но знает мало; большая — медленнее и тяжелее для CPU.", fontSize = 12.sp, color = Color.Gray)
                        MODEL_PRESETS.forEach { preset ->
                            Card(onClick = { spec = preset; savedModelInfo = recomputeSavedInfo(context, modelFile, config()); modelRef.value = null }, modifier = Modifier.fillMaxWidth().border(1.dp, if (spec.label == preset.label) MaterialTheme.colorScheme.primary else Color.Transparent, RoundedCornerShape(10.dp))) {
                                Column(Modifier.padding(10.dp)) {
                                    Text(preset.label, fontWeight = FontWeight.Bold)
                                    Text(preset.detail, fontSize = 11.sp, color = Color.Gray)
                                }
                            }
                        }
                        OutlinedTextField(modelName, { modelName = it }, label = { Text("Имя модели (уйдёт в GGUF и в приложение)") }, supportingText = { Text("Например: RimMaster-0.8M или Quantum-Assistant") }, modifier = Modifier.fillMaxWidth())
                        Text("Что означает каждый параметр:", fontWeight = FontWeight.Bold)
                        val active = config()
                        val params = listOf(
                            ArchParam("Словарь", "${active.vocabSize} токенов", "Байтовый словарь llama.cpp: <unk>, <s>, </s> и 256 байтовых токенов. Любой текст представляется без потерь."),
                            ArchParam("Размерность (dim)", "${active.dim}", "Ширина вектора токена. Больше = richer representations, но память и время растут квадратично."),
                            ArchParam("Слои", "${active.layers}", "Число блоков attention+FFN. Глубина = способность удерживать зависимости."),
                            ArchParam("Головы внимания", "${active.heads} × ${active.headDim}", "Параллельные проекции внимания. Больше голов = разные типы связей в тексте."),
                            ArchParam("FFN", "${active.ffnDim}", "Внутренняя ширина SwiGLU. Увеличивает ёмкость на слой примерно линейно."),
                            ArchParam("Контекст", "${active.contextLength}", "Максимальная длина фрагмента в токенах. Больше контекст = длиннее память, но O(n²) по времени."),
                            ArchParam("Параметры всего", formatCount(active.parameterCount), "Ориентировочно 4 байта на параметр в F32, ×4 при обучении (веса+градиенты+Adam).")
                        )
                        params.forEach { param ->
                            Card(Modifier.fillMaxWidth()) {
                                Column(Modifier.padding(10.dp)) {
                                    Text("${param.name}: ${param.value}", fontWeight = FontWeight.Bold, fontSize = 13.sp)
                                    Text(param.explanation, fontSize = 11.sp, color = Color.Gray)
                                }
                            }
                        }
                    }

                    1 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("1. AI-генератор датасета", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Впиши тему: приложение отправит полную инструкцию в любой OpenAI-совместимый endpoint и разложит ответ в обучающие пары.", fontSize = 12.sp, color = Color.Gray)
                        OutlinedTextField(apiEndpoint, { apiEndpoint = it }, label = { Text("API endpoint") }, modifier = Modifier.fillMaxWidth())
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(apiKey, { apiKey = it }, label = { Text("API key (опц.)") }, modifier = Modifier.weight(1f))
                            OutlinedTextField(apiModel, { apiModel = it }, label = { Text("Модель") }, modifier = Modifier.weight(0.8f))
                        }
                        OutlinedTextField(aiTopic, { aiTopic = it }, label = { Text("Тема") }, modifier = Modifier.fillMaxWidth())
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            Button(onClick = { runAiGenerator() }, enabled = !aiBusy, modifier = Modifier.weight(1f)) {
                                Icon(Icons.Default.AutoAwesome, null); Spacer(Modifier.width(8.dp)); Text(if (aiBusy) "…" else "Сгенерировать")
                            }
                            OutlinedButton(onClick = {
                                clipboard.setText(AnnotatedString(renderAiInstruction(aiTopic.ifBlank { "общие знания" }, AI_REQUEST_COUNT)))
                                aiStage = "Инструкция скопирована"
                            }) { Text("Инструкция") }
                        }
                        Text("Статус: $aiStage", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                        if (aiLastResult.isNotBlank()) Text(aiLastResult, fontSize = 12.sp, color = Color(0xFF00E676))
                        HorizontalDivider()
                        Text("2. Agent-цикл: AI учит → проверяет → чинит → повторяет", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Раунд за раундом: AI собирает данные по теме → модель обучается на всём корпусе → модель отвечает на проверочный набор → AI-рецензент видит конкретные неверные ответы и присылает исправленные примеры → корпус растёт → следующий раунд. Цикл сам останавливается, когда достигнута целевая точность или улучшения нет.", fontSize = 12.sp, color = Color.Gray)
                        Text("Раундов: $agentRounds")
                        Slider(agentRounds.toFloat(), { agentRounds = it.toInt().coerceIn(1, 20) }, valueRange = 1f..20f, steps = 19)
                        Text("Шагов обучения за раунд: $agentStepsPerRound (ограничение прохода)")
                        Slider(agentStepsPerRound.toFloat(), { agentStepsPerRound = it.toInt().coerceIn(10, 400) }, valueRange = 10f..400f, steps = 39)
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text("AI-поправки после каждого раунда", fontWeight = FontWeight.Bold, fontSize = 13.sp)
                                Text("Рецензент получает реальные ошибки модели и пишет исправленные обучающие примеры", fontSize = 11.sp, color = Color.Gray)
                            }
                            Switch(agentCritique, { agentCritique = it })
                        }
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text("Автостоп", fontWeight = FontWeight.Bold, fontSize = 13.sp)
                                Text("Остановить цикл при достижении цели или отсутствии улучшений", fontSize = 11.sp, color = Color.Gray)
                            }
                            Switch(agentAutoStop, { agentAutoStop = it })
                        }
                        Text("Целевая точность на проверке: ${"%.0f".format(agentTargetAccuracy * 100)}%")
                        Slider(agentTargetAccuracy, { agentTargetAccuracy = it }, valueRange = 0.1f..0.95f)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            StatCard("Точность сейчас", "${"%.1f".format(validationScore * 100)}%", Modifier.weight(1f))
                            StatCard("Вопросов в проверке", validationSet.size.toString(), Modifier.weight(1f))
                            StatCard("Замеров", validationHistory.size.toString(), Modifier.weight(1f))
                        }
                        if (validationHistory.isNotEmpty()) {
                            Text("История проверок: ${validationHistory.joinToString(" → ") { "${"%.0f".format(it * 100)}%" }}", fontSize = 11.sp, color = Color(0xFF00E676))
                        }
                        Button(onClick = { runAgentCycle() }, enabled = !aiBusy && !progress.running, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.Loop, null); Spacer(Modifier.width(8.dp)); Text("Запустить agent-цикл")
                        }
                        HorizontalDivider()
                        Text("3. Локальный корпус (офлайн)", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Button(onClick = { filePicker.launch(arrayOf("text/plain", "text/markdown", "application/json", "text/*")) }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.NoteAdd, null); Spacer(Modifier.width(8.dp)); Text("Прикрепить текстовые файлы")
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            StatCard("Файлов", corpus.size.toString(), Modifier.weight(1f))
                            StatCard("Символов", formatCount(corpusText.length.toLong()), Modifier.weight(1f))
                            StatCard("От AI", aiSamplesTotal.toString(), Modifier.weight(1f))
                        }
                        corpus.forEach { file ->
                            Card(Modifier.fillMaxWidth()) {
                                Column(Modifier.padding(10.dp)) {
                                    Text(file.name, fontWeight = FontWeight.Bold, fontSize = 13.sp)
                                    Text("${formatCount(file.characters.toLong())} символов", fontSize = 11.sp, color = Color(0xFF00E676))
                                }
                            }
                        }
                    }

                    2 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Обучение модели", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Настоящий forward + backward по всем весам с Adam. Один шаг = один фрагмент текста длиной контекст.", fontSize = 12.sp, color = Color.Gray)
                        Text("Прогонов (эпох): $epochs")
                        Slider(epochs.toFloat(), { epochs = it.toInt().coerceIn(1, 20) }, valueRange = 1f..20f, steps = 19)
                        Text("Learning rate: ${"%.5f".format(learningRate)}")
                        Slider(learningRate, { learningRate = it }, valueRange = 0.00005f..0.01f)
                        Text("Фрагментов в корпусе: ${buildChunks(corpusText, config().contextLength).size}", fontSize = 12.sp)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                onClick = {
                                    if (corpusText.isBlank()) {
                                        log("[TRAIN] Корпус пуст")
                                    } else {
                                        val model = ensureModel(continued = false)
                                        scope.launch { trainOnCorpus(model, epochs, "Обычное обучение") }
                                    }
                                },
                                enabled = !progress.running && !aiBusy, modifier = Modifier.weight(1f)
                            ) { Icon(Icons.Default.PlayArrow, null); Text("Старт") }
                            OutlinedButton(
                                onClick = {
                                    if (corpusText.isBlank()) {
                                        log("[TRAIN] Корпус пуст")
                                    } else {
                                        val model = ensureModel(continued = true)
                                        scope.launch { trainOnCorpus(model, epochs, "Дообучение") }
                                    }
                                },
                                enabled = !progress.running && !aiBusy, modifier = Modifier.weight(1f)
                            ) { Icon(Icons.Default.RestartAlt, null); Text("Дообучить") }
                            OutlinedButton(onClick = { stopRequested = true }, enabled = progress.running) { Text("Стоп") }
                        }
                        Text("Старт — с нуля, Дообучить — продолжить с сохранённых весов на новом корпусе.", fontSize = 11.sp, color = Color.Gray)
                        ProgressCard(progress)
                        if (lossHistory.size > 1) {
                            Card(Modifier.fillMaxWidth().height(150.dp)) {
                                Column(Modifier.padding(10.dp)) {
                                    Text("Loss", fontSize = 11.sp, color = Color.Gray)
                                    Canvas(Modifier.fillMaxSize()) {
                                        val maxLoss = (lossHistory.maxOrNull() ?: 1f).coerceAtLeast(0.5f)
                                        val dx = size.width / (lossHistory.size - 1)
                                        val path = Path()
                                        lossHistory.forEachIndexed { i, value ->
                                            val x = i * dx
                                            val y = size.height - (value / maxLoss) * size.height
                                            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
                                        }
                                        drawPath(path, Color(0xFFFF5252), style = Stroke(3f))
                                    }
                                }
                            }
                        }
                        Button(onClick = {
                            val sample = buildChunks(corpusText, 64).firstOrNull()
                            if (sample == null) { log("[CHECK] Нужен текст") } else {
                            scope.launch {
                                val report = withContext(Dispatchers.Default) {
                                    (modelRef.value ?: NexusModel(NexusConfig(contextLength = 64))).gradientCheck(sample)
                                }
                                log("[GRADIENT CHECK]\n$report")
                            }
                            }
                        }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.CheckCircle, null); Spacer(Modifier.width(8.dp)); Text("Проверить градиенты численно")
                        }
                        HorizontalDivider()
                        Text("Живой лог операций", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Card(Modifier.fillMaxWidth().height(160.dp)) {
                            Box(Modifier.fillMaxSize().background(Color(0xFF090C10), RoundedCornerShape(8.dp)).padding(8.dp)) {
                                LazyColumn {
                                    items(logs) { Text(it, fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = Color(0xFF8B949E)) }
                                }
                            }
                        }
                    }

                    3 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Инференс", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        OutlinedTextField(inferencePrompt, { inferencePrompt = it }, label = { Text("Промпт") }, modifier = Modifier.fillMaxWidth())
                        Text("Temperature: ${"%.2f".format(temperature)}")
                        Slider(temperature, { temperature = it }, valueRange = 0.1f..1.5f)
                        Button(onClick = {
                            val model = modelRef.value
                            if (model == null) {
                                generation = "Модель не обучена"
                            } else {
                                scope.launch {
                                    val result = withContext(Dispatchers.Default) {
                                        val ids = NexusTokenizer.encodeWithBos(inferencePrompt, model.config.contextLength)
                                        NexusTokenizer.decode(model.generate(ids.toList(), 80, temperature))
                                    }
                                    generation = result
                                    log("[INFER] Сгенерировано ${result.length} символов")
                                }
                            }
                        }, modifier = Modifier.fillMaxWidth()) { Text("Сгенерировать") }
                        Card(Modifier.fillMaxWidth()) {
                            Text(generation.ifEmpty { "Результат появится здесь…" }, Modifier.padding(14.dp), fontFamily = FontFamily.Monospace, fontSize = 13.sp)
                        }
                        HorizontalDivider()
                        Text("Сохранение и GGUF", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text(savedModelInfo, fontSize = 11.sp, color = Color.Gray)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(onClick = { saveModel() }, modifier = Modifier.weight(1f)) {
                                Icon(Icons.Default.Save, null); Spacer(Modifier.width(8.dp)); Text("Сохранить")
                            }
                            OutlinedButton(onClick = {
                                val loaded = NexusModelStore.load(modelFile, config())
                                if (loaded == null) {
                                    savedModelInfo = "Нет подходящего файла для этой архитектуры"
                                    log("[MODEL] Загрузка не удалась: архитектура изменилась")
                                } else {
                                    modelRef.value = loaded
                                    savedModelInfo = "Загружено: ${loaded.trainedSteps} шагов"
                                    log("[MODEL] Загружена сохранённая модель")
                                }
                            }, modifier = Modifier.weight(1f)) { Text("Загрузить") }
                        }
                        Text("GGUF экспортируется с именем «$modelName» — оно попадёт в general.name, и его видно в llama.cpp/Ollama.", fontSize = 12.sp, color = Color.Gray)
                        Button(onClick = {
                            val model = modelRef.value
                            if (model == null) {
                                exportStatus = "Сначала обучи или загрузи модель"
                            } else {
                                scope.launch {
                                    val result = withContext(Dispatchers.IO) { NexusGgufWriter.export(context, model, modelName) }
                                    result.onSuccess { path ->
                                        val size = NexusGgufWriter.lastExportBytes
                                        exportStatus = "Сохранено: $path (${size / (1024 * 1024)} МБ)"
                                        log("[GGUF EXPORT] $exportStatus")
                                        Toast.makeText(context, "GGUF сохранён", Toast.LENGTH_LONG).show()
                                    }.onFailure { error ->
                                        exportStatus = "Ошибка экспорта: ${error.message}"
                                        log("[GGUF EXPORT ERROR] ${error.message}")
                                    }
                                }
                            }
                        }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.Upload, null); Spacer(Modifier.width(8.dp)); Text("Скачать настоящий GGUF")
                        }
                        Text(exportStatus, fontSize = 11.sp, color = Color.Gray)
                        HorizontalDivider()
                        Button(onClick = { ggufPicker.launch(arrayOf("*/*")) }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.FileOpen, null); Spacer(Modifier.width(8.dp)); Text("Импортировать .gguf")
                        }
                        Text(importInfo, fontSize = 11.sp, color = Color.Gray)
                    }

                    else -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Железо и ограничения", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        val active = config()
                        SpecRow("Архитектура", "Llama-совместимая (RMSNorm + RoPE + SwiGLU)")
                        SpecRow("Параметры", formatCount(active.parameterCount))
                        SpecRow("Вес, F32", "${active.parameterCount * 4 / (1024 * 1024)} МБ")
                        SpecRow("Память при обучении", "~${active.liveTensorBytes / (1024 * 1024)} МБ")
                        SpecRow("Контекст", "${active.contextLength} токенов")
                        SpecRow("Словарь", "${active.vocabSize} байтовых токенов")
                        SpecRow("Дообучение", "Сохранение весов в память приложения + продолжение")
                        SpecRow("Ограничение", "Модели 1B+ на телефоне не обучаются")
                    }
                }
            }
        }
    }
}

private fun recomputeSavedInfo(context: Context, file: File, config: NexusConfig): String =
    when {
        !file.exists() -> "Сохранённой модели нет"
        NexusModelStore.load(file, config) == null -> "Сохранённая модель не подходит под архитектуру"
        else -> "Сохранённая модель совместима с текущей архитектурой"
    }

@Composable
private fun StatCard(title: String, value: String, modifier: Modifier = Modifier) {
    Card(modifier) {
        Column(Modifier.padding(10.dp)) {
            Text(title, fontSize = 10.sp, color = Color.Gray)
            Text(value, fontWeight = FontWeight.Bold, fontSize = 14.sp)
        }
    }
}

@Composable
private fun SpecRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = Color.Gray, fontSize = 12.sp)
        Text(value, fontWeight = FontWeight.Bold, fontSize = 12.sp)
    }
}

@Composable
private fun ProgressCard(progress: TrainingProgress) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(progress.stage, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Text("${progress.step}/${progress.targetSteps}", fontSize = 12.sp, color = Color.Gray)
            }
            if (progress.targetSteps > 0) {
                LinearProgressIndicator(
                    progress = { (progress.step.toFloat() / progress.targetSteps).coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth()
                )
            }
            Text("Прогресс: ${if (progress.targetSteps == 0) 0 else progress.step * 100 / progress.targetSteps}% • прогон ${progress.epoch}/${progress.epochs}", fontSize = 12.sp)
            Text("Прошло: ${formatSeconds(progress.elapsedSeconds)} • осталось: ${formatSeconds(progress.remainingSeconds)}", fontSize = 12.sp)
            Text("Loss: ${"%.4f".format(progress.loss)} • лучшее: ${if (progress.bestLoss == Float.MAX_VALUE) "—" else "%.4f".format(progress.bestLoss)}", fontSize = 12.sp)
            Text("Скорость: ${"%.1f".format(progress.tokensPerSecond)} токенов/сек", fontSize = 11.sp, color = Color.Gray)
        }
    }
}

/** Parses AI output into training pairs, tolerating bullets and code fences. */
private fun parseAiSamples(content: String): List<Pair<String, String>> {
    val cleaned = content.replace("```", "")
    val samples = ArrayList<Pair<String, String>>()
    cleaned.lineSequence().forEach { raw ->
        val line = raw.trim().trimStart('-', '*', '#', '>').trim()
        if (!line.contains('|')) return@forEach
        val parts = line.split('|', limit = 2)
        if (parts.size != 2) return@forEach
        val question = parts[0].substringAfter("Q:", parts[0]).trim().trimEnd(':').trim()
        val answer = parts[1].substringAfter("A:", parts[1]).trim().trimEnd(':').trim()
        if (question.length < 8 || answer.length < 12) return@forEach
        samples.add("Вопрос: $question" to "Ответ: $answer")
    }
    return samples
}

private fun formatCount(value: Long): String = when {
    value >= 1_000_000 -> "${"%.1f".format(value / 1_000_000.0)}M"
    value >= 1_000 -> "${"%.1f".format(value / 1_000.0)}K"
    else -> value.toString()
}

private fun formatSeconds(seconds: Float): String {
    if (!seconds.isFinite() || seconds <= 0f) return "—"
    return when {
        seconds < 60 -> "${seconds.toInt()} с"
        seconds < 3600 -> "${(seconds / 60).toInt()} м ${(seconds % 60).toInt()} с"
        else -> "${(seconds / 3600).toInt()} ч ${((seconds % 3600) / 60).toInt()} м"
    }
}

private fun buildChunks(text: String, contextLength: Int): List<IntArray> {
    val chunkSize = contextLength + 1
    if (text.length < chunkSize) return emptyList()
    val ids = NexusTokenizer.encode(text)
    if (ids.size < chunkSize) return emptyList()
    val chunks = ArrayList<IntArray>(ids.size / chunkSize)
    var start = 0
    while (start + chunkSize <= ids.size) {
        chunks.add(ids.copyOfRange(start, start + chunkSize))
        start += contextLength
    }
    return chunks
}

private fun queryName(context: Context, uri: android.net.Uri): String? =
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) cursor.getString(0) else null
    }

private fun readText(context: Context, uri: android.net.Uri): String =
    context.contentResolver.openInputStream(uri)?.use { stream ->
        val builder = StringBuilder()
        val reader = stream.bufferedReader(java.nio.charset.StandardCharsets.UTF_8)
        var remaining = 400_000
        while (remaining > 0) {
            val character = reader.read()
            if (character < 0) break
            builder.append(character.toChar())
            remaining -= Character.charCount(character)
        }
        builder.toString()
    } ?: ""
