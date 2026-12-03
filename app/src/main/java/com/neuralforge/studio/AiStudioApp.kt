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
import androidx.compose.ui.geometry.Offset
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
import java.util.concurrent.TimeUnit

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
    val message: String = "Готов к запуску"
)
private data class ModelSpec(val label: String, val detail: String, val dim: Int, val layers: Int, val heads: Int, val ffn: Int)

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

private fun renderAiInstruction(topic: String, count: Int): String =
    String.format(AI_INSTRUCTION_TEMPLATE, topic.ifBlank { "общие знания" }, count)

private val MODEL_PRESETS = listOf(
    ModelSpec("Tiny 0.8M", "dim 128, 4 слоя — обучение на телефоне реальное", 128, 4, 4, 256),
    ModelSpec("Small 2.4M", "dim 160, 5 слоёв — медленнее, но качественнее", 160, 5, 5, 320),
    ModelSpec("Medium 5.4M", "dim 192, 6 слоёв — тяжело для CPU, используй осторожно", 192, 6, 6, 384)
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NeoForgeApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val client = remember {
        OkHttpClient.Builder().connectTimeout(8, TimeUnit.SECONDS).readTimeout(25, TimeUnit.SECONDS).build()
    }

    var tab by remember { mutableIntStateOf(0) }
    var spec by remember { mutableStateOf(MODEL_PRESETS.first()) }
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
    var trainingNonce by remember { mutableIntStateOf(0) }
    var generation by remember { mutableStateOf("") }
    var inferencePrompt by remember { mutableStateOf("Привет") }
    var temperature by remember { mutableFloatStateOf(0.7f) }
    var exportStatus by remember { mutableStateOf("Экспорт ещё не выполнялся") }
    var importInfo by remember { mutableStateOf("Импорт .gguf — байт-в-байт копирование в Downloads") }

    var apiEndpoint by remember { mutableStateOf("https://anyrouter.dev/v1/chat/completions") }
    var apiKey by remember { mutableStateOf("") }
    var apiModel by remember { mutableStateOf("gpt-4o-mini") }
    var aiTopic by remember { mutableStateOf("") }
    var aiBusy by remember { mutableStateOf(false) }
    var aiStage by remember { mutableStateOf("AI-генератор датасета готов") }
    var aiLastResult by remember { mutableStateOf("") }
    var aiSamplesTotal by remember { mutableIntStateOf(0) }
    val clipboard = LocalClipboardManager.current

    val modelRef = remember { mutableStateOf<NexusModel?>(null) }

    fun log(message: String) {
        logs.add(0, message)
        if (logs.size > 150) logs.removeAt(logs.lastIndex)
    }

    fun addCorpusSample(title: String, body: String) {
        val sample = "$title\n$body"
        corpus.add(CorpusFile(title.take(48), sample.length, sample.take(120)))
        corpusText += (if (corpusText.isEmpty()) "" else "\n") + sample
        aiSamplesTotal++
    }

    val runAiGenerator: () -> Unit = {
        if (aiTopic.isBlank()) {
            aiStage = "Введи тему — без неё AI не поймёт, что генерировать"
        } else if (apiEndpoint.isBlank()) {
            aiStage = "Укажи API endpoint (OpenAI-совместимый)"
        } else {
        aiBusy = true
        aiStage = "Отправляю инструкцию в ${apiModel}…"
        aiLastResult = ""
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val instruction = renderAiInstruction(aiTopic, AI_REQUEST_COUNT)
                    val payload = JSONObject().apply {
                        put("model", apiModel)
                        put("messages", JSONArray().apply {
                            put(JSONObject().put("role", "system").put("content", instruction))
                            put(JSONObject().put("role", "user").put("content", "Тема: $aiTopic. Выполни инструкцию."))
                        })
                    }
                    val builder = Request.Builder().url(apiEndpoint).post(payload.toString().toRequestBody("application/json".toMediaType()))
                    if (apiKey.isNotBlank()) builder.header("Authorization", "Bearer $apiKey")
                    val response = client.newCall(builder.build()).execute()
                    val bodyText = response.body?.string().orEmpty()
                    if (!response.isSuccessful) error("HTTP ${response.code}: ${bodyText.take(200)}")
                    JSONObject(bodyText).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
                }
            }
            result.onSuccess { content ->
                val parsed = parseAiSamples(content)
                if (parsed.isEmpty()) {
                    aiStage = "AI ответил, но примеры не разобраны — проверь формат ответа"
                    log("[AI API] Ответ без примеров: ${content.take(200)}")
                } else {
                    parsed.forEach { addCorpusSample(it.first, it.second) }
                    aiLastResult = "Добавлено примеров: ${parsed.size} • всего сгенерировано AI: $aiSamplesTotal"
                    aiStage = "Готово: ${parsed.size} примеров добавлено в корпус"
                    log("[AI API] Тема '$aiTopic': получено ${parsed.size} примеров, корпус ${corpusText.length} символов")
                }
            }.onFailure { error ->
                aiStage = "Ошибка AI API: ${error.message}"
                log("[AI API ERROR] ${error.message}")
            }
            aiBusy = false
        }
        }
    }

    LaunchedEffect(networkAction) {
        val online = withContext(Dispatchers.IO) {
            try {
                val request = Request.Builder().url("https://connectivitycheck.gstatic.com/generate_204").get().build()
                client.newCall(request).execute().use { it.code in 200..399 }
            } catch (_: Exception) { false }
        }
        internetOnline = online
        statusNote = if (online) "Интернет доступен (для необязательной догрузки)" else "Офлайн-режим: работаем с локальными файлами"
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
        log("[CORPUS] Добавлено файлов: $addedFiles, символов: $addedChars. Всего в корпусе: ${corpusText.length}")
    }

    val ggufPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) { importInfo = "Файл не выбран"; return@rememberLauncherForActivityResult }
        scope.launch {
                val outcome = withContext(Dispatchers.IO) {
                    val summary = GgufFileIo.inspect(context, uri).getOrElse { return@withContext Result.failure<Pair<GgufSummary, String>>(it) }
                    GgufFileIo.importToDownloads(context, uri, summary).map { summary to it }
                }
                outcome.onSuccess { (summary, path) ->
                    importInfo = "Скопировано в $path\narch=${summary.architecture}, GGUF v${summary.version}, тензоров: ${summary.tensorCount}, KV: ${summary.metadataCount}, ${summary.sizeBytes / (1024 * 1024)} МБ"
                    log("[GGUF IMPORT] $importInfo")
                }.onFailure { error ->
                    importInfo = "Ошибка импорта: ${error.message}"
                    log("[GGUF IMPORT ERROR] ${error.message}")
                }
            }
    }

    Scaffold(topBar = {
        TopAppBar(title = {
            Column {
                Text("NEOFORGE • настоящий transformer", fontWeight = FontWeight.Bold, fontSize = 15.sp, color = MaterialTheme.colorScheme.primary)
                Text("${spec.label} • ${formatCount(NexusConfig(vocabSize = 259, dim = spec.dim, layers = spec.layers, heads = spec.heads, ffnDim = spec.ffn).parameterCount)} параметров", fontSize = 11.sp, color = Color(0xFF8B949E))
            }
        }, colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.surface))
    }, bottomBar = {
        NavigationBar {
            listOf(
                Icons.Default.Folder to "Корпус",
                Icons.Default.ModelTraining to "Обучение",
                Icons.Default.Chat to "Инференс",
                Icons.Default.SaveAlt to "GGUF",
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
                                aiBusy -> "AI создаёт датасет"
                                else -> "Ожидание"
                            },
                            fontWeight = FontWeight.Bold, fontSize = 13.sp
                        )
                        Text(if (aiBusy) aiStage else statusNote, fontSize = 11.sp, color = Color.Gray, maxLines = 2)
                    }
                    TextButton(onClick = { networkAction++ }) { Text("Проверить сеть") }
                }
            }
            Box(Modifier.weight(1f).fillMaxWidth()) {
                when (tab) {
                    0 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("1. AI-генератор датасета (по API)", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Впиши тему: приложение отправит полную инструкцию в любой OpenAI-совместимый endpoint (AnyRouter, OpenRouter, DeepSeek, локальный Ollama) и разложит ответ в обучающие пары. Ключ необязателен — если пустой, заголовок Authorization не отправляется.", fontSize = 12.sp, color = Color.Gray)
                        OutlinedTextField(apiEndpoint, { apiEndpoint = it }, label = { Text("API endpoint") }, modifier = Modifier.fillMaxWidth())
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(apiKey, { apiKey = it }, label = { Text("API key (опц.)") }, modifier = Modifier.weight(1f))
                            OutlinedTextField(apiModel, { apiModel = it }, label = { Text("Модель") }, modifier = Modifier.weight(0.8f))
                        }
                        OutlinedTextField(aiTopic, { aiTopic = it }, label = { Text("Тема для обучения") }, supportingText = { Text("Например: история Древнего Рима, основы Python, финансы для начинающих") }, modifier = Modifier.fillMaxWidth())
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            Button(onClick = { runAiGenerator() }, enabled = !aiBusy, modifier = Modifier.weight(1f)) {
                                Icon(Icons.Default.AutoAwesome, null); Spacer(Modifier.width(8.dp)); Text(if (aiBusy) "Генерирую…" else "Сгенерировать датасет")
                            }
                            OutlinedButton(onClick = {
                                clipboard.setText(AnnotatedString(renderAiInstruction(aiTopic.ifBlank { "общие знания" }, AI_REQUEST_COUNT)))
                                aiStage = "Инструкция скопирована в буфер обмена"
                            }) { Text("Копировать инструкцию") }
                        }
                        Text("Статус: $aiStage", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                        if (aiLastResult.isNotBlank()) Text(aiLastResult, fontSize = 12.sp, color = Color(0xFF00E676))
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text("Полная инструкция, которая уходит в AI ($AI_REQUEST_COUNT примеров):", fontSize = 11.sp, color = Color.Gray)
                                Text(renderAiInstruction(aiTopic.ifBlank { "общие знания" }, AI_REQUEST_COUNT), fontSize = 11.sp, fontFamily = FontFamily.Monospace, color = Color(0xFF8B949E))
                            }
                        }
                        HorizontalDivider()
                        Text("2. Локальный корпус (офлайн)", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Выбери .txt / .md / .json файлы. Весь текст остаётся на телефоне: копируется в память приложения и используется только для обучения. Лимит — 6 000 000 символов, чтобы не поймать OOM.", fontSize = 12.sp, color = Color.Gray)
                        Button(onClick = { filePicker.launch(arrayOf("text/plain", "text/markdown", "application/json", "text/*")) }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.NoteAdd, null); Spacer(Modifier.width(8.dp)); Text("Прикрепить текстовые файлы")
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            StatCard("Файлов", corpus.size.toString(), Modifier.weight(1f))
                            StatCard("Символов", formatCount(corpusText.length.toLong()), Modifier.weight(1f))
                            StatCard("От AI", aiSamplesTotal.toString(), Modifier.weight(1f))
                            StatCard("Токенов ~", formatCount((corpusText.length * 1.05).toLong()), Modifier.weight(1f))
                        }
                        corpus.forEach { file ->
                            Card(Modifier.fillMaxWidth()) {
                                Column(Modifier.padding(10.dp)) {
                                    Text(file.name, fontWeight = FontWeight.Bold, fontSize = 13.sp)
                                    Text("${formatCount(file.characters.toLong())} символов", fontSize = 11.sp, color = Color(0xFF00E676))
                                    Text(file.preview, fontSize = 10.sp, color = Color.Gray, maxLines = 2)
                                }
                            }
                        }
                        if (corpus.isEmpty()) {
                            Text("Файлы не выбраны. Можно вставить текст вручную:", fontSize = 12.sp, color = Color.Gray)
                            var manual by remember { mutableStateOf("") }
                            OutlinedTextField(manual, { manual = it }, label = { Text("Текст для обучения") }, modifier = Modifier.fillMaxWidth())
                            Button(onClick = {
                                if (manual.isNotBlank()) {
                                    corpus.add(CorpusFile("ручной_ввод.txt", manual.length, manual.take(120)))
                                    corpusText += (if (corpusText.isEmpty()) "" else "\n") + manual
                                    manual = ""
                                }
                            }) { Text("Добавить текст в корпус") }
                        }
                        HorizontalDivider()
                        Text("Живой лог операций", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Card(Modifier.fillMaxWidth().height(130.dp)) {
                            Box(Modifier.fillMaxSize().background(Color(0xFF090C10), RoundedCornerShape(8.dp)).padding(8.dp)) {
                                LazyColumn {
                                    items(logs) { Text(it, fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = Color(0xFF8B949E)) }
                                }
                            }
                        }
                    }
                    1 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("2. Обучение transformer на CPU", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Это настоящий forward + backward проход по всем весам с оптимизатором Adam. Один шаг = один фрагмент текста длиной контекст. Модель создаётся заново при старте; обучленные веса живут до выхода из приложения, экспорт сохраняет их в GGUF.", fontSize = 12.sp, color = Color.Gray)
                        MODEL_PRESETS.forEach { preset ->
                            Card(onClick = { spec = preset }, modifier = Modifier.fillMaxWidth().border(1.dp, if (spec.label == preset.label) MaterialTheme.colorScheme.primary else Color.Transparent, RoundedCornerShape(10.dp))) {
                                Column(Modifier.padding(10.dp)) {
                                    Text(preset.label, fontWeight = FontWeight.Bold)
                                    Text(preset.detail, fontSize = 11.sp, color = Color.Gray)
                                }
                            }
                        }
                        Text("Эпохи: $epochs")
                        Slider(epochs.toFloat(), { epochs = it.toInt().coerceIn(1, 20) }, valueRange = 1f..20f, steps = 19)
                        Text("Learning rate: ${"%.5f".format(learningRate)}")
                        Slider(learningRate, { learningRate = it }, valueRange = 0.00005f..0.01f)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                onClick = {
                                    if (corpusText.isBlank()) { log("[TRAIN] Корпус пуст — сначала добавь файлы"); return@Button }
                                    trainingNonce++
                                },
                                enabled = !progress.running, modifier = Modifier.weight(1f),
                                colors = ButtonDefaults.buttonColors(containerColor = if (progress.running) Color(0xFFFF5252) else MaterialTheme.colorScheme.primary)
                            ) { Icon(if (progress.running) Icons.Default.Stop else Icons.Default.PlayArrow, null); Text(if (progress.running) "Стоп" else "Старт") }
                            OutlinedButton(onClick = { lossHistory.clear(); log("[TRAIN] История loss очищена") }) { Text("Сброс") }
                        }
                        LaunchedEffect(trainingNonce) {
                            if (trainingNonce == 0 || corpusText.isBlank()) return@LaunchedEffect
                            val config = NexusConfig(vocabSize = 259, dim = spec.dim, layers = spec.layers, heads = spec.heads, ffnDim = spec.ffn, contextLength = (spec.dim * 1.5).toInt().coerceAtMost(256))
                            val model = NexusModel(config)
                            modelRef.value = model
                            val chunks = buildChunks(corpusText, config.contextLength)
                            if (chunks.isEmpty()) { log("[TRAIN] Недостаточно текста для окна ${config.contextLength}"); return@LaunchedEffect }
                            val target = chunks.size * epochs
                            progress = progress.copy(running = true, step = 0, targetSteps = target, epochs = epochs, message = "Инициализация весов")
                            log("[TRAIN] Старт: ${spec.label}, шагов: $target (чанков: ${chunks.size} × эпох: $epochs)")
                            val started = System.currentTimeMillis()
                            var done = 0
                            var loss = 0f
                            var best = Float.MAX_VALUE
                            withContext(Dispatchers.Default) {
                                for (epoch in 1..epochs) {
                                    for (chunk in chunks) {
                                        loss = model.adamStep(chunk, learningRate)
                                        done++
                                        if (loss < best) best = loss
                                        if (done % 3 == 0 || done == 1) {
                                            withContext(Dispatchers.Main) {
                                                lossHistory.add(loss)
                                                if (lossHistory.size > 90) lossHistory.removeAt(0)
                                                val elapsed = (System.currentTimeMillis() - started) / 1000f
                                                val perStep = elapsed / done
                                                progress = TrainingProgress(
                                                    running = true, step = done, targetSteps = target, epoch = epoch,
                                                    loss = loss, bestLoss = best, tokensPerSecond = config.contextLength / perStep,
                                                    elapsedSeconds = elapsed, remainingSeconds = perStep * (target - done),
                                                    message = "Обучение идёт"
                                                )
                                            }
                                        }
                                        if (done % 25 == 0) log("[TRAIN] шаг $done/$target эпоха $epoch loss ${"%.4f".format(loss)}")
                                    }
                                }
                            }
                            progress = progress.copy(running = false, message = "Готово. Лучшая loss: ${"%.4f".format(best)}")
                            log("[TRAIN] Завершено: шагов $done, loss ${"%.4f".format(loss)}, лучшее ${"%.4f".format(best)}")
                        }
                        ProgressCard(progress)
                        if (lossHistory.size > 1) {
                            Card(Modifier.fillMaxWidth().height(150.dp)) {
                                Column(Modifier.padding(10.dp)) {
                                    Text("Loss (последние ${lossHistory.size} шагов)", fontSize = 11.sp, color = Color.Gray)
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
                            if (sample == null) { log("[CHECK] Нужен текст"); return@Button }
                            scope.launch {
                                val report = withContext(Dispatchers.Default) {
                                    val model = modelRef.value ?: NexusModel(NexusConfig(contextLength = 64))
                                    model.gradientCheck(sample)
                                }
                                log("[GRADIENT CHECK]\n$report")
                            }
                        }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.CheckCircle, null); Spacer(Modifier.width(8.dp)); Text("Проверить градиенты численно")
                        }
                        HorizontalDivider()
                        Text("Живой лог операций", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Card(Modifier.fillMaxWidth().height(130.dp)) {
                            Box(Modifier.fillMaxSize().background(Color(0xFF090C10), RoundedCornerShape(8.dp)).padding(8.dp)) {
                                LazyColumn {
                                    items(logs) { Text(it, fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = Color(0xFF8B949E)) }
                                }
                            }
                        }
                    }
                    2 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("3. Инференс обученной модели", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        OutlinedTextField(inferencePrompt, { inferencePrompt = it }, label = { Text("Промпт") }, modifier = Modifier.fillMaxWidth())
                        Text("Temperature: ${"%.2f".format(temperature)}")
                        Slider(temperature, { temperature = it }, valueRange = 0.1f..1.5f)
                        Button(onClick = {
                            val model = modelRef.value
                            if (model == null) { generation = "Модель ещё не обучена. Сначала запусти обучение."; return@Button }
                            scope.launch {
                                val result = withContext(Dispatchers.Default) {
                                    val ids = NexusTokenizer.encodeWithBos(inferencePrompt, model.config.contextLength)
                                    NexusTokenizer.decode(model.generate(ids.toList(), 80, temperature))
                                }
                                generation = result
                                log("[INFER] Сгенерировано ${result.length} символов")
                            }
                        }, modifier = Modifier.fillMaxWidth()) { Text("Сгенерировать") }
                        Card(Modifier.fillMaxWidth()) {
                            Text(generation.ifEmpty { "Результат появится здесь…" }, Modifier.padding(14.dp), fontFamily = FontFamily.Monospace, fontSize = 13.sp)
                        }
                    }

                    3 -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("4. Экспорт и импорт GGUF", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        Text("Экспорт сохраняет обученную mini-Llama как настоящий GGUF (архитектура llama, полный tokenizer и метаданные). Такой файл открывается в llama.cpp, Ollama и LM Studio. Модель небольшая (~${formatCount((NexusConfig(vocabSize = 259, dim = spec.dim, layers = spec.layers, heads = spec.heads, ffnDim = spec.ffn).parameterCount))} параметров), поэтому вывод будет простым — это проверка совместимости, а не полноценная LLM.", fontSize = 12.sp, color = Color.Gray)
                        Button(onClick = {
                            val model = modelRef.value
                            if (model == null) { exportStatus = "Сначала обучи модель"; return@Button }
                            scope.launch {
                                val result = withContext(Dispatchers.IO) {
                                    NexusGgufWriter.export(context, model, "NeoForge-${spec.label.replace(' ', '_')}")
                                }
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
                        }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.Upload, null); Spacer(Modifier.width(8.dp)); Text("Экспортировать в llama.cpp GGUF")
                        }
                        Text(exportStatus, fontSize = 11.sp, color = Color.Gray)
                        HorizontalDivider()
                        Text("Импорт стороннего .gguf — копирует файл в Downloads без изменений байтов, чтобы его можно было открыть в llama.cpp.", fontSize = 12.sp, color = Color.Gray)
                        Button(onClick = { ggufPicker.launch(arrayOf("*/*")) }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.FileOpen, null); Spacer(Modifier.width(8.dp)); Text("Импортировать .gguf")
                        }
                        Text(importInfo, fontSize = 11.sp, color = Color.Gray)
                    }

                    else -> Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Железо и ограничения", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                        val config = NexusConfig(vocabSize = 259, dim = spec.dim, layers = spec.layers, heads = spec.heads, ffnDim = spec.ffn)
                        SpecRow("Архитектура", "Llama-совместимая (RMSNorm + RoPE + SwiGLU)")
                        SpecRow("Параметры", formatCount(config.parameterCount))
                        SpecRow("Вес, F32", "${config.parameterCount * 4 / (1024 * 1024)} МБ")
                        SpecRow("Память при обучении", "~${config.liveTensorBytes / (1024 * 1024)} МБ (веса + градиенты + Adam)")
                        SpecRow("Контекст", "${config.contextLength} токенов")
                        SpecRow("Словарь", "${NexusTokenizer.VOCAB_SIZE} байтовых токенов")
                        SpecRow("Процессор", "Poco X6 Pro, CPU-потоки")
                        SpecRow("Ограничение", "Большие LLM (1B+) на телефоне не обучаются; для них используй облако")
                    }
                }
            }
        }
    }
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
                Text(progress.message, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Text("${progress.step}/${progress.targetSteps}", fontSize = 12.sp, color = Color.Gray)
            }
            if (progress.targetSteps > 0) {
                LinearProgressIndicator(
                    progress = { (progress.step.toFloat() / progress.targetSteps).coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth()
                )
            }
            Text("Прогресс: ${if (progress.targetSteps == 0) 0 else progress.step * 100 / progress.targetSteps}% • эпоха ${progress.epoch}/${progress.epochs}", fontSize = 12.sp)
            Text("Прошло: ${formatSeconds(progress.elapsedSeconds)} • осталось: ${formatSeconds(progress.remainingSeconds)}", fontSize = 12.sp)
            Text("Loss: ${"%.4f".format(progress.loss)} • лучшее: ${if (progress.bestLoss == Float.MAX_VALUE) "—" else "%.4f".format(progress.bestLoss)}", fontSize = 12.sp)
            Text("Скорость: ${"%.1f".format(progress.tokensPerSecond)} токенов/сек", fontSize = 11.sp, color = Color.Gray)
        }
    }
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

/**
 * Parses AI output into training pairs. Accepts the strict `Q: ... | A: ...` lines, tolerates
 * list bullets and code fences, and drops anything that is not a usable question/answer pair.
 */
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

private fun queryName(context: Context, uri: android.net.Uri): String? =
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) cursor.getString(0) else null
    }

private fun readText(context: Context, uri: android.net.Uri): String =
    context.contentResolver.openInputStream(uri)?.use { stream ->
        val builder = StringBuilder()
        val reader = stream.bufferedReader(Charsets.UTF_8)
        var remaining = 400_000
        while (remaining > 0) {
            val chunk = reader.read()
            if (chunk < 0) break
            builder.append(chunk.toChar())
            remaining -= Character.charCount(chunk)
        }
        builder.toString()
    } ?: ""
