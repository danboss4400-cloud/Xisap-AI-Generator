package com.neuralforge.studio

/** Result of a single validation question: expected answer vs. what the model produced. */
data class ValidationFailure(val question: String, val expected: String, val actual: String)

/** Aggregated validation report for one agent round. */
data class ValidationOutcome(val score: Float, val failures: List<ValidationFailure>)

/**
 * Offline quality check: the trained model answers a held-out set of questions and the answers
 * are scored by word-level F1 against the reference answer. No network or AI call is needed, so
 * the measurement is reproducible and the agent can decide on its own whether progress happened.
 */
object NexusEvaluator {
    fun evaluate(model: NexusModel, questions: List<Pair<String, String>>): ValidationOutcome {
        if (questions.isEmpty()) return ValidationOutcome(0f, emptyList())
        var sum = 0f
        val failures = ArrayList<ValidationFailure>()
        for ((question, expected) in questions) {
            val prompt = NexusTokenizer.encodeWithBos(question, model.config.contextLength).toList()
            val generated = model.greedyGenerate(prompt, 60)
            val actual = NexusTokenizer.decode(generated).trim()
            val score = similarity(expected, actual)
            sum += score
            if (score < 0.5f) failures.add(ValidationFailure(question, expected, actual.take(160)))
        }
        return ValidationOutcome(sum / questions.size, failures)
    }

    /** Word-level F1 between the reference answer and the model answer. */
    fun similarity(expected: String, actual: String): Float {
        val reference = words(expected)
        if (reference.isEmpty()) return 0f
        val produced = words(actual)
        if (produced.isEmpty()) return 0f
        val referenceCounts = reference.groupingBy { it }.eachCount()
        val producedCounts = produced.groupingBy { it }.eachCount()
        var overlap = 0
        for ((word, count) in referenceCounts) overlap += minOf(count, producedCounts[word] ?: 0)
        if (overlap == 0) return 0f
        val precision = overlap.toFloat() / produced.size
        val recall = overlap.toFloat() / reference.size
        return 2f * precision * recall / (precision + recall)
    }

    private fun words(text: String): List<String> =
        text.lowercase()
            .replace(Regex("[^а-яa-z0-9 ]+"), " ")
            .split(Regex("\\s+"))
            .filter { it.length > 2 }
            .take(40)
}
