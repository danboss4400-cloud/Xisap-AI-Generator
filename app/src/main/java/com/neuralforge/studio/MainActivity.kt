package com.neuralforge.studio

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.ui.graphics.Color

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val theme = darkColorScheme(
            primary = Color(0xFF00E5FF),
            secondary = Color(0xFF7C4DFF),
            background = Color(0xFF0D1117),
            surface = Color(0xFF161B22),
            onPrimary = Color.Black,
            onBackground = Color(0xFFE6EDF3),
            onSurface = Color(0xFFE6EDF3)
        )
        setContent { MaterialTheme(colorScheme = theme) { NeuralForgeScreen() } }
    }
}
