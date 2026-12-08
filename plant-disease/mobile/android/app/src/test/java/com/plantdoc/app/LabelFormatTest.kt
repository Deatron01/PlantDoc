package com.plantdoc.app

import org.junit.Assert.assertEquals
import org.junit.Test

class LabelFormatTest {

    @Test
    fun formatsClassNamesForDisplay() {
        assertEquals("Apple - Apple scab", formatLabel("Apple___Apple_scab"))
        assertEquals("Cherry (including sour) - Powdery mildew", formatLabel("Cherry_(including_sour)___Powdery_mildew"))
        assertEquals("Pepper, bell - healthy", formatLabel("Pepper,_bell___healthy"))
        assertEquals("Corn (maize) - Common rust", formatLabel("Corn_(maize)___Common_rust_"))
    }
}
