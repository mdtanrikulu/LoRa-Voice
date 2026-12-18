plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    configureAndroid(this)
    defaultConfig.targetSdk = catalog.version("targetSdk").toInt()
    buildFeatures.compose = true
}

kotlin {
    compilerOptions { strict(this) }
}

configureTests()

dependencies {
    testImplementation(catalog.library("kotlin-test"))
    testImplementation(catalog.library("junit"))
    testImplementation(catalog.library("kotlinx-coroutines-test"))
}
