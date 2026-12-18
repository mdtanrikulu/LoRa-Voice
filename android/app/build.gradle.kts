plugins {
    id("loravoice.android-application")
    alias(libs.plugins.kotlin.serialization)
}

android {
    namespace = "com.loravoice.app"

    defaultConfig {
        applicationId = "com.loravoice.app"
        versionCode = 1
        versionName = "2.0.0"
        // The speech engine exists for 64-bit ARM only. Without this the app would install elsewhere and not speak.
        ndk.abiFilters += "arm64-v8a"
    }

    buildFeatures.buildConfig = true

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
        }
    }
}

val modelRegistry = tasks.register<GenerateModelRegistry>("generateModelRegistry") {
    registry = rootDir.resolve("../core/models.json")
}

androidComponents.onVariants { variant ->
    variant.sources.assets?.addGeneratedSourceDirectory(modelRegistry, GenerateModelRegistry::assets)
}

dependencies {
    implementation(project(":lib:protocol"))
    implementation(project(":lib:radio"))
    implementation(project(":lib:stt"))
    implementation(project(":lib:tts"))

    implementation(platform(libs.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.core)
    implementation(libs.androidx.datastore)
    implementation(libs.androidx.lifecycle.compose)
    implementation(libs.androidx.lifecycle.viewmodel)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.compose.material3)
    implementation(libs.compose.ui)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)

    testImplementation(libs.robolectric)
}
