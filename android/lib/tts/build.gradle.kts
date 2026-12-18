plugins {
    id("loravoice.android-library")
}

android {
    namespace = "com.loravoice.tts"
    ndkVersion = libs.versions.ndk.get()
    buildFeatures.buildConfig = true

    defaultConfig {
        consumerProguardFiles("consumer-rules.pro")
        ndk.abiFilters += "arm64-v8a"
        externalNativeBuild.cmake {
            targets += "loravoice_tts"
            // An unoptimised engine is far too slow to speak, so debug builds of the app use an optimised one too.
            arguments += listOf("-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DANDROID_STL=c++_static")
            providers.gradleProperty("loravoice.zonos3SourceDir").orNull?.let {
                arguments += "-DZONOS3_SOURCE_DIR=$it"
            }
        }
    }

    externalNativeBuild.cmake {
        path = rootDir.resolve("../native/CMakeLists.txt")
        version = libs.versions.cmake.get()
    }
}

tasks.withType<Test>().configureEach {
    // See NativeEngineTest. Without these the test is skipped.
    for (name in listOf("LORAVOICE_JNI_DIR", "LORAVOICE_MODELS_DIR")) {
        val value = providers.environmentVariable(name)
        inputs.property(name, value).optional(true)
        value.orNull?.let { systemProperty(name, it) }
    }
    providers.environmentVariable("LORAVOICE_JNI_DIR").orNull?.let { systemProperty("java.library.path", it) }
}

dependencies {
    api(libs.kotlinx.coroutines.core)
    testImplementation(libs.icu4j)
}
