plugins {
    id("loravoice.android-library")
}

android {
    namespace = "com.loravoice.radio"
}

dependencies {
    api(project(":lib:protocol"))
    api(libs.kotlinx.coroutines.core)
    implementation(libs.meshtastic.core)
    implementation(libs.meshtastic.transport.ble)
    testImplementation(libs.meshtastic.testing)
}
