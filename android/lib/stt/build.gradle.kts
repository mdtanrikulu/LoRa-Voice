plugins {
    id("loravoice.android-library")
}

android {
    namespace = "com.loravoice.stt"
    defaultConfig.consumerProguardFiles("consumer-rules.pro")
}

dependencies {
    api(libs.kotlinx.coroutines.core)
    implementation(libs.androidx.annotation)
    implementation(libs.moonshine) {
        // Used only by Moonshine's own downloader and its sample user interface. Leaving them out keeps network code
        // and a set of permissions out of the app.
        exclude(group = "com.squareup.okhttp3")
        exclude(group = "androidx.work")
        exclude(group = "com.google.android.material")
    }
}
