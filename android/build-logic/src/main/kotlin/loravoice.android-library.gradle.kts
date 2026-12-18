plugins {
    id("com.android.library")
}

android { configureAndroid(this) }

kotlin {
    explicitApi()
    compilerOptions { strict(this) }
}

configureTests()

dependencies {
    testImplementation(catalog.library("kotlin-test"))
    testImplementation(catalog.library("junit"))
    testImplementation(catalog.library("kotlinx-coroutines-test"))
}
