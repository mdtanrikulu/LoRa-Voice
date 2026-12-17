plugins {
    `java-library`
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.toVersion(catalog.version("jvmTarget"))
    targetCompatibility = JavaVersion.toVersion(catalog.version("jvmTarget"))
}

kotlin {
    explicitApi()
    compilerOptions { strict(this) }
}

configureTests()

dependencies {
    testImplementation(catalog.library("kotlin-test"))
    testImplementation(catalog.library("junit"))
}
