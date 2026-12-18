import org.gradle.api.Project
import org.gradle.api.tasks.testing.Test
import org.gradle.api.tasks.testing.logging.TestExceptionFormat
import org.gradle.kotlin.dsl.withType
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.KotlinJvmCompilerOptions

internal fun Project.strict(options: KotlinJvmCompilerOptions) {
    options.jvmTarget.set(JvmTarget.fromTarget(catalog.version("jvmTarget")))
    options.allWarningsAsErrors.set(true)
    options.progressiveMode.set(true)
}

internal fun Project.configureTests() {
    // Every platform checks itself against the same files, so they are read in place rather than copied.
    val contract = rootDir.resolve("../core")
    tasks.withType<Test>().configureEach {
        systemProperty("loravoice.core", contract.path)
        inputs
            .files(contract.resolve("test-vectors.json"), contract.resolve("session-scenarios.json"))
            .withPropertyName("protocolContract")
        inputs.file(contract.resolve("models.json")).withPropertyName("modelRegistry")
        testLogging { exceptionFormat = TestExceptionFormat.FULL }
    }
}
