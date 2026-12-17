import com.android.build.api.dsl.CommonExtension
import org.gradle.api.JavaVersion
import org.gradle.api.Project

internal fun Project.configureAndroid(extension: CommonExtension) {
    extension.compileSdk {
        version = release(catalog.version("compileSdk").toInt()) {
            minorApiLevel = catalog.version("compileSdkMinor").toInt()
        }
    }
    extension.defaultConfig.minSdk = catalog.version("minSdk").toInt()
    extension.compileOptions.apply {
        sourceCompatibility = JavaVersion.toVersion(catalog.version("jvmTarget"))
        targetCompatibility = JavaVersion.toVersion(catalog.version("jvmTarget"))
    }
    extension.lint.apply {
        warningsAsErrors = true
        checkDependencies = false
        // These depend on what was released since the last commit, not on the code.
        disable += setOf("GradleDependency", "NewerVersionAvailable", "AndroidGradlePluginVersion", "OldTargetApi")
        // The speech engine is built for 64-bit ARM only.
        disable += "ChromeOsAbiSupport"
    }
    extension.testOptions.unitTests.isIncludeAndroidResources = true
}
