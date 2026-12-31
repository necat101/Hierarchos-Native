plugins { id("com.android.application") }

android {
    namespace = "dev.hierarchos.unified"
    compileSdk = 35
    ndkVersion = "26.1.10909125"
    defaultConfig {
        applicationId = "dev.hierarchos.unified"
        minSdk = 30
        targetSdk = 35
        versionCode = 30011
        versionName = "0.3.0-rc.11"
        ndk { abiFilters += "arm64-v8a" }
        testInstrumentationRunner = "android.test.InstrumentationTestRunner"
    }
    useLibrary("android.test.runner")
    useLibrary("android.test.base")
    buildFeatures { buildConfig = true }
    buildTypes {
        create("studio") {
            applicationIdSuffix = ".studio"
            isDebuggable = true
            signingConfig = signingConfigs.getByName("debug")
        }
        // v0.3.0 release candidate: non-debuggable, no diagnostics or test
        // harness sources, signed with the local debug key only so it can
        // upgrade the installed studio build in place for device testing.
        // This is NOT the public distribution artifact.
        create("studioRc") {
            applicationIdSuffix = ".studio"
            isDebuggable = false
            signingConfig = signingConfigs.getByName("debug")
        }
        // Owner-signed distribution configuration: non-debuggable and
        // unsigned. The owner signs this artifact with the private release key.
        create("studioRelease") {
            applicationIdSuffix = ".studio"
            isDebuggable = false
        }
        debug { applicationIdSuffix = ".lab" }
        release { isMinifyEnabled = false } // unsigned until owner signing
    }
    for (releaseType in listOf("studioRc", "studioRelease")) {
        sourceSets.getByName(releaseType) {
            jniLibs.srcDir(rootProject.layout.buildDirectory.dir("studio/jni"))
            manifest.srcFile("src/studio/AndroidManifest.xml")
        }
    }
    sourceSets.getByName("studio") {
        jniLibs.srcDir(rootProject.layout.buildDirectory.dir("studio/jni"))
        if (providers.gradleProperty("studioChecks").isPresent) {
            java.srcDirs("src/studioCheck/java", "src/debug/java")
            java.exclude("**/Smoke.java", "**/WorkflowTest.java")
            assets.srcDir("src/studioCheck/assets")
            manifest.srcFile("src/studioCheck/AndroidManifest.xml")
        } else {
            manifest.srcFile("src/studio/AndroidManifest.xml")
        }
    }
    packaging { jniLibs.keepDebugSymbols += "**/libhierarchos_android.so" }
    // Release lint validation is part of the release gate. Material errors
    // fail the build; warnings are reported and reviewed.
    lint {
        checkReleaseBuilds = true
        abortOnError = true
        checkDependencies = false
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

for (mode in listOf("debug","release")) {
    val cap = mode.replaceFirstChar { it.uppercase() }
    val out = rootProject.layout.buildDirectory.dir("staged/$mode")
    android.sourceSets.getByName(mode).apply {
        jniLibs.srcDir(out.map { it.dir("jni") })
        assets.srcDir(out.map { it.dir("assets") })
    }
    val stage = tasks.register<Exec>("stage${cap}Rust") {
        workingDir = rootProject.projectDir.parentFile
        commandLine(System.getenv("PYTHON") ?: "python", "scripts/android/build.py", mode, "--native")
    }
    tasks.matching { it.name == "pre${cap}Build" || it.name == "merge${cap}JniLibFolders" ||
        it.name == "merge${cap}Assets" }.configureEach { dependsOn(stage) }
}
