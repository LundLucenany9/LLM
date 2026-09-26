plugins {
    id("java")
}

group = "de.lundlucenany9"
version = "1.0-SNAPSHOT"

repositories {
    mavenCentral()
}

val jcudaVersion = "12.6.0"

dependencies {
    implementation("org.jcuda:jcuda:$jcudaVersion") {
        isTransitive = false
    }
    implementation("org.jcuda:jcuda-natives:$jcudaVersion:linux-x86_64")
    implementation("org.jcuda:jcublas:$jcudaVersion") {
        isTransitive = false
    }
    implementation("org.jcuda:jcublas-natives:$jcudaVersion:linux-x86_64")

    testImplementation(platform("org.junit:junit-bom:6.0.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

val compileCudaKernels by tasks.registering {
    val source = layout.projectDirectory.file("src/main/cuda/CudaKernels.cu")
    val output = layout.buildDirectory.file("generated/cuda/CudaKernels.ptx")
    inputs.file(source)
    outputs.file(output)
    doLast {
        val outputFile = output.get().asFile
        outputFile.parentFile.mkdirs()
        val process = ProcessBuilder(
            "/usr/bin/clang++",
            "--cuda-gpu-arch=sm_61",
            "--cuda-device-only",
            "--cuda-path=/opt/cuda-12.6",
            "-std=c++20",
            "-S",
            source.asFile.absolutePath,
            "-o",
            outputFile.absolutePath
        ).redirectErrorStream(true).start()
        val compilerOutput = process.inputStream.bufferedReader().readText()
        val exitCode = process.waitFor()
        if (exitCode != 0) {
            throw GradleException("CUDA compiler failed with exit code $exitCode:\\n$compilerOutput")
        }
    }
}

tasks.processResources {
    dependsOn(compileCudaKernels)
    from(layout.buildDirectory.dir("generated/cuda")) {
        into("cuda")
    }
}

tasks.test {
    useJUnitPlatform()
    dependsOn(compileCudaKernels)
    environment("LD_LIBRARY_PATH", "/opt/cuda-12.6/lib64")
}
