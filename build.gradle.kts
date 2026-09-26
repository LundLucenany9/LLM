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

tasks.test {
    useJUnitPlatform()
    environment("LD_LIBRARY_PATH", "/opt/cuda-12.6/lib64")
}
