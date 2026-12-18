# Builds the library with its JNI binding for the development machine, so that the
# Android module's tests can run the real engine on a desktop JVM. The Android app
# does not use this file: the parent project adds the binding itself there.
cmake_minimum_required(VERSION 3.22)
project(loravoice_jni_host LANGUAGES C CXX)

# Only the headers are needed. FindJNI would insist on the JVM and AWT libraries too.
find_path(JNI_INCLUDE_DIR jni.h HINTS ENV JAVA_HOME PATH_SUFFIXES include REQUIRED)
find_path(JNI_MD_INCLUDE_DIR jni_md.h PATHS ${JNI_INCLUDE_DIR}
    PATH_SUFFIXES linux darwin win32 NO_DEFAULT_PATH REQUIRED)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. native)
target_sources(loravoice_tts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/loravoice_jni.cpp)
target_include_directories(loravoice_tts PRIVATE ${JNI_INCLUDE_DIR} ${JNI_MD_INCLUDE_DIR})
