cmake_minimum_required(VERSION 3.22)
project(loravoice_tts VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# The engine is fetched at a fixed commit: model files and engine versions are
# tied together, and the wire format's model id assumes this pairing.
set(ZONOS3_GIT_TAG 77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74)
set(ZONOS3_SOURCE_DIR "" CACHE PATH "Existing ZONOS3-Mini checkout (default: fetch the pinned commit)")

if(NOT ZONOS3_SOURCE_DIR)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(zonos3
        GIT_REPOSITORY https://github.com/Zyphra/ZONOS3-Mini.git
        GIT_TAG ${ZONOS3_GIT_TAG}
        GIT_SUBMODULES servers/ggml/ggml third_party/zyphra-textnorm)
    FetchContent_GetProperties(zonos3)
    if(NOT zonos3_POPULATED)
        FetchContent_Populate(zonos3)
    endif()
    set(ZONOS3_SOURCE_DIR ${zonos3_SOURCE_DIR})
endif()

set(BUILD_SHARED_LIBS OFF)
set(BUILD_TESTING_SAVED ${BUILD_TESTING})
set(BUILD_TESTING OFF)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
if(ANDROID)
    # Dot-product and half-precision instructions roughly double inference speed.
    # Every phone with enough memory for the models has them (Cortex-A55/A75 on);
    # the JNI layer checks at run time and refuses to load the engine otherwise.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
endif()

# The engine's HTTP server links a Rust text normaliser and its CMake insists on
# finding cargo. None of our targets use it, so cargo is never actually run.
find_program(CARGO cargo)
if(NOT CARGO)
    set(CARGO "cargo-not-needed" CACHE FILEPATH "" FORCE)
endif()

add_subdirectory(${ZONOS3_SOURCE_DIR}/servers/ggml zonos3 EXCLUDE_FROM_ALL)
set(BUILD_TESTING ${BUILD_TESTING_SAVED})

# Send the engine's stderr output through lv_tts_set_log_callback().
foreach(engine_target zonos3 zonos3-audio)
    target_compile_definitions(${engine_target} PRIVATE LV_REDIRECT_ENGINE_LOG)
    if(MSVC)
        target_compile_options(${engine_target} PRIVATE "/FI${CMAKE_CURRENT_SOURCE_DIR}/src/engine_log.h")
    else()
        target_compile_options(${engine_target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/src/engine_log.h\">")
    endif()
endforeach()

add_library(loravoice_tts SHARED src/loravoice_tts.cpp src/engine_log.cpp)
if(ANDROID)
    target_sources(loravoice_tts PRIVATE jni/loravoice_jni.cpp)
    target_link_libraries(loravoice_tts PRIVATE log)
    target_link_options(loravoice_tts PRIVATE -Wl,-z,max-page-size=16384)
endif()
target_include_directories(loravoice_tts PUBLIC include)
target_link_libraries(loravoice_tts PRIVATE zonos3 zonos3-audio)
target_compile_options(loravoice_tts PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>)
set_target_properties(loravoice_tts PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
if(UNIX AND NOT APPLE)
    # Keep the engine's and ggml's symbols private to this library.
    target_link_options(loravoice_tts PRIVATE -Wl,--exclude-libs,ALL)
endif()

include(GNUInstallDirs)
install(TARGETS loravoice_tts
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/loravoice_tts.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

option(LORAVOICE_BUILD_TOOLS "Build the tool that makes the smaller model files" OFF)
if(LORAVOICE_BUILD_TOOLS AND NOT ANDROID)
    add_executable(shrink_model tools/shrink_model.cpp)
    target_link_libraries(shrink_model PRIVATE ggml)
endif()

option(LORAVOICE_BUILD_TESTS "Build the native tests" ${PROJECT_IS_TOP_LEVEL})
if(LORAVOICE_BUILD_TESTS AND NOT ANDROID)
    enable_testing()
    add_executable(test_abi tests/test_abi.c)
    target_link_libraries(test_abi PRIVATE loravoice_tts)
    add_test(NAME abi COMMAND test_abi)

    # Runs the real engine when LORAVOICE_MODELS_DIR names a directory with the
    # files listed in core/models.json, and is skipped otherwise.
    add_executable(test_speech tests/test_speech.c)
    target_link_libraries(test_speech PRIVATE loravoice_tts $<$<BOOL:${UNIX}>:m>)
    add_test(NAME speech COMMAND test_speech)
    set_tests_properties(speech PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
