# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.20)

set(_lfs_thumbnail_standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(LichtFeld-Thumbnail VERSION 0.5.6 LANGUAGES CXX)
    set(_lfs_thumbnail_standalone ON)
endif()

set(LFS_THUMBNAIL_VERSION "${PROJECT_VERSION}")
if(NOT LFS_THUMBNAIL_VERSION)
    set(LFS_THUMBNAIL_VERSION "0.5.6")
endif()
set(LFS_THUMBNAIL_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
set(LFS_THUMBNAIL_VERSION_MINOR "${PROJECT_VERSION_MINOR}")
set(LFS_THUMBNAIL_VERSION_PATCH "${PROJECT_VERSION_PATCH}")
if("${LFS_THUMBNAIL_VERSION_MAJOR}" STREQUAL "")
    set(LFS_THUMBNAIL_VERSION_MAJOR 0)
    set(LFS_THUMBNAIL_VERSION_MINOR 5)
    set(LFS_THUMBNAIL_VERSION_PATCH 6)
endif()

set(LFS_THUMBNAIL_EXTERNAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../external")

set(LFS_THUMBNAIL_CORE_SOURCES
    core/crc.cpp
    core/licht_preview.cpp
    core/png_validator.cpp
    core/image.cpp
    core/ply_reader.cpp
    core/splat_rasterizer.cpp
    core/ply_thumbnail.cpp
)

set(LFS_THUMBNAIL_CORE_HEADERS
    core/limits.hpp
    core/stream.hpp
    core/crc.hpp
    core/licht_preview.hpp
    core/png_validator.hpp
    core/image.hpp
    core/ply_reader.hpp
    core/splat_rasterizer.hpp
    core/ply_thumbnail.hpp
)

# Dynamic-CRT / default static core library used by tests and the Linux CLI.
add_library(lfs_thumbnail_core STATIC
    ${LFS_THUMBNAIL_CORE_SOURCES}
    ${LFS_THUMBNAIL_CORE_HEADERS}
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(lfs_thumbnail_core PRIVATE
        linux/png_codec.hpp
        linux/png_codec.cpp
    )
    target_include_directories(lfs_thumbnail_core PRIVATE
        "${LFS_THUMBNAIL_EXTERNAL_DIR}"
    )
    target_compile_definitions(lfs_thumbnail_core PRIVATE
        _FILE_OFFSET_BITS=64
    )
endif()

target_include_directories(lfs_thumbnail_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
)

set_target_properties(lfs_thumbnail_core PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    target_compile_options(lfs_thumbnail_core PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(lfs_thumbnail_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(lichtfeld-thumbnailer
        linux/main.cpp
    )
    target_link_libraries(lichtfeld-thumbnailer PRIVATE lfs_thumbnail_core)
    target_compile_definitions(lichtfeld-thumbnailer PRIVATE
        LFS_THUMBNAIL_VERSION="${LFS_THUMBNAIL_VERSION}"
        _FILE_OFFSET_BITS=64
    )
    target_compile_options(lichtfeld-thumbnailer PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(lichtfeld-thumbnailer PRIVATE -Wl,--as-needed)
    set_target_properties(lichtfeld-thumbnailer PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        SKIP_BUILD_RPATH TRUE
        BUILD_RPATH ""
        INSTALL_RPATH ""
        INSTALL_RPATH_USE_LINK_PATH FALSE
        BUILD_WITH_INSTALL_RPATH FALSE
    )
endif()

if(WIN32)
    # Static-CRT core library dedicated to the out-of-proc COM provider DLL so
    # LichtFeldThumbnail.dll has zero VCRUNTIME/MSVCP external runtime deps.
    add_library(lfs_thumbnail_core_mt STATIC
        ${LFS_THUMBNAIL_CORE_SOURCES}
        ${LFS_THUMBNAIL_CORE_HEADERS}
    )
    target_include_directories(lfs_thumbnail_core_mt PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/core"
        "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
    set_target_properties(lfs_thumbnail_core_mt PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
    if(MSVC)
        target_compile_options(lfs_thumbnail_core_mt PRIVATE /W4 /permissive- /utf-8)
    endif()

    add_library(LichtFeldThumbnail SHARED
        windows/clsid.hpp
        windows/istream_reader.hpp
        windows/wic_decoder.hpp
        windows/wic_decoder.cpp
        windows/dib_convert.hpp
        windows/dib_convert.cpp
        windows/com_provider.cpp
        windows/LichtFeldThumbnail.def
        windows/LichtFeldThumbnail.rc
    )
    target_link_libraries(LichtFeldThumbnail PRIVATE
        lfs_thumbnail_core_mt
        ole32
        uuid
        gdi32
        windowscodecs
    )
    target_compile_definitions(LichtFeldThumbnail PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        UNICODE
        _UNICODE
        LFS_THUMBNAIL_VERSION="${LFS_THUMBNAIL_VERSION}"
        LFS_THUMBNAIL_VERSION_MAJOR=${LFS_THUMBNAIL_VERSION_MAJOR}
        LFS_THUMBNAIL_VERSION_MINOR=${LFS_THUMBNAIL_VERSION_MINOR}
        LFS_THUMBNAIL_VERSION_PATCH=${LFS_THUMBNAIL_VERSION_PATCH}
    )
    set_target_properties(LichtFeldThumbnail PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        PREFIX ""
        OUTPUT_NAME "LichtFeldThumbnail"
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
    if(MSVC)
        target_compile_options(LichtFeldThumbnail PRIVATE /W4 /permissive- /utf-8)
    endif()
endif()

if(_lfs_thumbnail_standalone)
    option(LFS_THUMBNAIL_BUILD_STANDALONE_TESTS "Build standalone thumbnail core GTests" OFF)
    if(LFS_THUMBNAIL_BUILD_STANDALONE_TESTS)
        enable_testing()
        find_package(GTest REQUIRED)
        find_package(Threads REQUIRED)

        add_executable(lichtfeld_thumbnail_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_thumbnail_core.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_thumbnail_windows.cpp"
        )
        target_link_libraries(lichtfeld_thumbnail_tests PRIVATE
            lfs_thumbnail_core
            GTest::gtest_main
            Threads::Threads
        )
        if(WIN32)
            target_link_libraries(lichtfeld_thumbnail_tests PRIVATE
                ole32
                gdi32
                uuid
            )
            if(TARGET LichtFeldThumbnail)
                add_dependencies(lichtfeld_thumbnail_tests LichtFeldThumbnail)
            endif()
        endif()
        set_target_properties(lichtfeld_thumbnail_tests PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        if(MSVC)
            target_compile_options(lichtfeld_thumbnail_tests PRIVATE /W4 /permissive- /utf-8)
            target_compile_definitions(lichtfeld_thumbnail_tests PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
        else()
            target_compile_options(lichtfeld_thumbnail_tests PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME lichtfeld_thumbnail_tests COMMAND lichtfeld_thumbnail_tests)
        if(WIN32 AND TARGET LichtFeldThumbnail)
            set_property(TEST lichtfeld_thumbnail_tests APPEND PROPERTY
                ENVIRONMENT "LFS_THUMBNAIL_DLL_PATH=$<TARGET_FILE:LichtFeldThumbnail>")
        endif()

        add_executable(lichtfeld_thumbnail_ply_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_thumbnail_ply.cpp"
        )
        target_link_libraries(lichtfeld_thumbnail_ply_tests PRIVATE
            lfs_thumbnail_core
            GTest::gtest_main
            Threads::Threads
        )
        set_target_properties(lichtfeld_thumbnail_ply_tests PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        if(MSVC)
            target_compile_options(lichtfeld_thumbnail_ply_tests PRIVATE /W4 /permissive- /utf-8)
            target_compile_definitions(lichtfeld_thumbnail_ply_tests PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
        else()
            target_compile_options(lichtfeld_thumbnail_ply_tests PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME lichtfeld_thumbnail_ply_tests COMMAND lichtfeld_thumbnail_ply_tests)
    endif()
endif()
unset(_lfs_thumbnail_standalone)
