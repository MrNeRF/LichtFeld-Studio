# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# PTX-only builds ship ptx_fatbin_inventory.json beside the executable: every
# compute_${BUILD_CUDA_MIN_SM} fatbin container the application can load, found
# by scanning the runtime directories (no kernel list is kept by hand). The
# startup precompiler (src/app/ptx_precompile.cpp) feeds it to the driver once
# per GPU, driver and build. Native builds never include this file.

set(_lfs_ptx_inventory_tool "${CMAKE_SOURCE_DIR}/tools/generate_ptx_inventory.py")

# Build tree: the executable's directory holds the shared libraries and the
# codec copies; the Python module stays in its own target directory.
set(_lfs_ptx_build_roots
    --root "$<TARGET_FILE_DIR:${PROJECT_NAME}>/extensions"
    --root "$<TARGET_FILE_DIR:lfs_py>")
add_custom_target(lfs_ptx_inventory ALL
    COMMAND "${Python_EXECUTABLE}" "${_lfs_ptx_inventory_tool}"
        --exe "$<TARGET_FILE:${PROJECT_NAME}>"
        ${_lfs_ptx_build_roots}
        --ptx-arch ${BUILD_CUDA_MIN_SM}
    COMMENT "Generating the PTX fatbin inventory"
    VERBATIM)
add_dependencies(lfs_ptx_inventory ${PROJECT_NAME} lfs_py)

# Installed layouts: regenerate from the installed files, after every runtime
# install step (including the Windows portable manifest rewrite of the EXE).
if(WIN32 AND BUILD_PORTABLE)
    set(_lfs_ptx_installed_exe "\${CMAKE_INSTALL_PREFIX}/$<TARGET_FILE_NAME:${PROJECT_NAME}>")
else()
    set(_lfs_ptx_installed_exe "\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/$<TARGET_FILE_NAME:${PROJECT_NAME}>")
endif()
install(CODE "
    set(_lfs_ptx_roots)
    foreach(_lfs_ptx_dir IN ITEMS
            \"${CMAKE_INSTALL_BINDIR}\"
            \"${CMAKE_INSTALL_LIBDIR}\"
            \"${CMAKE_INSTALL_LIBDIR}/extensions\"
            \"${CMAKE_INSTALL_LIBDIR}/python\"
            \"extensions\")
        list(APPEND _lfs_ptx_roots --root \"\${CMAKE_INSTALL_PREFIX}/\${_lfs_ptx_dir}\")
    endforeach()
    execute_process(
        COMMAND \"${Python_EXECUTABLE}\" \"${_lfs_ptx_inventory_tool}\"
            --exe \"${_lfs_ptx_installed_exe}\"
            \${_lfs_ptx_roots}
            --ptx-arch ${BUILD_CUDA_MIN_SM}
        RESULT_VARIABLE _lfs_ptx_result)
    if(NOT _lfs_ptx_result EQUAL 0)
        message(FATAL_ERROR \"PTX fatbin inventory generation failed for the installed layout\")
    endif()
" COMPONENT runtime)
