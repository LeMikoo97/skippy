# PR 06: build: shorten Vulkan shader-generator build paths

## Summary

Set `BINARY_DIR ${CMAKE_BINARY_DIR}/vulkan-shaders-gen-build` on `ExternalProject_Add(vulkan-shaders-gen ...)` in `ggml/src/ggml-vulkan/CMakeLists.txt`.

## Why

- `ExternalProject_Add`'s default binary directory (`<name>-prefix/src/<name>-build`) nests several extra path segments underneath `CMAKE_CURRENT_BINARY_DIR`.
- On Windows/MSVC, normal checkout depths can push compiler probe paths inside `vulkan-shaders-gen` past `MAX_PATH` (260 characters), failing configure or build.

## Files touched

- `ggml/src/ggml-vulkan/CMakeLists.txt`

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Note: Vulkan shader-generator execution requires `-DGGML_VULKAN=ON` and the Vulkan SDK; verified by patch check and CMake inspection.

## Risk

Very low. Pure build-directory layout change for the host shader-generator subproject.
