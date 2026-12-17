// SKIPPY_DELETE: C++26 reasons on deleted functions, degraded gracefully.
// The pinning static_asserts live in tests/type_contracts_test.cpp; the
// "fallback can be dropped" check lives in tests/toolchain_test.cpp.
// A compiler that offers the reason in C++23 mode still reports it as an
// extension, fatal under this tree's -Wpedantic -Werror, so the reason is
// spelled only where it is standard.
#pragma once

#if defined(__cpp_deleted_function) && __cpp_deleted_function >= 202403L && __cplusplus > 202302L
#define SKIPPY_DELETE(reason) = delete (reason)
#else
#define SKIPPY_DELETE(reason) = delete
#endif
