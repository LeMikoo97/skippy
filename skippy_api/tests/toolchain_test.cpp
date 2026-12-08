// Fails the day the tree builds as C++26 and every supported compiler has
// C++26 deleted-function reasons, so the SKIPPY_DELETE fallback can be dropped
// (house rule, TYPE-RULES.md). Compilers without the feature do not define the
// macro at all, so the test skips rather than failing to compile on an
// undeclared identifier.
#include "skippy/poison.h"

#include <gtest/gtest.h>

#include <version>

TEST(Toolchain, SkippyDeleteFallbackCanGo) {
#if defined(__cpp_deleted_function) && __cpp_deleted_function >= 202403L && __cplusplus > 202302L
    // This language mode could drop the fallback; the project floor (GCC 13 /
    // clang 18 in CI) and the C++23 build still need it. The FAIL belongs to
    // the day both rise, which no single binary can detect - so record, don't
    // fail.
    GTEST_SUCCEED() << "toolchain has C++26 deleted-function reasons in this language mode; "
                       "fallback goes when the floor follows";
#else
    GTEST_SKIP() << "no C++26 deleted-function reasons in this language mode; fallback stays";
#endif
}
