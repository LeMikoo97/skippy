// CHECKS: skippy-no-raw-pointer
struct Node {
    int* payload;
    // CHECK: [[@LINE-1]]:10: warning: raw pointer 'payload'
};

int gather(int* data);
// CHECK: [[@LINE-1]]:17: warning: raw pointer 'data'

int* produce();
// CHECK: [[@LINE-1]]:6: warning: raw pointer 'produce'

using Callback = void (*)(int); // negative: function pointers are not data pointers

// Negative: implicit lambda `this` captures ([this] and [&]) and compiler-predeclared
// `operator new` / `operator new[]` must produce zero diagnostics.
struct LambdaCapture {
    int value = 1;
    [[nodiscard]] int read() const {
        const auto by_this = [this]() { return value; };
        const auto by_ref = [&]() { return value; };
        return by_this() + by_ref();
    }
};

inline void exercise_implicit_operator_new() { delete new int(1); }

int main(int argc, char** argv) {
    return argc + (argv != nullptr);
} // negative: argv is allow-listed
