# Inject Inkling 2 Mini dense matmul shapes into test-backend-ops' perf list (kit copy only):
# the q8_0 projections and lm head and the small f32 control matrices, at 1-16 rows, so
# `test-backend-ops perf -o MUL_MAT -p inkling` times the kernels a decode or verify batch picks.
import sys
p = sys.argv[1] + '/tests/test-backend-ops.cpp'
s = open(p).read()
anchor = 'static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {\n    std::vector<std::unique_ptr<test_case>> test_cases;\n'
assert anchor in s, 'perf list anchor not found'
inj = anchor + '''
    // inkling: dense shapes (m, k) at the row counts of decode and small verify batches
    for (int64_t n : {1, 2, 3, 4, 8, 12, 16}) {
        for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{3072, 2304}, {2304, 3072}, {1024, 2304}, {201024, 2304}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}));
        }
        for (auto mk : std::vector<std::pair<int64_t, int64_t>>{{2304, 64}, {4608, 64}, {64, 4608}, {128, 2304}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, mk.first, n, mk.second, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 24, n, 2304, {1, 1}, {1, 1}));
    }
'''
s = s.replace(anchor, inj, 1)
open(p, 'w').write(s)
print('inkling matmul perf cases added')
