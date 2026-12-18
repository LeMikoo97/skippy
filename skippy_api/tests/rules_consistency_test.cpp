// Gap A: the rules can contradict each other and nothing noticed (P1-2: a
// code rule cited as *the pattern* the shape a trap forbids). This test parses
// AGENTS.md and TYPE-RULES.md for the role tags every symbol citation must
// carry — (pattern: `X`) / (anti-pattern: `X`) — and for backtick-quoted
// paths, and fails when:
//  1. the same symbol is tagged pattern in one place and anti-pattern in
//     another;
//  2. a cited path no longer exists in the tree;
//  3. an anti-pattern symbol still exists under include/ or src/.
// The parser is pinned by unit tests on synthetic text, so each failure class
// is provable without depending on the docs' current state; the tree
// assertions then run against the real files.
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

namespace {

namespace fs = std::filesystem;

struct Tag {
    std::string symbol;
    std::string kind; // "pattern" | "anti-pattern"
    std::string file;
    int line = 0;
};

std::vector<Tag> parse_tags(std::string_view text, std::string_view file) {
    std::vector<Tag> tags;
    int line = 1;
    std::string_view::size_type at = 0;
    while (at < text.size()) {
        const auto eol = text.find('\n', at);
        const std::string_view row =
            text.substr(at, eol == std::string_view::npos ? std::string_view::npos : eol - at);
        for (const std::string_view kind : {"pattern", "anti-pattern"}) {
            std::string_view::size_type cursor = 0;
            const std::string marker = std::string(kind) + ": ``";
            const std::string plain = std::string(kind) + ": `";
            while (true) {
                auto hit = row.find(plain, cursor);
                if (hit == std::string_view::npos) break;
                // "anti-pattern:" contains "pattern:"; the inner hit is not a tag.
                if (kind == "pattern" && hit > 0 && row[hit - 1] == '-') {
                    cursor = hit + plain.size();
                    continue;
                }
                const auto start = hit + plain.size();
                const auto end = row.find('`', start);
                if (end == std::string_view::npos) break;
                if (row.compare(hit, marker.size(), marker) == 0) {
                    cursor = end + 1;
                    continue; // double-backtick markdown escape, not a tag
                }
                tags.push_back(Tag{std::string(row.substr(start, end - start)), std::string(kind),
                                   std::string(file), line});
                cursor = end + 1;
            }
        }
        if (eol == std::string_view::npos) break;
        ++line;
        at = eol + 1;
    }
    return tags;
}

std::vector<std::string> parse_paths(std::string_view text) {
    // Backtick-quoted tokens that look like tree paths (contain '/', end in a
    // known source or doc extension). Globs and URLs are not paths.
    std::vector<std::string> paths;
    std::string_view::size_type cursor = 0;
    while (true) {
        const auto start = text.find('`', cursor);
        if (start == std::string_view::npos) break;
        const auto end = text.find('`', start + 1);
        if (end == std::string_view::npos) break;
        const std::string_view token = text.substr(start + 1, end - start - 1);
        static constexpr std::string_view extensions[] = {
            ".h", ".hpp", ".cpp", ".rs", ".md", ".txt", ".sh", ".json", ".c", ".just", ".patch"};
        for (const auto extension : extensions) {
            if (token.ends_with(extension) && token.find('/') != std::string_view::npos &&
                token.find('*') == std::string_view::npos &&
                token.find('<') == std::string_view::npos &&
                token.find('>') == std::string_view::npos &&
                token.find(' ') == std::string_view::npos && !token.starts_with("http")) {
                paths.emplace_back(token);
                break;
            }
        }
        cursor = end + 1;
    }
    return paths;
}

std::string read_file(const fs::path& path) {
    std::ifstream stream(path);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string read_nonempty_doc(const fs::path& path) {
    auto text = read_file(path);
    EXPECT_FALSE(text.empty()) << "failed to read non-empty doc: " << path;
    return text;
}

std::string_view leaf_symbol(std::string_view symbol) {
    const auto pos = symbol.rfind("::");
    return pos == std::string_view::npos ? symbol : symbol.substr(pos + 2);
}

const fs::path& skippy_api_dir() {
    static const fs::path dir = fs::path(SKIPPY_API_SOURCE_DIR);
    return dir;
}

fs::path resolve(const std::string& cited, const fs::path& doc_dir, bool allow_upstream = false) {
    const fs::path base = skippy_api_dir();
    const fs::path repo_root = base.parent_path();
    for (const fs::path& prefix : {doc_dir, base, repo_root}) {
        const fs::path candidate = prefix / cited;
        if (fs::is_regular_file(candidate)) return candidate;
    }
    if (std::string_view{cited}.ends_with(".patch")) {
        const fs::path patch_candidate = repo_root / "llama_cpp/patches" / cited;
        if (fs::is_regular_file(patch_candidate)) return patch_candidate;
    }
    if (allow_upstream) {
        const fs::path llama_deps = repo_root / ".deps/llama.cpp";
        const std::string_view view{cited};
        if (view.starts_with(".deps/llama.cpp/")) {
            const fs::path candidate = repo_root / cited;
            if (fs::is_regular_file(candidate)) return candidate;
        } else if (view.starts_with("llama.cpp/")) {
            const fs::path candidate = llama_deps / std::string(view.substr(10));
            if (fs::is_regular_file(candidate)) return candidate;
        }
    }
    return {};
}

bool is_ident_char(char ch) noexcept {
    const auto u = static_cast<unsigned char>(ch);
    return std::isalnum(u) != 0 || ch == '_';
}

std::string strip_cpp_comments(std::string_view source) {
    std::string out;
    out.reserve(source.size());
    std::size_t i = 0;
    while (i < source.size()) {
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '/') {
            i += 2;
            while (i < source.size() && source[i] != '\n')
                ++i;
            continue;
        }
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '*') {
            i += 2;
            while (i + 1 < source.size() && !(source[i] == '*' && source[i + 1] == '/'))
                ++i;
            i = (i + 1 < source.size()) ? (i + 2) : source.size();
            out.push_back(' ');
            continue;
        }
        out.push_back(source[i]);
        ++i;
    }
    return out;
}

bool contains_identifier_token(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return false;
    const bool check_boundaries = is_ident_char(needle.front()) && is_ident_char(needle.back());
    std::size_t cursor = 0;
    while (true) {
        const auto pos = haystack.find(needle, cursor);
        if (pos == std::string_view::npos) return false;
        if (!check_boundaries) return true;
        const bool left_ok = (pos == 0) || !is_ident_char(haystack[pos - 1]);
        const bool right_ok = (pos + needle.size() == haystack.size()) ||
                              !is_ident_char(haystack[pos + needle.size()]);
        if (left_ok && right_ok) return true;
        cursor = pos + 1;
    }
}

TEST(RulesConsistency, ParserDetectsTagConflicts) {
    const auto tags = parse_tags("a (pattern: `X`) b\n c (anti-pattern: `X`) d", "synthetic");
    ASSERT_EQ(tags.size(), 2u);
    EXPECT_EQ(tags[0].kind, "pattern");
    EXPECT_EQ(tags[1].kind, "anti-pattern");
    EXPECT_EQ(tags[0].symbol, tags[1].symbol);
}

TEST(RulesConsistency, ParserExtractsCitedPaths) {
    const auto paths = parse_tags("", "x"); // not paths
    const auto cited = parse_paths(
        "see `tidy/test/no_mutex.cpp` and `just/skippy.just` but not ``code`` or `https://x/y.md`");
    ASSERT_EQ(cited.size(), 2u);
    EXPECT_EQ(cited[0], "tidy/test/no_mutex.cpp");
    EXPECT_EQ(cited[1], "just/skippy.just");
}

TEST(RulesConsistency, LeafSymbolHandlesUnqualifiedAndQualified) {
    EXPECT_EQ(leaf_symbol("str.replace"), "str.replace");
    EXPECT_EQ(leaf_symbol("LlamaBackend::last_load_error_"), "last_load_error_");
    EXPECT_EQ(leaf_symbol("::global_symbol"), "global_symbol");
}

TEST(RulesConsistency, ResolveRejectsDirectoriesAndUnprefixedUpstreamPaths) {
    EXPECT_TRUE(resolve("include", skippy_api_dir()).empty());
    EXPECT_TRUE(resolve("src", skippy_api_dir()).empty());
    EXPECT_TRUE(resolve("ggml/include/ggml.h", skippy_api_dir(), /*allow_upstream=*/false).empty());
}

TEST(RulesConsistency, IdentifierMatcherIgnoresCommentsAndSuperstrings) {
    const std::string cleaned =
        strip_cpp_comments("// LifecycleGuard in line comment\n/* LifecycleGuard in block */\n"
                           "int MyLifecycleGuard2 = 0;\n");
    EXPECT_FALSE(contains_identifier_token(cleaned, "LifecycleGuard"));
    EXPECT_TRUE(contains_identifier_token(strip_cpp_comments("struct LifecycleGuard {};"),
                                          "LifecycleGuard"));
}

TEST(RulesConsistency, NoSymbolIsBothPatternAndAntiPattern) {
    std::vector<Tag> tags;
    for (const char* doc : {"AGENTS.md", "TYPE-RULES.md"}) {
        const auto more = parse_tags(read_nonempty_doc(skippy_api_dir() / doc), doc);
        tags.insert(tags.end(), more.begin(), more.end());
    }
    EXPECT_FALSE(tags.empty()) << "the docs carry no role tags at all";
    std::unordered_map<std::string, std::string> kind_of;
    for (const auto& tag : tags) {
        const auto existing = kind_of.find(tag.symbol);
        if (existing != kind_of.end() && existing->second != tag.kind) {
            ADD_FAILURE() << tag.symbol << " is tagged " << existing->second << " and " << tag.kind
                          << " (" << tag.file << ":" << tag.line << ")";
            continue;
        }
        kind_of[tag.symbol] = tag.kind;
    }
}

TEST(RulesConsistency, CitedPathsExist) {
    for (const char* doc : {"AGENTS.md", "TYPE-RULES.md", "README.md", "tidy/README.md"}) {
        const fs::path doc_path = skippy_api_dir() / doc;
        for (const auto& cited : parse_paths(read_nonempty_doc(doc_path))) {
            EXPECT_FALSE(resolve(cited, doc_path.parent_path()).empty())
                << doc << " cites a path that does not exist: " << cited;
        }
    }
}

TEST(RulesConsistency, AntiPatternSymbolsAreGoneFromSources) {
    std::vector<Tag> tags;
    for (const char* doc : {"AGENTS.md", "TYPE-RULES.md"}) {
        const auto more = parse_tags(read_nonempty_doc(skippy_api_dir() / doc), doc);
        tags.insert(tags.end(), more.begin(), more.end());
    }
    struct SourceFile {
        fs::path path;
        std::string cleaned;
    };
    std::vector<SourceFile> haystacks;
    const std::vector<fs::path> dirs = {
        skippy_api_dir() / "include",
        skippy_api_dir() / "src",
        skippy_api_dir() / "tools",
        skippy_api_dir().parent_path() / "skippy-api-rs/skippy-sys/cpp",
    };
    for (const fs::path& dir : dirs) {
        if (!fs::is_directory(dir)) continue;
        for (const auto& entry : fs::recursive_directory_iterator(dir)) {
            if (!entry.is_regular_file()) continue;
            const auto ext = entry.path().extension();
            if (ext != ".h" && ext != ".hpp" && ext != ".cpp" && ext != ".c") continue;
            haystacks.push_back(SourceFile{
                .path = entry.path(),
                .cleaned = strip_cpp_comments(read_file(entry.path())),
            });
        }
    }
    for (const auto& tag : tags) {
        if (tag.kind != "anti-pattern") continue;
        const auto leaf = leaf_symbol(tag.symbol);
        for (const auto& source : haystacks) {
            if (contains_identifier_token(source.cleaned, leaf)) {
                ADD_FAILURE() << "anti-pattern symbol " << tag.symbol << " (" << tag.file << ":"
                              << tag.line << ") still exists in " << source.path;
                break;
            }
        }
    }
}

} // namespace
