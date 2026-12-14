#include "llama/clef.h"

#include "ggml-backend.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"
#include "llama/context_capacity.h"
#include "llama/quiesced_context.h"
#include "range_collect.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {

struct CompiledClefTemplate {
    jinja::program program;
    std::string source;
};

// NOLINTNEXTLINE(skippy-no-raw-pointer): deleter implementation owns the allocated CompiledClefTemplate
void CompiledClefTemplateDeleter::operator()(CompiledClefTemplate* ptr) const noexcept {
    delete ptr;
}

namespace {

using Json = common_json;

[[nodiscard]] std::unexpected<ClefFailure> fail(ClefErrorCode code, std::string detail) {
    return std::unexpected(ClefFailure{.code = code, .detail = std::move(detail)});
}

void ensure_backend_initialized() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_backend_init();
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
    });
}

template <typename Fetch> std::optional<std::string> read_meta_string(Fetch&& fetch) {
    std::array<char, 256> small_buf{};
    const std::int32_t len = fetch(std::span<char>{small_buf});
    const auto needed = skippy::narrow<std::size_t>(len);
    if (!needed) {
        return std::nullopt;
    }
    if (*needed < small_buf.size()) {
        return std::string{small_buf.data(), *needed};
    }
    std::string wide(*needed + 1, '\0');
    const std::int32_t reread = fetch(std::span<char>{wide});
    const auto actual = skippy::narrow<std::size_t>(reread);
    if (!actual) {
        return std::nullopt;
    }
    wide.resize(std::min(*needed, *actual));
    return wide;
}

std::string meta_str(const llama_model& model, const std::string& key) {
    return read_meta_string([&](std::span<char> buf) {
               return llama_model_meta_val_str(&model, key.c_str(), buf.data(), buf.size());
           })
        .value_or("");
}

std::optional<std::string_view> chat_template(const llama_model& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_model_chat_template returns a borrowed C string owned by llama_model
    if (const char* const raw = llama_model_chat_template(&model, "systemone")) {
        return std::string_view{raw};
    }
    return std::nullopt;
}

std::optional<std::reference_wrapper<const llama_vocab>>
model_vocab(const llama_model& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_model_get_vocab returns a borrowed pointer owned by llama_model
    if (const llama_vocab* const raw = llama_model_get_vocab(&model)) {
        return std::cref(*raw);
    }
    return std::nullopt;
}

// Rewrites caller-controlled strings and object keys recursively so caller text
// cannot forge `<<clef:*>>` prompt boundaries. When escaping a key would collide
// with an existing sibling key, keeps the original key rather than dropping it.
Json escape_markers(const Json& val) {
    if (val.is_string()) {
        return Json{clef_escape_marker(val.get<std::string>())};
    }
    if (val.is_array()) {
        Json out = Json::array();
        for (const auto& item : val) {
            out.push_back(escape_markers(item));
        }
        return out;
    }
    if (val.is_object()) {
        Json out = Json::object();
        for (const auto& [key, item] : val.items()) {
            const std::string escaped_key = clef_escape_marker(key);
            const std::string& final_key =
                escaped_key != key && out.contains(escaped_key) ? key : escaped_key;
            out[final_key] = escape_markers(item);
        }
        return out;
    }
    return val;
}

// Canonicalises JSON object key order recursively so template inputs are
// deterministic regardless of caller map iteration order.
Json sort_keys(const Json& val) {
    if (val.is_array()) {
        Json out = Json::array();
        for (const auto& item : val) {
            out.push_back(sort_keys(item));
        }
        return out;
    }
    if (val.is_object()) {
        std::map<std::string, Json> sorted;
        for (const auto& [key, item] : val.items()) {
            sorted.emplace(key, sort_keys(item));
        }
        Json out = Json::object();
        for (const auto& [key, item] : sorted) {
            out[key] = item;
        }
        return out;
    }
    return val;
}

struct PreparedTemplateInputs {
    Json template_inputs;
    std::vector<ClefOrder> question_orders;
    std::size_t expected_options = 0;
};

std::expected<PreparedTemplateInputs, ClefFailure>
prepare_template_inputs(std::string_view request_json) {
    Json body;
    try {
        body = Json::parse(std::string{request_json});
    } catch (const common_json_error& error) {
        return fail(ClefErrorCode::InvalidArgument,
                    std::string("invalid clef request JSON: ") + error.what());
    }

    if (!body.is_object() || !body.contains("state") || !body.contains("questions") ||
        !body.at("questions").is_array() || body.at("questions").empty()) {
        return fail(ClefErrorCode::InvalidArgument,
                    R"(clef request needs "state" and a non-empty "questions" array)");
    }

    PreparedTemplateInputs prepared;
    Json inp_questions = Json::array();

    try {
        for (const auto& question_json : body.at("questions")) {
            if (!question_json.is_object() || !question_json.contains("id") ||
                !question_json.contains("type") || !question_json.at("type").is_string() ||
                !question_json.contains("instructions") || !question_json.contains("options") ||
                !question_json.at("options").is_array() || question_json.at("options").empty()) {
                return fail(ClefErrorCode::InvalidArgument,
                            "clef question needs id, type, instructions and non-empty options");
            }
            const auto type_name = question_json.at("type").get<std::string>();
            const auto parsed_order = clef_parse_question_order(type_name);
            if (!parsed_order) {
                return std::unexpected(parsed_order.error());
            }
            prepared.question_orders.push_back(*parsed_order);

            Json options = Json::array();
            for (const auto& option_json : question_json.at("options")) {
                if (!option_json.is_object() || !option_json.contains("key")) {
                    return fail(ClefErrorCode::InvalidArgument, "clef option needs a key");
                }
                Json option = Json::object();
                option["key"] = option_json.at("key");
                option["description"] =
                    option_json.contains("description") ? option_json.at("description") : Json{};
                options.push_back(option);
                ++prepared.expected_options;
            }

            Json question = Json::object();
            question["id"] = question_json.at("id");
            question["type"] = type_name;
            question["instructions"] = question_json.at("instructions");
            question["options"] = options;
            inp_questions.push_back(question);
        }
    } catch (const common_json_error& error) {
        return fail(ClefErrorCode::InvalidArgument,
                    std::string("invalid clef request JSON: ") + error.what());
    }

    // The template is given raw JSON values with sorted keys; the marker is
    // escaped from every string and key.
    Json inp = Json::object();
    inp["state"] = body.at("state");
    inp["questions"] = std::move(inp_questions);
    inp = escape_markers(sort_keys(inp));
    inp["images"] = Json::array();
    inp["sep"] = std::string{kClefSep};
    inp["mark_question"] = std::string{kClefMarkQuestion};
    inp["mark_option"] = std::string{kClefMarkOption};
    prepared.template_inputs = std::move(inp);
    return prepared;
}

std::expected<std::string, ClefFailure> render_prompt(const CompiledClefTemplate& compiled,
                                                      const Json& template_inputs) {
    try {
        jinja::context ctx(compiled.source);
        jinja::global_from_json(ctx, template_inputs, false);
        jinja::runtime runtime(ctx);
        const jinja::value results = runtime.execute(compiled.program);
        return jinja::runtime::gather_string_parts(results)->as_string().str();
    } catch (const std::exception& error) {
        return fail(ClefErrorCode::RuntimeError,
                    std::string("clef template execution failed: ") + error.what());
    }
}

std::expected<std::vector<Token>, ClefFailure> tokenize_piece(const llama_vocab& vocab,
                                                              const std::string& text) {
    if (text.empty()) {
        return std::vector<Token>{};
    }
    const auto text_len = skippy::narrow<std::int32_t>(text.size());
    if (!text_len) {
        return fail(ClefErrorCode::InvalidArgument, "clef piece exceeds int32 length");
    }
    std::vector<llama_token> native_tokens(text.size() + 2);
    const auto initial_capacity = skippy::narrow<std::int32_t>(native_tokens.size());
    if (!initial_capacity) {
        return fail(ClefErrorCode::InvalidArgument, "clef token capacity exceeds int32 limit");
    }
    std::int32_t count = llama_tokenize(&vocab, text.c_str(), *text_len, native_tokens.data(),
                                        *initial_capacity, /*add_special=*/false,
                                        /*parse_special=*/true);
    if (count == std::numeric_limits<std::int32_t>::min()) {
        return fail(ClefErrorCode::RuntimeError, "clef piece overflowed token count");
    }
    if (count < 0) {
        const auto needed = skippy::narrow<std::size_t>(-static_cast<std::int64_t>(count));
        const auto retry_capacity = skippy::narrow<std::int32_t>(needed.value_or(0));
        if (!needed || !retry_capacity) {
            return fail(ClefErrorCode::RuntimeError, "clef token count exceeds buffer limit");
        }
        native_tokens.resize(*needed);
        count = llama_tokenize(&vocab, text.c_str(), *text_len, native_tokens.data(),
                               *retry_capacity, /*add_special=*/false, /*parse_special=*/true);
    }
    const auto token_count = skippy::narrow<std::size_t>(count);
    if (!token_count) {
        return fail(ClefErrorCode::RuntimeError, "failed to tokenize clef piece");
    }
    native_tokens.resize(*token_count);
    return skippy::to_vector(native_tokens |
                             std::views::transform([](llama_token id) { return Token{id}; }));
}

std::expected<float, ClefFailure> read_option_score(llama_context& context,
                                                    std::size_t option_index) {
    const auto ith = skippy::narrow<std::int32_t>(option_index);
    if (!ith) {
        return fail(ClefErrorCode::RuntimeError, "clef option index overflowed int32");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_get_embeddings_ith returns a float buffer owned by llama_context
    const float* const embd = llama_get_embeddings_ith(&context, *ith);
    if (embd == nullptr) {
        return fail(ClefErrorCode::RuntimeError,
                    "clef head returned no score for option " + std::to_string(option_index));
    }
    if (std::isnan(embd[0])) {
        return fail(ClefErrorCode::RuntimeError,
                    "clef head could not use the decision order of the prompt");
    }
    return embd[0];
}

} // namespace

ClefModel::ClefModel(llama_model_ptr model, llama_context_ptr context,
                     std::reference_wrapper<const llama_vocab> vocab,
                     CompiledClefTemplatePtr compiled_template, ClefModelInfo info) noexcept
    : model_(std::move(model)), context_(std::move(context)), vocab_(vocab),
      compiled_template_(std::move(compiled_template)), info_(std::move(info)) {}

ClefModel::ClefModel(ClefModel&&) noexcept = default;
ClefModel& ClefModel::operator=(ClefModel&&) noexcept = default;
ClefModel::~ClefModel() = default;

std::expected<ClefModel, ClefFailure> ClefModel::open(std::string_view model_path,
                                                      ClefOpenOptions options) {
    if (model_path.empty() || options.context_tokens == 0) {
        return fail(ClefErrorCode::InvalidArgument,
                    "model_path and a positive context_tokens are required");
    }
    if (!skippy::narrow<std::int32_t>(options.context_tokens)) {
        return fail(ClefErrorCode::InvalidArgument, "context_tokens exceeds llama int32 limit");
    }

    ensure_backend_initialized();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = options.gpu_layers < 0 ? 999 : options.gpu_layers;
    const std::string path_str{model_path};
    llama_model_ptr model{llama_model_load_from_file(path_str.c_str(), mparams)};
    if (!model) {
        return fail(ClefErrorCode::ModelError, "failed to load clef model");
    }

    const std::string arch = meta_str(*model, "general.architecture");
    const std::string prefix = arch + ".decision.";
    std::string decision_type = meta_str(*model, prefix + "type");
    if (decision_type != "clef") {
        return fail(ClefErrorCode::ModelError,
                    "model is not a clef decision model (decision type '" + decision_type + "')");
    }

    std::vector<ClefMetadataEntry> decision_metadata;
    const std::int32_t meta_count = llama_model_meta_count(model.get());
    for (const std::int32_t index : std::views::iota(std::int32_t{0}, meta_count)) {
        const auto key = read_meta_string([&](std::span<char> buf) {
            return llama_model_meta_key_by_index(model.get(), index, buf.data(), buf.size());
        });
        if (!key.has_value() || !key->starts_with(prefix)) {
            continue;
        }
        const auto value = read_meta_string([&](std::span<char> buf) {
            return llama_model_meta_val_str_by_index(model.get(), index, buf.data(), buf.size());
        });
        if (!value.has_value()) {
            continue;
        }
        decision_metadata.push_back(ClefMetadataEntry{
            .key = key->substr(prefix.size()),
            .value = *value,
        });
    }

    const auto tmpl_src = chat_template(*model);
    if (!tmpl_src) {
        return fail(ClefErrorCode::ModelError, R"(decision model has no "systemone" template)");
    }

    CompiledClefTemplatePtr compiled_template;
    try {
        jinja::lexer lexer;
        const auto lexer_res = lexer.tokenize(std::string{*tmpl_src});
        auto program = jinja::parse_from_tokens(lexer_res);
        compiled_template = CompiledClefTemplatePtr{
            new CompiledClefTemplate{
                .program = std::move(program),
                .source = lexer_res.source,
            },
        };
    } catch (const std::exception& error) {
        return fail(ClefErrorCode::ModelError,
                    std::string("failed to compile clef template: ") + error.what());
    }

    const auto vocab = model_vocab(*model);
    if (!vocab) {
        return fail(ClefErrorCode::ModelError, "clef model has no vocabulary");
    }

    // The head reads the whole prompt in one micro-batch from the embeddings output.
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = options.context_tokens;
    cparams.n_batch = options.context_tokens;
    cparams.n_ubatch = options.context_tokens;
    cparams.n_seq_max = 1;
    const std::int32_t threads = std::max<std::int32_t>(1, options.threads);
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cparams.n_outputs_max = options.context_tokens;
    cparams.n_outputs_max_per_seq = 1;

    llama_context_ptr context{llama_init_from_model(model.get(), cparams)};
    if (!context) {
        return fail(ClefErrorCode::RuntimeError, "failed to create clef context");
    }

    ClefModelInfo info{
        .context_tokens = ContextCapacity{*context}.tokens().value,
        .embedding_size =
            skippy::narrow<std::uint32_t>(llama_model_n_embd(model.get())).value_or(0),
        .layer_count = skippy::narrow<std::uint32_t>(llama_model_n_layer(model.get())).value_or(0),
        .vocab_size =
            skippy::narrow<std::uint32_t>(llama_vocab_n_tokens(&vocab->get())).value_or(0),
        .parameter_count = llama_model_n_params(model.get()),
        .model_bytes = llama_model_size(model.get()),
        .decision_type = std::move(decision_type),
        .decision_metadata = std::move(decision_metadata),
    };

    return ClefModel{
        std::move(model), std::move(context), *vocab, std::move(compiled_template), std::move(info),
    };
}

std::expected<ClefPlan, ClefFailure> ClefModel::plan(std::string_view request_json) const {
    if (!compiled_template_) {
        return fail(ClefErrorCode::RuntimeError, "clef model has been moved from");
    }

    auto prepared = prepare_template_inputs(request_json);
    if (!prepared) {
        return std::unexpected(std::move(prepared.error()));
    }

    auto rendered = render_prompt(*compiled_template_, prepared->template_inputs);
    if (!rendered) {
        return std::unexpected(std::move(rendered.error()));
    }

    auto pieces = clef_split_rendered_prompt(*rendered, prepared->question_orders,
                                             prepared->expected_options);
    if (!pieces) {
        return std::unexpected(std::move(pieces.error()));
    }

    ClefPlan plan;
    plan.option_count = prepared->expected_options;
    for (const ClefPiece& piece : *pieces) {
        auto piece_tokens = tokenize_piece(vocab_.get(), piece.text);
        if (!piece_tokens) {
            return std::unexpected(std::move(piece_tokens.error()));
        }
        if (piece.order != ClefOrder::None && piece_tokens->empty()) {
            return fail(ClefErrorCode::InvalidArgument,
                        "the instructions and the options of a question must not be empty");
        }
        plan.tokens.insert(plan.tokens.end(), piece_tokens->begin(), piece_tokens->end());
        plan.orders.resize(plan.tokens.size(), piece.order);
    }

    return plan;
}

std::expected<std::vector<float>, ClefFailure> ClefModel::read(std::string_view request_json) & {
    if (!context_) {
        return fail(ClefErrorCode::RuntimeError, "clef model has been moved from");
    }

    auto planned = plan(request_json);
    if (!planned) {
        return std::unexpected(std::move(planned.error()));
    }

    if (planned->tokens.size() > info_.context_tokens) {
        return fail(ClefErrorCode::ContextOverflow,
                    "clef prompt of " + std::to_string(planned->tokens.size()) +
                        " tokens exceeds the context of " + std::to_string(info_.context_tokens));
    }

    if (context_ != nullptr) {
        quiesced_memory_clear(quiesce(*context_), true);
    }

    llama_batch_ext_ptr batch{llama_batch_ext_init(context_.get())};
    if (!batch) {
        return fail(ClefErrorCode::RuntimeError, "failed to allocate clef batch");
    }

    for (const std::size_t index : std::views::iota(std::size_t{0}, planned->tokens.size())) {
        const std::int32_t batch_idx =
            llama_batch_ext_add_token(batch.get(), 0, std::to_underlying(planned->tokens[index]));
        const auto pos = skippy::narrow<llama_pos>(index);
        if (batch_idx < 0 || !pos || !llama_batch_ext_set_pos(batch.get(), batch_idx, &*pos) ||
            !llama_batch_ext_set_output_embd(batch.get(), batch_idx, true) ||
            !llama_batch_ext_set_decision_order(
                batch.get(), batch_idx,
                static_cast<llama_decision_order>(planned->orders[index]))) {
            return fail(ClefErrorCode::RuntimeError, "failed to build the clef batch");
        }
    }

    if (llama_process(context_.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return fail(ClefErrorCode::RuntimeError, "clef decode failed");
    }
    llama_synchronize(context_.get());

    // The head writes the option scores into the first `option_count` rows of
    // the context's embeddings output.
    std::vector<float> scores;
    scores.reserve(planned->option_count);
    for (const std::size_t index : std::views::iota(std::size_t{0}, planned->option_count)) {
        auto score = read_option_score(*context_, index);
        if (!score) {
            return std::unexpected(std::move(score.error()));
        }
        scores.push_back(*score);
    }

    return scores;
}

} // namespace skippy::llama
