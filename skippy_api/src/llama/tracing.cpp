#include "llama/tracing.h"

#include "ggml-backend.h"
#include "llama.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>

namespace skippy::llama {
namespace {

// NOLINTBEGIN(skippy-no-raw-pointer): ggml_log_callback C ABI requires C string and opaque user_data
void silent_log_callback(enum ggml_log_level /*level*/, const char* /*text*/,
                         void* /*user_data*/) noexcept {}
// NOLINTEND(skippy-no-raw-pointer)

void load_backends_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_log_callback previous_callback = nullptr;
        // NOLINTNEXTLINE(skippy-no-raw-pointer): ggml's opaque log context, handed back unread
        void* previous_user_data = nullptr;
        llama_log_get(&previous_callback, &previous_user_data);

        llama_log_set(silent_log_callback, nullptr);
        llama_backend_init();
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
        llama_log_set(previous_callback, previous_user_data);
    });
}

// NOLINTBEGIN(skippy-no-raw-pointer): ggml C ABI helpers take/return opaque handles and static C strings
[[nodiscard]] std::string_view c_str_view(const char* text) noexcept {
    return text != nullptr ? std::string_view{text} : std::string_view{};
}

template <typename Fn>
[[nodiscard]] Fn backend_proc(ggml_backend_reg_t reg, const char* name) noexcept {
    return reinterpret_cast<Fn>(ggml_backend_reg_get_proc_address(reg, name));
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] constexpr std::string_view
buffer_usage_name(enum ggml_backend_buffer_usage usage) noexcept {
    switch (usage) {
    case GGML_BACKEND_BUFFER_USAGE_WEIGHTS: return "weights";
    case GGML_BACKEND_BUFFER_USAGE_COMPUTE: return "compute";
    case GGML_BACKEND_BUFFER_USAGE_ANY: return "any";
    }
    return "other";
}

[[nodiscard]] constexpr std::string_view
buffer_event_name(enum ggml_backend_buffer_event_kind kind) noexcept {
    switch (kind) {
    case GGML_BACKEND_BUFFER_EVENT_ALLOC: return "ggml.buffer_alloc";
    case GGML_BACKEND_BUFFER_EVENT_USAGE: return "ggml.buffer_usage";
    case GGML_BACKEND_BUFFER_EVENT_FREE: return "ggml.buffer_free";
    }
    return "ggml.buffer";
}

[[nodiscard]] constexpr GpuOpClass to_gpu_op_class(std::int32_t op_class) noexcept {
    switch (op_class) {
    case GGML_BACKEND_OP_CLASS_OTHER: return GpuOpClass::Other;
    case GGML_BACKEND_OP_CLASS_ATTENTION: return GpuOpClass::Attention;
    case GGML_BACKEND_OP_CLASS_MATMUL: return GpuOpClass::Matmul;
    case GGML_BACKEND_OP_CLASS_RECURRENT: return GpuOpClass::Recurrent;
    case GGML_BACKEND_OP_CLASS_KV_WRITE: return GpuOpClass::KvWrite;
    default: return GpuOpClass::Mixed;
    }
}

} // namespace

class BackendTracingHost::CallbackGuard {
public:
    explicit CallbackGuard(std::atomic<std::uint64_t>& counter) noexcept : counter_(counter) {
        counter_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~CallbackGuard() { counter_.fetch_sub(1, std::memory_order_release); }

    CallbackGuard(const CallbackGuard&) = delete;
    CallbackGuard& operator=(const CallbackGuard&) = delete;
    CallbackGuard(CallbackGuard&&) = delete;
    CallbackGuard& operator=(CallbackGuard&&) = delete;

private:
    std::atomic<std::uint64_t>& counter_;
};

BackendTracingHost::~BackendTracingHost() { disable(); }

TracingStatus BackendTracingHost::enable() noexcept {
    if (enabled_.load(std::memory_order_acquire)) return TracingStatus::Ok;

    load_backends_once();

    span_install_unix_ns_.store(unix_now_ns(), std::memory_order_release);
    enabled_.store(true, std::memory_order_release);

    std::size_t slot_index = 0;
    std::size_t timing_count = 0;
    const TraceTag current_tag = current_thread_trace_tag();

    const std::size_t reg_count = ggml_backend_reg_count();
    for (const std::size_t idx : std::views::iota(std::size_t{0}, reg_count)) {
        if (slot_index >= backend_slots_.size()) break;
        const ggml_backend_reg_t reg = ggml_backend_reg_get(idx);
        if (reg == nullptr) continue;

        const auto set_tag = backend_proc<ggml_backend_set_command_timing_tag_t>(
            reg, "ggml_backend_set_command_timing_tag");
        const auto set_span_cb = backend_proc<ggml_backend_set_trace_span_callback_t>(
            reg, "ggml_backend_set_trace_span_callback");
        const auto set_timing_cb = backend_proc<ggml_backend_set_command_timing_callback_t>(
            reg, "ggml_backend_set_command_timing_callback");

        if (set_tag == nullptr && set_span_cb == nullptr && set_timing_cb == nullptr) continue;

        BackendSlot& slot = backend_slots_[slot_index];
        slot.host.store(this, std::memory_order_release);
        slot.backend_name = SpanText::from_bytes(c_str_view(ggml_backend_reg_name(reg)));
        slot.set_tag.store(set_tag, std::memory_order_release);
        slot.set_span_cb.store(set_span_cb, std::memory_order_release);
        slot.set_timing_cb.store(set_timing_cb, std::memory_order_release);

        if (set_tag != nullptr && !current_tag.is_none()) {
            set_tag(current_tag.raw());
        }
        if (set_span_cb != nullptr) {
            set_span_cb(forward_backend_span, this);
        }
        if (set_timing_cb != nullptr) {
            set_timing_cb(forward_command_timing, &slot);
            ++timing_count;
        }
        ++slot_index;
    }

    timing_backend_count_.store(timing_count, std::memory_order_release);
    if (!current_tag.is_none()) {
        llama_set_trace_tag(current_tag.raw());
    }
    llama_set_trace_span_callback(forward_llama_span, this);
    ggml_backend_set_buffer_event_callback(forward_buffer_event, this);
    return TracingStatus::Ok;
}

void BackendTracingHost::disable() noexcept {
    if (!enabled_.exchange(false, std::memory_order_acq_rel)) return;

    llama_set_trace_span_callback(nullptr, nullptr);
    ggml_backend_set_buffer_event_callback(nullptr, nullptr);
    for (BackendSlot& slot : backend_slots_) {
        if (const auto set_span_cb = slot.set_span_cb.exchange(nullptr, std::memory_order_acq_rel);
            set_span_cb != nullptr) {
            set_span_cb(nullptr, nullptr);
        }
        if (const auto set_timing_cb =
                slot.set_timing_cb.exchange(nullptr, std::memory_order_acq_rel);
            set_timing_cb != nullptr) {
            set_timing_cb(nullptr, nullptr);
        }
        slot.set_tag.store(nullptr, std::memory_order_release);
        slot.host.store(nullptr, std::memory_order_release);
    }
    timing_backend_count_.store(0, std::memory_order_release);

    // NOLINTNEXTLINE(skippy-no-raw-loops): spin-wait for in-flight lock-free callback completion
    while (active_callbacks_.load(std::memory_order_acquire) != 0) {
        std::this_thread::yield();
    }
}

void BackendTracingHost::set_trace_tag(TraceTag tag) const noexcept {
    swap_thread_trace_tag(tag);
    llama_set_trace_tag(tag.raw());
    for (const BackendSlot& slot : backend_slots_) {
        const auto set_tag = slot.set_tag.load(std::memory_order_acquire);
        if (set_tag != nullptr) {
            set_tag(tag.raw());
        }
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): ggml and llama C ABI callback trampolines
void BackendTracingHost::forward_llama_span(const llama_trace_span* span,
                                            void* user_data) noexcept {
    if (span == nullptr || span->name == nullptr || user_data == nullptr) return;
    auto* const host = static_cast<BackendTracingHost*>(user_data);
    CallbackGuard guard{host->active_callbacks_};
    if (!host->enabled_.load(std::memory_order_acquire)) return;
    host->on_llama_span(*span);
}

void BackendTracingHost::forward_backend_span(const ggml_backend_trace_span* span,
                                              void* user_data) noexcept {
    if (span == nullptr || span->name == nullptr || user_data == nullptr) return;
    auto* const host = static_cast<BackendTracingHost*>(user_data);
    CallbackGuard guard{host->active_callbacks_};
    if (!host->enabled_.load(std::memory_order_acquire)) return;
    host->on_backend_span(*span);
}

void BackendTracingHost::forward_buffer_event(const ggml_backend_buffer_event* event,
                                              void* user_data) noexcept {
    if (event == nullptr || user_data == nullptr) return;
    auto* const host = static_cast<BackendTracingHost*>(user_data);
    CallbackGuard guard{host->active_callbacks_};
    if (!host->enabled_.load(std::memory_order_acquire)) return;
    host->on_buffer_event(*event);
}

void BackendTracingHost::forward_command_timing(const ggml_backend_command_timing* timing,
                                                void* user_data) noexcept {
    if (timing == nullptr || user_data == nullptr) return;
    const auto* const slot = static_cast<const BackendSlot*>(user_data);
    BackendTracingHost* const host = slot->host.load(std::memory_order_acquire);
    if (host == nullptr) return;
    CallbackGuard guard{host->active_callbacks_};
    if (!host->enabled_.load(std::memory_order_acquire)) return;
    host->on_command_timing(*timing, slot->backend_name);
}
// NOLINTEND(skippy-no-raw-pointer)

void BackendTracingHost::on_llama_span(const llama_trace_span& span) noexcept {
    if (span.abi_version != LLAMA_TRACE_SPAN_ABI_VERSION ||
        span.struct_size < sizeof(llama_trace_span)) {
        return;
    }
    const auto id = SpanId::parse(span.id);
    if (!id.has_value()) return;

    collector_.record_span(NativeSpanRecord{
        .abi_version = kNativeSpanAbiVersion,
        .id = *id,
        .parent = span.parent,
        .name = SpanText::from_bytes(c_str_view(span.name)),
        .detail = SpanText::from_bytes(c_str_view(span.detail)),
        .timestamps = {.start_unix_ns = span.start_unix_ns, .end_unix_ns = span.end_unix_ns},
        .value_name = SpanText::from_bytes(c_str_view(span.value_name)),
        .value = span.value,
    });
}

void BackendTracingHost::on_backend_span(const ggml_backend_trace_span& span) noexcept {
    const std::uint64_t llama_span = llama_trace_current_span_id();
    const std::uint64_t active_span = llama_span != 0 ? llama_span : current_thread_span_raw();
    std::uint64_t parent = 0;
    if (active_span != 0) {
        parent = active_span;
    } else if (span.tag != 0) {
        parent = span.tag;
    } else if (span.start_unix_ns >= span_install_unix_ns_.load(std::memory_order_acquire)) {
        parent = current_thread_trace_tag().raw();
    }

    collector_.record_span(NativeSpanRecord{
        .abi_version = kNativeSpanAbiVersion,
        .id = collector_.next_span_id(),
        .parent = parent,
        .name = SpanText::from_bytes(c_str_view(span.name)),
        .detail = SpanText::from_bytes(c_str_view(span.detail)),
        .timestamps = {.start_unix_ns = span.start_unix_ns, .end_unix_ns = span.end_unix_ns},
        .value_name = SpanText::from_bytes(c_str_view(span.value_name)),
        .value = span.value,
    });
}

void BackendTracingHost::on_buffer_event(const ggml_backend_buffer_event& event) noexcept {
    std::array<char, 96> detail_buf{};
    std::size_t pos = 0;
    const auto append = [&](std::string_view text) noexcept {
        if (pos >= detail_buf.size() || text.empty()) return;
        const std::size_t take = std::min(text.size(), detail_buf.size() - pos);
        const std::span<char> dst = std::span<char>{detail_buf}.subspan(pos, take);
        std::copy_n(text.begin(), take, dst.begin());
        pos += take;
    };

    const std::string_view buft =
        event.buft_name != nullptr ? std::string_view{event.buft_name} : std::string_view{"?"};
    append(buft);
    append(" ");
    append(buffer_usage_name(event.usage));
    append(" 0x");

    std::array<char, 20> hex_buf{};
    const auto hex = std::to_chars(hex_buf.data(), hex_buf.data() + hex_buf.size(),
                                   std::bit_cast<std::uintptr_t>(event.buffer), 16);
    if (hex.ec == std::errc{}) {
        const std::size_t hex_len =
            skippy::narrow<std::size_t>(hex.ptr - hex_buf.data()).value_or(0);
        append(std::string_view{hex_buf.data(), std::min(hex_len, hex_buf.size())});
    }

    const std::int64_t now = unix_now_ns();
    const std::int64_t bytes =
        skippy::narrow<std::int64_t>(event.size).value_or(std::numeric_limits<std::int64_t>::max());
    const std::uint64_t llama_span = llama_trace_current_span_id();
    const std::uint64_t parent = llama_span != 0 ? llama_span : current_trace_parent();

    collector_.record_span(NativeSpanRecord{
        .abi_version = kNativeSpanAbiVersion,
        .id = collector_.next_span_id(),
        .parent = parent,
        .name = SpanText::from_bytes(buffer_event_name(event.kind)),
        .detail = SpanText::from_bytes(std::string_view{detail_buf.data(), pos}),
        .timestamps = {.start_unix_ns = now, .end_unix_ns = now},
        .value_name = SpanText::from_bytes("bytes"),
        .value = bytes,
    });
}

void BackendTracingHost::on_command_timing(const ggml_backend_command_timing& timing,
                                           SpanText backend_name) noexcept {
    collector_.record_gpu_timing(GpuCommandTimingRecord{
        .abi_version = kGpuCommandTimingAbiVersion,
        .tag = TraceTag::make(timing.tag).value_or(TraceTag::none()),
        .backend_name = backend_name,
        .context_id = timing.context_id,
        .compute_index = timing.compute_index,
        .command_index = timing.command_index,
        .command_count = timing.command_count,
        .node_count = timing.node_count,
        .status = timing.status,
        .timestamps =
            {
                .encode_start_unix_ns = timing.encode_start_unix_ns,
                .encode_end_unix_ns = timing.encode_end_unix_ns,
                .execute_start_unix_ns = timing.execute_start_unix_ns,
                .execute_end_unix_ns = timing.execute_end_unix_ns,
            },
        .op_class = to_gpu_op_class(timing.op_class),
        .layer = timing.layer,
        .split_by_class = timing.split_by_class != 0,
        .attention_kv_cells = timing.attention_kv_cells,
        .attention_queries = timing.attention_queries,
        .attention_row_list_nodes = timing.attention_row_list_nodes,
        .attention_flash_nodes = timing.attention_flash_nodes,
        .attention_nodes = timing.class_nodes[GGML_BACKEND_OP_CLASS_ATTENTION],
        .matmul_nodes = timing.class_nodes[GGML_BACKEND_OP_CLASS_MATMUL],
        .recurrent_nodes = timing.class_nodes[GGML_BACKEND_OP_CLASS_RECURRENT],
        .kv_write_nodes = timing.class_nodes[GGML_BACKEND_OP_CLASS_KV_WRITE],
        .other_nodes = timing.class_nodes[GGML_BACKEND_OP_CLASS_OTHER],
        .attention_bytes = timing.class_bytes[GGML_BACKEND_OP_CLASS_ATTENTION],
        .matmul_bytes = timing.class_bytes[GGML_BACKEND_OP_CLASS_MATMUL],
        .recurrent_bytes = timing.class_bytes[GGML_BACKEND_OP_CLASS_RECURRENT],
        .kv_write_bytes = timing.class_bytes[GGML_BACKEND_OP_CLASS_KV_WRITE],
        .other_bytes = timing.class_bytes[GGML_BACKEND_OP_CLASS_OTHER],
        .recurrent_states = timing.recurrent_states,
        .recurrent_states_carried = timing.recurrent_states_carried,
    });
}

} // namespace skippy::llama
