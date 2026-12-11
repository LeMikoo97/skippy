#pragma once

// Native KV-page, checkpoint, and session state export/import wrappers over
// `skippy/state.h` and `llama.h`.
//
// Ownership:
//   CheckpointImportSpec   borrows caller-owned `skippy_kv_page_desc*` (optional)
//                          and spans for the duration of `import_checkpoint()` only
//   All functions borrow `StagedSession`, `ResidentPrefixSession`, `llama_context*`,
//   descriptors, and byte/record spans for the duration of the call only and retain
//   no pointers.
//
// Threading:
//   Stateless wrappers; callers must serialise concurrent access to any shared
//   `StagedSession`, `ResidentPrefixSession`, or `llama_context*`.

#include "kv_page.h"
#include "llama-state.h"
#include "llama.h"
#include "llama/resident_prefix.h"
#include "llama/staged.h"
#include "session_state.h"
#include "skippy/state.h"
#include "types.h"

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

namespace skippy::llama {

/// Borrowed stage checkpoint parts validated and imported by `import_checkpoint()`.
struct CheckpointImportSpec {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): optional non-owning native C ABI descriptor view
    const skippy_kv_page_desc* page = nullptr;
    std::span<const std::byte> page_payload;
    std::span<const std::byte> recurrent_state;
    std::uint64_t token_count = 0;
    std::span<const Token> tokens;
};

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_state(StagedSession& session, StateRangeSpec range) noexcept;
[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_state(ResidentPrefixSession& session, StateRangeSpec range) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_state(StagedSession& session, StateRangeSpec range,
             std::span<const std::byte> payload) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
import_state(ResidentPrefixSession& session, StateRangeSpec range,
             std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_full_state(StagedSession& session, StateRangeSpec range) noexcept;
[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_full_state(ResidentPrefixSession& session, StateRangeSpec range) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_full_state(StagedSession& session, StateRangeSpec range,
                  std::span<const std::byte> payload) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
import_full_state(ResidentPrefixSession& session, StateRangeSpec range,
                  std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state(StagedSession& session) noexcept;
[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state(ResidentPrefixSession& session) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_recurrent_state(StagedSession& session, std::span<const std::byte> payload) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
import_recurrent_state(ResidentPrefixSession& session, std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<KvPageExport, StateFailure>
export_kv_page(StagedSession& session, const KvPageQuerySpec& query) noexcept;
[[nodiscard]] std::expected<KvPageExport, StateFailure>
export_kv_page(ResidentPrefixSession& session, const KvPageQuerySpec& query) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
export_kv_page_into(StagedSession& session, const KvPageQuerySpec& query,
                    skippy_kv_page_desc& out_desc, std::span<std::byte> output) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_kv_page(StagedSession& session, const skippy_kv_page_desc& desc,
               std::span<const std::byte> payload) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
import_kv_page(ResidentPrefixSession& session, const skippy_kv_page_desc& desc,
               std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_cachegen_kv_page(StagedSession& session, const skippy_kv_page_desc& desc,
                        std::span<const skippy_cachegen_record_v1> records) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
import_cachegen_kv_page(ResidentPrefixSession& session, const skippy_kv_page_desc& desc,
                        std::span<const skippy_cachegen_record_v1> records) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_checkpoint(StagedSession& session, const CheckpointImportSpec& spec) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
import_checkpoint(ResidentPrefixSession& session, const CheckpointImportSpec& spec) noexcept;

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle for external decode lanes
[[nodiscard]] std::expected<std::size_t, StateFailure>
borrowed_state_size(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                    bool full_state) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
borrowed_export_state_into(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                           bool full_state, std::span<std::byte> output) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
borrowed_export_state(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                      bool full_state) noexcept;

[[nodiscard]] std::expected<std::uint32_t, StateFailure>
borrowed_import_state(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                      std::span<const std::byte> payload, bool full_state) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
borrowed_recurrent_state_size(llama_context* ctx, SequenceId seq_id) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
borrowed_export_recurrent_state_into(llama_context* ctx, SequenceId seq_id,
                                     std::span<std::byte> output) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
borrowed_export_recurrent_state(llama_context* ctx, SequenceId seq_id) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_import_recurrent_state(llama_context* ctx, SequenceId seq_id,
                                std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<llama_kv_page_desc, StateFailure>
borrowed_kv_page_layout(llama_context* ctx, SequenceId seq_id,
                        const KvPageQuerySpec& query) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
borrowed_export_kv_page_into(llama_context* ctx, SequenceId seq_id, const KvPageQuerySpec& query,
                             llama_kv_page_desc& out_desc, std::span<std::byte> output) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_import_kv_page(llama_context* ctx, SequenceId seq_id, SessionPosition session_position,
                        const llama_kv_page_desc& desc,
                        std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_import_cachegen_kv_page(llama_context* ctx, SequenceId seq_id,
                                 SessionPosition session_position, const llama_kv_page_desc& desc,
                                 std::span<const llama_cachegen_record_v1> records) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_llama_sequence_state(llama_context* ctx, llama_seq_id seq_id, bool partial_only) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_llama_sequence_state(llama_context* ctx, llama_seq_id seq_id,
                            std::span<const std::byte> payload, bool partial_only) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
