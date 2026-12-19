#include "kv_page.h"

#include "session_state.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <optional>
#include <span>
#include <utility>

namespace skippy {
namespace {

[[nodiscard]] std::expected<void, KvPageError>
validate_composite_invariants(KvTokenRange logical, std::uint64_t total_payload_bytes,
                              const KvPageComponent& base, const KvPageComponent& swa) noexcept {
    if (base.version() != KvPageDescriptor::kSingleVersion ||
        swa.version() != KvPageDescriptor::kSingleVersion) {
        return std::unexpected(KvPageError::InvalidComponentVersion);
    }
    if (base.role() != KvPageComponentRole::Base || swa.role() != KvPageComponentRole::Swa) {
        return std::unexpected(KvPageError::InvalidComponentRole);
    }
    if (base.payload().offset() != 0 || base.token_range() != logical) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    if (swa.token_range().start() < logical.start() || swa.token_range().end() != logical.end()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    if (swa.payload().offset() != base.payload().bytes() ||
        swa.payload().offset() > total_payload_bytes ||
        swa.payload().bytes() != total_payload_bytes - swa.payload().offset()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    return {};
}

[[nodiscard]] bool is_valid_cachegen_kind(CacheGenRecordKind kind) noexcept {
    switch (kind) {
    case CacheGenRecordKind::F16:
    case CacheGenRecordKind::Exact:
    case CacheGenRecordKind::F16Transposed:
    case CacheGenRecordKind::F32:
    case CacheGenRecordKind::F32Transposed:
    case CacheGenRecordKind::Q8_0:
    case CacheGenRecordKind::Q4_0: return true;
    }
    return false;
}

[[nodiscard]] std::expected<void, KvPageError>
validate_envelope_kv_page(const CheckpointEnvelopeSpec& spec) noexcept {
    if (!spec.kv_page.has_value()) {
        return {};
    }
    if (spec.kv_page_payload.empty()) {
        return std::unexpected(KvPageError::EmptyPayload);
    }
    if (spec.kv_page->token_range().end() != spec.token_count) {
        return std::unexpected(KvPageError::CheckpointPositionMismatch);
    }
    if (spec.kv_page->codec() == KvPageCodec::IswaCompositeV1) {
        return spec.kv_page->validate_composite(spec.kv_page_payload.size());
    }
    return spec.kv_page->validate_single(spec.kv_page_payload.size());
}

} // namespace

std::expected<KvPageDescriptor, KvPageError>
KvPageDescriptor::make_single(const KvSinglePageSpec& spec) noexcept {
    const auto layers = KvLayerRange::make(spec.layer_range);
    if (!layers.has_value()) {
        return std::unexpected(layers.error());
    }
    const auto tokens = KvTokenRange::make(spec.token_range);
    if (!tokens.has_value()) {
        return std::unexpected(tokens.error());
    }
    return KvPageDescriptor{State{
        .version = kSingleVersion,
        .codec = KvPageCodec::SingleV1,
        .layer_range = *layers,
        .token_range = *tokens,
        .geometry = spec.geometry,
        .payload_bytes = spec.payload_bytes,
        .component_count = 0U,
        .components = std::nullopt,
    }};
}

std::expected<KvPageDescriptor, KvPageError>
KvPageDescriptor::make_composite(const KvCompositePageSpec& spec) noexcept {
    const auto layers = KvLayerRange::make(spec.layer_range);
    if (!layers.has_value()) {
        return std::unexpected(layers.error());
    }
    const auto tokens = KvTokenRange::make(spec.token_range);
    if (!tokens.has_value()) {
        return std::unexpected(tokens.error());
    }
    const auto& base = spec.components.base;
    const auto& swa = spec.components.swa;
    if (const auto valid = validate_composite_invariants(*tokens, spec.payload_bytes, base, swa);
        !valid.has_value()) {
        return std::unexpected(valid.error());
    }
    return KvPageDescriptor{State{
        .version = kCompositeVersion,
        .codec = KvPageCodec::IswaCompositeV1,
        .layer_range = *layers,
        .token_range = *tokens,
        .payload_bytes = spec.payload_bytes,
        .component_count = 2U,
        .components = std::array<KvPageComponent, 2>{base, swa},
    }};
}

std::expected<KvPageDescriptor, KvPageError>
KvPageDescriptor::make(const KvPageDescriptorSpec& spec) noexcept {
    const auto parsed_codec = parse_kv_page_codec(spec.codec);
    if (!parsed_codec.has_value()) {
        return std::unexpected(parsed_codec.error());
    }
    if (*parsed_codec == KvPageCodec::SingleV1) {
        if (spec.version != kSingleVersion) {
            return std::unexpected(KvPageError::InvalidCodec);
        }
        if (spec.component_count != 0U) {
            return std::unexpected(KvPageError::InvalidComponentLayout);
        }
        return make_single(KvSinglePageSpec{
            .layer_range = spec.layer_range,
            .token_range = spec.token_range,
            .geometry = spec.geometry,
            .payload_bytes = spec.payload_bytes,
        });
    }
    if (spec.version != kCompositeVersion) {
        return std::unexpected(KvPageError::InvalidCodec);
    }
    if (spec.component_count != 2U) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    const auto base = KvPageComponent::make(spec.components[0]);
    if (!base.has_value()) {
        return std::unexpected(base.error());
    }
    const auto swa = KvPageComponent::make(spec.components[1]);
    if (!swa.has_value()) {
        return std::unexpected(swa.error());
    }
    return make_composite(KvCompositePageSpec{
        .layer_range = spec.layer_range,
        .token_range = spec.token_range,
        .payload_bytes = spec.payload_bytes,
        .components = KvCompositeComponents{.base = *base, .swa = *swa},
    });
}

std::expected<void, KvPageError>
KvPageDescriptor::validate_single(std::size_t input_bytes) const noexcept {
    if (codec_ != KvPageCodec::SingleV1) {
        return std::unexpected(KvPageError::InvalidCodec);
    }
    if (version_ != kSingleVersion || component_count_ != 0U || components_.has_value()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    if (payload_bytes_ != static_cast<std::uint64_t>(input_bytes)) {
        return std::unexpected(KvPageError::PayloadSizeMismatch);
    }
    return {};
}

std::expected<void, KvPageError>
KvPageDescriptor::validate_composite(std::size_t input_bytes) const noexcept {
    if (codec_ != KvPageCodec::IswaCompositeV1) {
        return std::unexpected(KvPageError::InvalidCodec);
    }
    if (version_ != kCompositeVersion || component_count_ != 2U || !components_.has_value()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    if (payload_bytes_ != static_cast<std::uint64_t>(input_bytes)) {
        return std::unexpected(KvPageError::PayloadSizeMismatch);
    }
    return validate_composite_invariants(token_range_, payload_bytes_, (*components_)[0],
                                         (*components_)[1]);
}

std::expected<KvPageDescriptor, KvPageError>
KvPageDescriptor::component_page(std::size_t index) const noexcept {
    if (codec_ != KvPageCodec::IswaCompositeV1 || !components_.has_value()) {
        return std::unexpected(KvPageError::InvalidCodec);
    }
    if (index >= components_->size()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    const KvPageComponent& component = (*components_)[index];
    return KvPageDescriptor{State{
        .version = component.version(),
        .codec = KvPageCodec::SingleV1,
        .layer_range = layer_range_,
        .token_range = component.token_range(),
        .geometry = component.geometry(),
        .payload_bytes = component.payload().bytes(),
        .component_count = 0U,
        .components = std::nullopt,
    }};
}

std::expected<void, KvPageError>
validate_cachegen_record(const CacheGenRecordLayout& record) noexcept {
    if (record.abi_version != CacheGenRecordLayout::kAbiVersion) {
        return std::unexpected(KvPageError::InvalidComponentVersion);
    }
    if (!is_valid_cachegen_kind(record.kind)) {
        return std::unexpected(KvPageError::UnsupportedRecordKind);
    }
    if (record.payload.empty()) {
        return std::unexpected(KvPageError::EmptyPayload);
    }
    if (record.range.empty()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    if (record.element_bytes == 0U || record.decoded_bytes == 0U) {
        return std::unexpected(KvPageError::PayloadSizeMismatch);
    }
    return {};
}

std::expected<std::size_t, KvPageError>
split_iswa_records(std::span<const CacheGenRecordLayout> records,
                   std::uint64_t swa_offset) noexcept {
    if (records.empty()) {
        return std::unexpected(KvPageError::EmptyPayload);
    }
    const auto it = std::ranges::find_if(records, [swa_offset](const CacheGenRecordLayout& rec) {
        return rec.output_offset >= swa_offset;
    });
    const auto split = static_cast<std::size_t>(
        std::distance(records.begin(), it)); // bounded by: it in [records.begin(), records.end()]
    if (split == 0U || split == records.size()) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    const bool tail_monotonic =
        std::ranges::all_of(records.subspan(split), [swa_offset](const CacheGenRecordLayout& rec) {
            return rec.output_offset >= swa_offset;
        });
    if (!tail_monotonic) {
        return std::unexpected(KvPageError::InvalidComponentLayout);
    }
    return split;
}

std::expected<CheckpointEnvelope, KvPageError>
CheckpointEnvelope::make(const CheckpointEnvelopeSpec& spec) noexcept {
    const CheckpointPartSelection carried{
        .has_kv_page = spec.kv_page.has_value(),
        .has_recurrent = !spec.recurrent_state.empty(),
    };
    if (spec.needed.empty() || carried != spec.needed) {
        return std::unexpected(KvPageError::CheckpointPartsMismatch);
    }
    if (!spec.kv_page.has_value() && !spec.kv_page_payload.empty()) {
        return std::unexpected(KvPageError::CheckpointPartsMismatch);
    }
    if (spec.session_position != SessionPosition::zero()) {
        return std::unexpected(KvPageError::SessionNotFresh);
    }
    const std::optional<std::int32_t> token_count_i32 =
        skippy::narrow<std::int32_t>(spec.token_count);
    if (!token_count_i32.has_value()) {
        return std::unexpected(KvPageError::TokenRangeOverflow);
    }
    const auto checkpoint_pos = SessionPosition::make(*token_count_i32);
    if (!checkpoint_pos.has_value()) {
        return std::unexpected(KvPageError::TokenRangeOverflow);
    }
    if (const auto page_ok = validate_envelope_kv_page(spec); !page_ok.has_value()) {
        return std::unexpected(page_ok.error());
    }
    if (spec.tokens.has_value() && spec.tokens->size() != spec.token_count) {
        return std::unexpected(KvPageError::TokenCountMismatch);
    }
    return CheckpointEnvelope{State{
        .carried = carried,
        .token_count = *checkpoint_pos,
        .kv_page = spec.kv_page,
        .kv_page_payload = spec.kv_page_payload,
        .recurrent_state = spec.recurrent_state,
        .tokens = spec.tokens,
    }};
}

} // namespace skippy
