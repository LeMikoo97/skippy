//! Validated W3C Trace Context types (`traceparent` and `tracestate`).

use std::{fmt, num::NonZeroU64, str::FromStr};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Maximum byte length accepted for a W3C `tracestate` header.
pub const MAX_TRACESTATE_BYTES: usize = 512;

/// Errors returned when parsing or constructing W3C trace identifiers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TraceContextError {
    AllZeroTraceId,
    AllZeroSpanId,
    MalformedTraceparent,
    UnsupportedVersion,
    TraceStateTooLong,
    InvalidTraceState,
}

impl fmt::Display for TraceContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllZeroTraceId => f.write_str("trace_id must be non-zero"),
            Self::AllZeroSpanId => f.write_str("span_id must be non-zero"),
            Self::MalformedTraceparent => f.write_str("malformed W3C traceparent header"),
            Self::UnsupportedVersion => f.write_str("unsupported W3C traceparent version"),
            Self::TraceStateTooLong => f.write_str("tracestate exceeds 512 bytes"),
            Self::InvalidTraceState => f.write_str("tracestate contains invalid characters"),
        }
    }
}

impl std::error::Error for TraceContextError {}

/// Non-zero 128-bit W3C trace identifier.
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "[u8; 16]", into = "[u8; 16]")]
pub struct TraceId([u8; 16]);

impl TraceId {
    /// Generate a fresh random non-zero 128-bit trace identifier.
    pub fn new_random() -> Self {
        loop {
            let bytes = *Uuid::new_v4().as_bytes();
            if bytes != [0_u8; 16] {
                return Self(bytes);
            }
        }
    }

    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        encode_lower_hex(&self.0)
    }
}

impl TryFrom<[u8; 16]> for TraceId {
    type Error = TraceContextError;

    fn try_from(bytes: [u8; 16]) -> Result<Self, Self::Error> {
        if bytes == [0_u8; 16] {
            return Err(TraceContextError::AllZeroTraceId);
        }
        Ok(Self(bytes))
    }
}

impl From<TraceId> for [u8; 16] {
    fn from(id: TraceId) -> Self {
        id.0
    }
}

impl fmt::Display for TraceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for TraceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TraceId({})", self.to_hex())
    }
}

impl FromStr for TraceId {
    type Err = TraceContextError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut out = [0_u8; 16];
        decode_lower_hex(s, &mut out).map_err(|()| TraceContextError::MalformedTraceparent)?;
        Self::try_from(out)
    }
}

/// Non-zero 64-bit W3C span identifier.
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "[u8; 8]", into = "[u8; 8]")]
pub struct SpanId([u8; 8]);

impl SpanId {
    /// Generate a fresh random non-zero 64-bit span identifier.
    pub fn new_random() -> Self {
        loop {
            // Skip the UUID version and variant bits in bytes 6 and 8.
            let uuid = Uuid::new_v4().into_bytes();
            let mut bytes = [0; 8];
            bytes[..6].copy_from_slice(&uuid[..6]);
            bytes[6..].copy_from_slice(&uuid[9..11]);
            if bytes != [0_u8; 8] {
                return Self(bytes);
            }
        }
    }

    pub const fn from_nonzero_u64(value: NonZeroU64) -> Self {
        Self(value.get().to_be_bytes())
    }

    pub const fn to_nonzero_u64(&self) -> NonZeroU64 {
        NonZeroU64::new(u64::from_be_bytes(self.0)).expect("SpanId invariant guarantees non-zero")
    }

    pub const fn as_bytes(&self) -> &[u8; 8] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        encode_lower_hex(&self.0)
    }
}

impl TryFrom<[u8; 8]> for SpanId {
    type Error = TraceContextError;

    fn try_from(bytes: [u8; 8]) -> Result<Self, Self::Error> {
        if bytes == [0_u8; 8] {
            return Err(TraceContextError::AllZeroSpanId);
        }
        Ok(Self(bytes))
    }
}

impl From<SpanId> for [u8; 8] {
    fn from(id: SpanId) -> Self {
        id.0
    }
}

impl fmt::Display for SpanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for SpanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpanId({})", self.to_hex())
    }
}

impl FromStr for SpanId {
    type Err = TraceContextError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut out = [0_u8; 8];
        decode_lower_hex(s, &mut out).map_err(|()| TraceContextError::MalformedTraceparent)?;
        Self::try_from(out)
    }
}

/// W3C trace flags byte.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TraceFlags(u8);

impl TraceFlags {
    pub const NONE: Self = Self(0x00);
    pub const SAMPLED: Self = Self(0x01);

    pub const fn from_u8(raw: u8) -> Self {
        Self(raw)
    }

    pub const fn as_u8(self) -> u8 {
        self.0
    }

    pub const fn is_sampled(self) -> bool {
        (self.0 & Self::SAMPLED.0) != 0
    }

    pub const fn with_sampled(self, sampled: bool) -> Self {
        if sampled {
            Self(self.0 | Self::SAMPLED.0)
        } else {
            Self(self.0 & !Self::SAMPLED.0)
        }
    }
}

/// Bounded W3C `tracestate` header value (at most 512 printable ASCII bytes).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TraceState(String);

impl TraceState {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TraceState {
    type Error = TraceContextError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return Err(TraceContextError::InvalidTraceState);
        }
        if trimmed.len() > MAX_TRACESTATE_BYTES {
            return Err(TraceContextError::TraceStateTooLong);
        }
        if !trimmed
            .bytes()
            .all(|byte| matches!(byte, 0x20..=0x7e | b'\t'))
        {
            return Err(TraceContextError::InvalidTraceState);
        }
        Ok(Self(trimmed.to_string()))
    }
}

impl From<TraceState> for String {
    fn from(state: TraceState) -> Self {
        state.0
    }
}

/// Immutable W3C trace context carried across in-process and wire boundaries.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpanContext {
    pub trace_id: TraceId,
    pub span_id: SpanId,
    pub trace_flags: TraceFlags,
    pub trace_state: Option<TraceState>,
}

impl SpanContext {
    pub fn new(trace_id: TraceId, span_id: SpanId, trace_flags: TraceFlags) -> Self {
        Self {
            trace_id,
            span_id,
            trace_flags,
            trace_state: None,
        }
    }

    pub fn with_trace_state(mut self, trace_state: Option<TraceState>) -> Self {
        self.trace_state = trace_state;
        self
    }

    /// Parse a W3C `traceparent` header and optional `tracestate` header.
    ///
    /// Invalid or oversized `tracestate` values are discarded rather than
    /// rejecting an otherwise valid `traceparent`.
    pub fn from_traceparent(
        traceparent: &str,
        tracestate: Option<&str>,
    ) -> Result<Self, TraceContextError> {
        let trimmed = traceparent.trim();
        let mut parts = trimmed.split('-');
        let version_hex = parts
            .next()
            .ok_or(TraceContextError::MalformedTraceparent)?;
        let trace_hex = parts
            .next()
            .ok_or(TraceContextError::MalformedTraceparent)?;
        let span_hex = parts
            .next()
            .ok_or(TraceContextError::MalformedTraceparent)?;
        let flags_hex = parts
            .next()
            .ok_or(TraceContextError::MalformedTraceparent)?;

        let mut version = [0_u8; 1];
        decode_lower_hex(version_hex, &mut version)
            .map_err(|()| TraceContextError::MalformedTraceparent)?;
        if version[0] == 0xff {
            return Err(TraceContextError::UnsupportedVersion);
        }
        // Version 00 allows exactly four dash-separated fields; future versions
        // may append extra fields after flags.
        if version[0] == 0x00 && parts.next().is_some() {
            return Err(TraceContextError::MalformedTraceparent);
        }

        let trace_id = TraceId::from_str(trace_hex)?;
        let span_id = SpanId::from_str(span_hex)?;
        let mut flags = [0_u8; 1];
        decode_lower_hex(flags_hex, &mut flags)
            .map_err(|()| TraceContextError::MalformedTraceparent)?;

        let trace_state = tracestate.and_then(|raw| TraceState::try_from(raw.to_string()).ok());
        Ok(Self {
            trace_id,
            span_id,
            trace_flags: TraceFlags::from_u8(flags[0]),
            trace_state,
        })
    }

    /// Format as a W3C `traceparent` header (`00-<trace_id>-<span_id>-<flags>`).
    pub fn to_traceparent(&self) -> String {
        format!(
            "00-{}-{}-{:02x}",
            self.trace_id.to_hex(),
            self.span_id.to_hex(),
            self.trace_flags.as_u8()
        )
    }
}

pub(crate) fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn decode_lower_hex(hex: &str, out: &mut [u8]) -> Result<(), ()> {
    let (pairs, remainder) = hex.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() || pairs.len() != out.len() {
        return Err(());
    }
    for (slot, pair) in out.iter_mut().zip(pairs) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(())
}

fn hex_nibble(byte: u8) -> Result<u8, ()> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_and_span_ids_reject_all_zeros() {
        assert_eq!(
            TraceId::try_from([0_u8; 16]),
            Err(TraceContextError::AllZeroTraceId)
        );
        assert_eq!(
            SpanId::try_from([0_u8; 8]),
            Err(TraceContextError::AllZeroSpanId)
        );
    }

    #[test]
    fn traceparent_round_trips_and_validates_w3c_rules() {
        let header = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let ctx = SpanContext::from_traceparent(header, Some("congo=t61rcWkgMzE")).unwrap();
        assert_eq!(ctx.to_traceparent(), header);
        assert!(ctx.trace_flags.is_sampled());
        assert_eq!(
            ctx.trace_state.as_ref().map(TraceState::as_str),
            Some("congo=t61rcWkgMzE")
        );

        let future = "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00-extra";
        assert!(SpanContext::from_traceparent(future, None).is_ok());

        for bad in [
            "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
            "not-a-traceparent",
        ] {
            assert!(
                SpanContext::from_traceparent(bad, None).is_err(),
                "accepted invalid traceparent: {bad}"
            );
        }
    }

    #[test]
    fn oversized_tracestate_is_dropped_without_failing_traceparent() {
        let header = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let oversized = "k=".to_string() + &"a".repeat(MAX_TRACESTATE_BYTES);
        let ctx = SpanContext::from_traceparent(header, Some(&oversized)).unwrap();
        assert_eq!(ctx.trace_state, None);
    }
}
