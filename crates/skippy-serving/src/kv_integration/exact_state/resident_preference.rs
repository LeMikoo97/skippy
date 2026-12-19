//! Compare token metadata before choosing a warm alias or loading durable bytes.
use super::*;

pub(super) struct RestoreCandidate<'a> {
    pub(super) identity: &'a PrefillKvIdentity,
    pub(super) location: Option<&'a skippy_cache::L3Location>,
    /// The record's shape as the prepare phase read it, so the restore
    /// decision never reads the manifest under the runtime lock.
    pub(super) shape: Option<skippy_cache::L3RestoreShape>,
}

pub(super) struct DurableRestoreLookup<'a> {
    pub(super) started: Instant,
    pub(super) location: &'a skippy_cache::L3Location,
    pub(super) shape: Option<skippy_cache::L3RestoreShape>,
}

/// Durable metadata resolved before entering a scheduled runtime operation.
/// A missing location is a completed lookup, not permission to probe again.
pub(crate) struct PreparedExactStateRestore {
    identities: Vec<PrefillKvIdentity>,
    locations: Vec<Option<skippy_cache::L3Location>>,
    shapes: Vec<Option<skippy_cache::L3RestoreShape>>,
}

impl PreparedExactStateRestore {
    /// The exact identity order paired with these completed durable probes.
    pub(crate) fn identities(&self) -> &[PrefillKvIdentity] {
        &self.identities
    }
}

impl KvStageIntegration {
    /// Locate durable candidates without holding the scheduler's runtime lock.
    /// Resident eligibility is deliberately checked later, during restore.
    pub(crate) fn prepare_exact_state_restore(
        &self,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
    ) -> PreparedExactStateRestore {
        let probes: Vec<_> = identities
            .iter()
            .map(|identity| {
                if !self.should_lookup() || self.exact_state_payload().is_none() {
                    return None;
                }
                let l3 = self.l3.as_ref()?;
                let tokens = if shared_durable_fallback {
                    self.durable_exact_lookup_token_ids(&identity.token_ids)
                } else {
                    &identity.token_ids
                };
                // Corrupt/unavailable storage remains a cache miss. The
                // prepared None must never trigger a retry under runtime lock.
                let location = l3
                    .locate_longest(&identity.namespace, tokens, MAX_PREFIX_PROBES)
                    .ok()
                    .flatten();
                super::super::tier_metrics::record_lookup(
                    crate::telemetry::log_events::KvTier::L3,
                    location.as_ref().map(|location| location.token_count),
                );
                // The record's shape prices the restore against its prefill.
                // Reading it here keeps the manifest off the runtime lock.
                let shape = location
                    .as_ref()
                    .and_then(|location| l3.restore_shape(location).ok());
                Some((location, shape))
            })
            .collect();
        let (locations, shapes) = probes
            .into_iter()
            .map(|probe| probe.unwrap_or((None, None)))
            .unzip();
        PreparedExactStateRestore {
            identities: identities.to_vec(),
            locations,
            shapes,
        }
    }

    pub(super) fn ordered_restore_candidates<'a>(
        &self,
        prepared: &'a PreparedExactStateRestore,
    ) -> Vec<RestoreCandidate<'a>> {
        if !self.records_resident_prefixes() {
            return prepared
                .identities
                .iter()
                .zip(&prepared.locations)
                .zip(&prepared.shapes)
                .map(|((identity, location), shape)| RestoreCandidate {
                    identity,
                    location: location.as_ref(),
                    shape: *shape,
                })
                .collect();
        }
        let resident = prepared
            .identities
            .iter()
            .filter_map(|identity| self.probe_resident_prefix(identity))
            .map(|hit| hit.token_count as u64)
            .max()
            .unwrap_or(0);
        let mut durable = prepared
            .identities
            .iter()
            .zip(&prepared.locations)
            .zip(&prepared.shapes)
            .filter_map(|((identity, location), shape)| {
                let location = location.as_ref()?;
                preflight_l3_kv_location(location).ok()?;
                (location.token_count > resident).then_some((
                    location.token_count,
                    RestoreCandidate {
                        identity,
                        location: Some(location),
                        shape: *shape,
                    },
                ))
            })
            .collect::<Vec<_>>();
        // Never load a candidate shorter than the native fallback. Ties stay
        // in shared memory. Actual fill still owns descriptor/cost admission.
        durable.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
        durable
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect()
    }
}

#[cfg(test)]
#[path = "resident_preference/tests.rs"]
mod tests;
