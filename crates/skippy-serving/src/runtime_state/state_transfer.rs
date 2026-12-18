use super::*;

/// A prefix restore can move an existing lane backwards to a shorter
/// common prefix. The tracked position must follow the imported native
/// state exactly; retaining the previous high-water mark submits the next
/// divergent token at the wrong position and makes llama_decode fail.
pub(super) fn record_restored_session_token_count(
    session_token_counts: &mut BTreeMap<String, u64>,
    session_id: &str,
    token_count: u64,
) {
    session_token_counts.insert(session_id.to_string(), token_count);
}

fn export_resident_full_state_with_session<R>(
    session: &mut skippy_runtime::StageSession,
    sequence: i32,
    tokens: &[i32],
    layers: (i32, i32),
    reserve: impl FnOnce(u64) -> Option<R>,
) -> Result<Option<(Vec<u8>, R)>> {
    let bytes = session.resident_full_state_bytes(sequence, tokens, layers)?;
    if bytes == 0 {
        return Ok(None);
    }
    let Some(reservation) = reserve(u64::try_from(bytes)?) else {
        return Ok(None);
    };
    Ok(Some((
        session.export_resident_full_state(sequence, tokens, layers, bytes)?,
        reservation,
    )))
}

impl RuntimeState {
    /// Complete an exact-state restore with the tokens belonging to its prefix.
    pub fn restore_token_history(&mut self, session_id: &str, tokens: &[i32]) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        self.session(session_id)?.restore_token_history(tokens)
    }

    pub fn export_state(&mut self, session_id: &str) -> Result<Vec<u8>> {
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let result = session.export_state(layer_start, layer_end);
        self.notify_export_outcome(&result);
        result
    }

    pub fn import_state(&mut self, session_id: &str, bytes: &[u8]) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let result = session.import_state(layer_start, layer_end, bytes);
        if result.is_ok() {
            let restored_tokens = session
                .native_position()
                .ok()
                .and_then(|pos| usize::try_from(pos).ok())
                .unwrap_or(0);
            session.dflash_on_prefix_restore(restored_tokens);
        }
        self.notify_import_outcome(&result);
        result
    }

    pub fn import_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let import_result =
            session.import_state_for_token_count(layer_start, layer_end, bytes, token_count);
        if import_result.is_ok() {
            session.dflash_on_prefix_restore(usize::try_from(token_count).unwrap_or(usize::MAX));
            record_restored_session_token_count(
                &mut self.session_token_counts,
                session_id,
                token_count,
            );
        }
        self.notify_import_outcome(&import_result);
        import_result
    }

    /// Whole state of resident prefix `sequence`, exported directly without
    /// borrowing or clearing an execution lane when the runtime supports it.
    /// Falls back to borrowing a clean lane on older runtime bundles.
    pub(crate) fn export_resident_full_state<R>(
        &mut self,
        sequence: i32,
        tokens: &[i32],
        reserve: impl FnOnce(u64) -> Option<R>,
    ) -> Result<Option<(Vec<u8>, R)>> {
        let layers = (
            i32::try_from(self.model_layer_start())?,
            i32::try_from(self.model_layer_end())?,
        );
        let exported = if skippy_runtime::supports_resident_full_state_export() {
            if let Some(lane) = self
                .sessions
                .values_mut()
                .next()
                .or_else(|| self.idle_sessions.first_mut())
            {
                export_resident_full_state_with_session(
                    &mut lane.session,
                    sequence,
                    tokens,
                    layers,
                    reserve,
                )
            } else {
                self.with_clean_lane(|lane| {
                    export_resident_full_state_with_session(lane, sequence, tokens, layers, reserve)
                })
            }
        } else {
            self.with_resident_prefix_copy(sequence, tokens, |lane| {
                let bytes = lane.full_state_size(layers.0, layers.1)?;
                if bytes == 0 {
                    return Ok(None);
                }
                let Some(reservation) = reserve(bytes) else {
                    return Ok(None);
                };
                Ok(Some((
                    lane.export_full_state(layers.0, layers.1)?,
                    reservation,
                )))
            })
        };
        self.notify_export_outcome(&exported);
        exported
    }

    /// Bytes [`Self::export_resident_full_state`] would copy for `sequence`
    /// and `tokens`, without materializing the export. `None` when the export
    /// would decline an empty state.
    pub(crate) fn resident_full_state_export_bytes(
        &mut self,
        sequence: i32,
        tokens: &[i32],
    ) -> Result<Option<u64>> {
        let layers = (
            i32::try_from(self.model_layer_start())?,
            i32::try_from(self.model_layer_end())?,
        );
        let bytes = if skippy_runtime::supports_resident_full_state_export() {
            let bytes = if let Some(lane) = self
                .sessions
                .values_mut()
                .next()
                .or_else(|| self.idle_sessions.first_mut())
            {
                lane.session
                    .resident_full_state_bytes(sequence, tokens, layers)?
            } else {
                let Some(bytes) = self.with_clean_lane(|lane| {
                    Ok(Some(
                        lane.resident_full_state_bytes(sequence, tokens, layers)?,
                    ))
                })?
                else {
                    return Ok(None);
                };
                bytes
            };
            u64::try_from(bytes)?
        } else {
            let Some(bytes) = self.with_resident_prefix_copy(sequence, tokens, |lane| {
                Ok(Some(lane.full_state_size(layers.0, layers.1)?))
            })?
            else {
                return Ok(None);
            };
            bytes
        };
        Ok((bytes > 0).then_some(bytes))
    }

    pub fn export_full_state(&mut self, session_id: &str) -> Result<Vec<u8>> {
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let result = session.export_full_state(layer_start, layer_end);
        self.notify_export_outcome(&result);
        result
    }

    pub fn import_full_state(&mut self, session_id: &str, bytes: &[u8]) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let result = session.import_full_state(layer_start, layer_end, bytes);
        if result.is_ok() {
            let restored_tokens = session
                .native_position()
                .ok()
                .and_then(|pos| usize::try_from(pos).ok())
                .unwrap_or(0);
            session.dflash_on_prefix_restore(restored_tokens);
        }
        self.notify_import_outcome(&result);
        result
    }

    pub fn import_full_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let import_result =
            session.import_full_state_for_token_count(layer_start, layer_end, bytes, token_count);
        if import_result.is_ok() {
            session.dflash_on_prefix_restore(usize::try_from(token_count).unwrap_or(usize::MAX));
            record_restored_session_token_count(
                &mut self.session_token_counts,
                session_id,
                token_count,
            );
        }
        self.notify_import_outcome(&import_result);
        import_result
    }

    /// Bytes [`Self::export_full_state`] would allocate, without copying state.
    pub fn full_state_size(&mut self, session_id: &str) -> Result<u64> {
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        self.session(session_id)?
            .full_state_size(layer_start, layer_end)
    }

    /// Bytes [`Self::export_recurrent_state`] would allocate, without copying state.
    pub fn recurrent_state_size(&mut self, session_id: &str) -> Result<u64> {
        self.session(session_id)?.recurrent_state_size()
    }

    pub fn export_recurrent_state(&mut self, session_id: &str) -> Result<Vec<u8>> {
        let session = self.session(session_id)?;
        let result = session.export_recurrent_state();
        self.notify_export_outcome(&result);
        result
    }

    pub fn import_recurrent_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let session = self.session(session_id)?;
        let import_result = session.import_recurrent_state_for_token_count(bytes, token_count);
        if import_result.is_ok() {
            session.dflash_on_prefix_restore(usize::try_from(token_count).unwrap_or(usize::MAX));
            record_restored_session_token_count(
                &mut self.session_token_counts,
                session_id,
                token_count,
            );
        }
        self.notify_import_outcome(&import_result);
        import_result
    }

    /// Finalize a session position after page imports for a model with no
    /// recurrent memory. Pure-attention state has no recurrent snapshot, so
    /// the tracked token count follows the native position directly.
    pub fn set_session_position(&mut self, session_id: &str, token_count: u64) -> Result<()> {
        let session = self.session(session_id)?;
        let result = session.set_position(token_count);
        if result.is_ok() {
            session.dflash_on_prefix_restore(usize::try_from(token_count).unwrap_or(usize::MAX));
            record_restored_session_token_count(
                &mut self.session_token_counts,
                session_id,
                token_count,
            );
        }
        self.notify_import_outcome(&result);
        result
    }

    /// Reports the real result of any runtime-state export call (`export_state`,
    /// `export_full_state`, `export_recurrent_state`) to the attached observer.
    /// Never called before the native call returns, so success is only ever
    /// reported once native work has actually finished.
    fn notify_export_outcome<T>(&self, result: &Result<T>) {
        self.notify_session_lifecycle(if result.is_ok() {
            super::lifecycle::SessionLifecycleEvent::RuntimeStateExportCompleted
        } else {
            super::lifecycle::SessionLifecycleEvent::RuntimeStateExportFailed
        });
    }

    /// Reports the real result of the native import call only. Callers that
    /// also update `session_token_counts` bookkeeping (`record_restored_session_token_count`)
    /// do so BEFORE this notification and only on the `Ok` branch, so a
    /// reported `RuntimeStateImportCompleted` never precedes that bookkeeping
    /// -- consistent ordering with `import_kv_page`'s existing token-count
    /// update.
    fn notify_import_outcome<T>(&self, result: &Result<T>) {
        self.notify_session_lifecycle(if result.is_ok() {
            super::lifecycle::SessionLifecycleEvent::RuntimeStateImportCompleted
        } else {
            super::lifecycle::SessionLifecycleEvent::RuntimeStateImportFailed
        });
    }
}

#[cfg(test)]
#[path = "state_transfer/tests.rs"]
mod tests;
