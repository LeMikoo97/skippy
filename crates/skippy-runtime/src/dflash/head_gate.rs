//! OffloadScheduler and capacity-1 OffloadPool gate for Metal DFlash output
//! head projection. Serialises native `output.weight` reads so concurrent ANE
//! lanes neither pile on `skippy_output_head_projector`'s native mutex nor
//! stampede Metal / unified memory bandwidth alongside `llama.decode`.

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::Result;
use skippy_model::gguf_catalog::{GgufTensor, read_gguf_tensor_catalog};
use skippy_offload::{
    LatencyBoundedParams, LatencyBoundedPolicy, MaxWait, OffloadAssignment, OffloadCostTerms,
    OffloadCostUnits, OffloadDevice, OffloadGrant, OffloadLimits, OffloadModelKey, OffloadPool,
    OffloadPriority, OffloadRequest, OffloadScheduleError, OffloadScheduler,
    OffloadSchedulerConfig, OffloadSlots, OffloadWorkload, PrimaryDeviceDeferral, ResidencyTier,
    TransferBytes,
};

/// Workloads dispatched through [`MetalHeadDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalHeadWorkload {
    Argmax,
}

impl OffloadWorkload for MetalHeadWorkload {
    fn as_str(self) -> &'static str {
        match self {
            Self::Argmax => "argmax",
        }
    }
}

/// Primary-device Metal projection lane scheduled as a capacity-1 offload target.
pub struct MetalHeadDevice;

impl MetalHeadDevice {
    /// Constructs a baseline request for diagnostic or host-sampling probes.
    pub fn sample_request() -> OffloadRequest<Self> {
        OffloadRequest::new(
            OffloadModelKey::from_name("metal-head-probe"),
            MetalHeadWorkload::Argmax,
        )
    }
}

impl OffloadDevice for MetalHeadDevice {
    type Workload = MetalHeadWorkload;

    const NAME: &'static str = "metal_head";

    const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::new(NonZeroUsize::MIN);

    const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms {
        fixed_ms: 1.0,
        per_unit_ms: 0.05,
        per_concurrent_ms: 0.0,
        concurrent_per_unit_ms: 0.0,
        cold_ms: 1.5,
        sequence_overhead_ms: 0.0,
        per_mib_ms: 0.005,
    };
}

const METAL_HEAD_MAX_WAIT_MS: NonZeroU32 = NonZeroU32::new(60).unwrap();

fn default_metal_head_config() -> OffloadSchedulerConfig<MetalHeadDevice> {
    OffloadSchedulerConfig {
        limits: OffloadLimits {
            max_in_flight: MetalHeadDevice::DEFAULT_SLOTS,
            max_batch_pick: NonZeroUsize::MIN,
            max_per_model: NonZeroUsize::MIN,
        },
        policy: Box::new(LatencyBoundedPolicy::new(
            LatencyBoundedParams::default()
                .with_primary_device_deferral(PrimaryDeviceDeferral::DeferWhileBusy)
                .with_max_wait(MaxWait::from_millis(METAL_HEAD_MAX_WAIT_MS)),
        )),
        ..Default::default()
    }
}

/// Process-wide scheduler mediating concurrent Metal `lm_head` projections across
/// ANE DFlash lanes and target batches.
pub fn shared_metal_head_scheduler() -> &'static Arc<OffloadScheduler<MetalHeadDevice>> {
    static SCHEDULER: OnceLock<Arc<OffloadScheduler<MetalHeadDevice>>> = OnceLock::new();
    SCHEDULER.get_or_init(|| OffloadScheduler::new(default_metal_head_config()))
}

/// Capacity-1 scheduler-bound resource wrapper for one target output-head projector.
pub(crate) struct GatedHeadProjector<P: Send> {
    scheduler: Arc<OffloadScheduler<MetalHeadDevice>>,
    pool: OffloadPool<MetalHeadDevice, P>,
    model_key: OffloadModelKey,
    weight_bytes: u64,
    residency: ResidencyTier,
    warm: AtomicBool,
}

impl<P: Send> GatedHeadProjector<P> {
    pub(crate) fn new(
        scheduler: Arc<OffloadScheduler<MetalHeadDevice>>,
        model_key: OffloadModelKey,
        weight_bytes: u64,
        residency: ResidencyTier,
        projector: P,
    ) -> Result<Self> {
        let pool = scheduler.pool_with_residency(model_key, residency, vec![projector])?;
        Ok(Self {
            scheduler,
            pool,
            model_key,
            weight_bytes,
            residency,
            warm: AtomicBool::new(false),
        })
    }

    pub(crate) fn request(&self, rows: usize, width: usize) -> OffloadRequest<MetalHeadDevice> {
        let input_bytes = u64::try_from(
            rows.saturating_mul(width)
                .saturating_mul(std::mem::size_of::<f32>()),
        )
        .unwrap_or(u64::MAX);
        let units = OffloadCostUnits::new(rows.max(1) as f64).unwrap_or(OffloadCostUnits::ONE);
        OffloadRequest::new(self.model_key, MetalHeadWorkload::Argmax)
            .with_priority(OffloadPriority::Interactive)
            .with_units(units)
            .with_exclusive_model(true)
            .with_fallback(false)
            .with_resident_warm(self.warm.load(Ordering::Relaxed))
            .with_residency(self.residency)
            .with_transfer_bytes(TransferBytes::from_bytes(
                self.weight_bytes.saturating_add(input_bytes),
            ))
    }

    pub(crate) fn schedule(
        &self,
        rows: usize,
        width: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<OffloadGrant<MetalHeadDevice>, OffloadScheduleError> {
        match self
            .scheduler
            .schedule_blocking(self.request(rows, width), cancel)?
        {
            OffloadAssignment::Device(grant) => Ok(grant),
            OffloadAssignment::Fallback => Err(OffloadScheduleError::Cancelled),
        }
    }

    pub(crate) fn run_with_grant<T>(
        &self,
        grant: OffloadGrant<MetalHeadDevice>,
        f: impl FnOnce(&mut P) -> Result<T>,
    ) -> Result<T> {
        let result = self
            .pool
            .run_with(grant, |projector, _grant| f(projector))?;
        if result.is_ok() {
            self.warm.store(true, Ordering::Relaxed);
        }
        result
    }
}

/// Estimates the byte footprint of the target vocabulary weight tensor (`output.weight`
/// or fallback `token_embd.weight`) for scheduler bandwidth pricing.
pub(crate) fn output_head_weight_bytes(target_path: &Path, n_vocab: usize, n_embd: usize) -> u64 {
    let fallback = u64::try_from(n_vocab.saturating_mul(n_embd).saturating_mul(2)).unwrap_or(0);
    let Ok(catalog) = read_gguf_tensor_catalog(target_path) else {
        return fallback;
    };
    tensor_byte_span(&catalog.tensors, catalog.artifact_bytes).unwrap_or(fallback)
}

fn tensor_byte_span(tensors: &[GgufTensor], artifact_bytes: u64) -> Option<u64> {
    let target = tensors
        .iter()
        .find(|t| t.name == "output.weight")
        .or_else(|| tensors.iter().find(|t| t.name == "token_embd.weight"))?;
    let next_offset = tensors
        .iter()
        .map(|t| t.data_offset)
        .filter(|&offset| offset > target.data_offset)
        .min()
        .unwrap_or(artifact_bytes);
    Some(next_offset.saturating_sub(target.data_offset))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    use super::*;

    fn test_scheduler() -> Arc<OffloadScheduler<MetalHeadDevice>> {
        OffloadScheduler::new(default_metal_head_config())
    }

    #[test]
    fn concurrent_waiters_serialize_strictly_at_capacity_one() -> Result<()> {
        let scheduler = test_scheduler();
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let gated = Arc::new(GatedHeadProjector::new(
            Arc::clone(&scheduler),
            OffloadModelKey::from_name("test-head-conc"),
            128 * 1024 * 1024,
            ResidencyTier::UnifiedMemorySpill,
            0usize,
        )?);

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let gated = Arc::clone(&gated);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                std::thread::spawn(move || -> Result<()> {
                    let grant = gated.schedule(4, 16, None)?;
                    gated.run_with_grant(grant, |count| {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(5));
                        *count += 1;
                        active.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    })
                })
            })
            .collect();

        for handle in handles {
            handle.join().expect("worker panicked")?;
        }

        assert_eq!(peak.load(Ordering::SeqCst), 1);
        let grant = gated.schedule(1, 16, None)?;
        let total = gated.run_with_grant(grant, |count| Ok(*count))?;
        assert_eq!(total, 4);
        Ok(())
    }

    #[test]
    fn request_tracks_transfer_bytes_residency_and_warmth() -> Result<()> {
        let scheduler = test_scheduler();
        let weight_bytes = 256 * 1024 * 1024;
        let gated = GatedHeadProjector::new(
            scheduler,
            OffloadModelKey::from_name("test-head-shape"),
            weight_bytes,
            ResidencyTier::UnifiedMemorySpill,
            (),
        )?;

        let cold_req = gated.request(4, 2048);
        assert!(!cold_req.resident_warm);
        assert!(!cold_req.can_fallback);
        assert_eq!(cold_req.residency, ResidencyTier::UnifiedMemorySpill);
        assert_eq!(
            cold_req.transfer_bytes,
            TransferBytes::from_bytes(weight_bytes + 4 * 2048 * 4)
        );

        let grant = gated.schedule(4, 2048, None)?;
        gated.run_with_grant(grant, |()| Ok(()))?;

        let warm_req = gated.request(4, 2048);
        assert!(warm_req.resident_warm);
        Ok(())
    }

    #[test]
    fn cancelled_waiter_returns_error_without_entering_closure() -> Result<()> {
        let scheduler = test_scheduler();
        let gated = Arc::new(GatedHeadProjector::new(
            scheduler,
            OffloadModelKey::from_name("test-head-cancel"),
            64 * 1024 * 1024,
            ResidencyTier::UnifiedMemorySpill,
            (),
        )?);
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));

        let gated_holder = Arc::clone(&gated);
        let entered_holder = Arc::clone(&entered);
        let release_holder = Arc::clone(&release);
        let holder = std::thread::spawn(move || -> Result<()> {
            let grant = gated_holder.schedule(2, 8, None)?;
            gated_holder.run_with_grant(grant, |()| {
                {
                    let (lock, cv) = &*entered_holder;
                    *lock.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (lock, cv) = &*release_holder;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cv.wait(released).unwrap();
                }
                Ok(())
            })
        });

        {
            let (lock, cv) = &*entered;
            let mut started = lock.lock().unwrap();
            while !*started {
                started = cv.wait(started).unwrap();
            }
        }

        let cancel = AtomicBool::new(false);
        let gated_waiter = Arc::clone(&gated);
        let cancel_handle = {
            let cancel_ref = &cancel;
            std::thread::scope(|s| {
                let waiter = s.spawn(|| gated_waiter.schedule(2, 8, Some(cancel_ref)));
                std::thread::sleep(Duration::from_millis(10));
                cancel_ref.store(true, Ordering::Release);
                waiter.join().expect("waiter panicked")
            })
        };
        assert_eq!(cancel_handle.err(), Some(OffloadScheduleError::Cancelled));

        {
            let (lock, cv) = &*release;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        holder.join().expect("holder panicked")?;
        Ok(())
    }

    #[test]
    fn tensor_byte_span_uses_output_or_tok_embd_and_fallback() {
        let nonexistent = Path::new("/nonexistent/model.gguf");
        assert_eq!(output_head_weight_bytes(nonexistent, 1000, 512), 1_024_000);

        let tensors = vec![
            GgufTensor {
                name: "token_embd.weight".to_owned(),
                dimensions: vec![128, 1000],
                ggml_type: 0,
                data_offset: 64,
            },
            GgufTensor {
                name: "output.weight".to_owned(),
                dimensions: vec![128, 1000],
                ggml_type: 0,
                data_offset: 4096,
            },
            GgufTensor {
                name: "tail.weight".to_owned(),
                dimensions: vec![128],
                ggml_type: 0,
                data_offset: 8192,
            },
        ];
        assert_eq!(tensor_byte_span(&tensors, 16384), Some(4096));
        assert_eq!(tensor_byte_span(&tensors[..1], 1024), Some(960));
    }

    #[test]
    fn defers_while_primary_device_busy_and_wakes_on_idle() -> Result<()> {
        use std::num::NonZeroU16;
        use std::time::Instant;

        use skippy_offload::{HostMetrics, HostSample, PrimaryDeviceActivity};

        struct TogglePrimaryHost(Arc<AtomicBool>);
        impl HostMetrics for TogglePrimaryHost {
            fn sample(&self) -> HostSample {
                HostSample {
                    primary_activity: if self.0.load(Ordering::SeqCst) {
                        PrimaryDeviceActivity::InteractiveServing {
                            active_lanes: NonZeroU16::new(1).unwrap(),
                        }
                    } else {
                        PrimaryDeviceActivity::Idle
                    },
                    ..HostSample::default()
                }
            }
        }

        let busy = Arc::new(AtomicBool::new(true));
        let scheduler = test_scheduler();
        scheduler.set_host_metrics(Box::new(TogglePrimaryHost(Arc::clone(&busy))))?;
        let gated = Arc::new(GatedHeadProjector::new(
            Arc::clone(&scheduler),
            OffloadModelKey::from_name("test-head-defer"),
            128 * 1024 * 1024,
            ResidencyTier::UnifiedMemorySpill,
            (),
        )?);

        let gated_waiter = Arc::clone(&gated);
        let waiter = std::thread::spawn(move || -> Result<Instant> {
            let grant = gated_waiter.schedule(6, 2048, None)?;
            gated_waiter.run_with_grant(grant, |()| Ok(Instant::now()))
        });

        while scheduler.snapshot().waiting == 0 {
            std::thread::yield_now();
        }
        let release_at = Instant::now();
        busy.store(false, Ordering::SeqCst);
        scheduler.notify_host_activity_changed();

        let ran_at = waiter.join().expect("waiter panicked")?;
        assert!(ran_at >= release_at);
        assert!(
            ran_at.saturating_duration_since(release_at) < Duration::from_millis(30),
            "expected prompt wakeup after primary device went idle"
        );
        Ok(())
    }
}
