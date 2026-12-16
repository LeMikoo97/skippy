//! Persistent workers for independent inference calls with private sessions.

use rayon::{
    ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder,
    prelude::{IntoParallelIterator, ParallelIterator},
};

use crate::execution::{Device, SessionOptions};

const MAX_INDEPENDENT_WORKERS: usize = 18;

pub(crate) struct InferencePool(ThreadPool);

impl InferencePool {
    pub(crate) fn for_independent_calls(
        options: &SessionOptions,
    ) -> Option<(Self, SessionOptions)> {
        if options.device != Device::Ane || options.cpu_threads <= 1 {
            return None;
        }
        let available = std::thread::available_parallelism().map_or(1, |count| count.get());
        // Independent accelerator calls can overlap while each worker uses a
        // separately divided CPU inference budget.
        let workers = options
            .cpu_threads
            .saturating_mul(5)
            .min(available)
            .min(MAX_INDEPENDENT_WORKERS);
        if workers <= 1 {
            return None;
        }
        match Self::new(workers) {
            Ok(pool) => Some((
                pool,
                SessionOptions {
                    cpu_threads: options.cpu_threads.div_ceil(workers),
                    ..options.clone()
                },
            )),
            Err(error) => {
                tracing::warn!(%error, "could not start inference workers");
                None
            }
        }
    }

    fn new(workers: usize) -> Result<Self, ThreadPoolBuildError> {
        ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|worker| format!("onnx-inference-{worker}"))
            .build()
            .map(Self)
    }

    pub(crate) fn workers(&self) -> usize {
        self.0.current_num_threads()
    }

    pub(crate) fn try_map<Job, Output, Error>(
        &self,
        jobs: Vec<Job>,
        execute: impl Fn(Job) -> Result<Output, Error> + Send + Sync,
    ) -> Result<Vec<Output>, Error>
    where
        Job: Send,
        Output: Send,
        Error: Send,
    {
        self.0
            .install(|| jobs.into_par_iter().map(execute).collect())
    }
}
