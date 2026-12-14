use anyhow::Result;

use crate::native_timing::timed;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendDeviceType {
    Cpu,
    Gpu,
    IntegratedGpu,
    Accelerator,
    Meta,
}

impl From<skippy::BackendDeviceType> for BackendDeviceType {
    fn from(value: skippy::BackendDeviceType) -> Self {
        match value {
            skippy::BackendDeviceType::Cpu => Self::Cpu,
            skippy::BackendDeviceType::Gpu => Self::Gpu,
            skippy::BackendDeviceType::IntegratedGpu => Self::IntegratedGpu,
            skippy::BackendDeviceType::Accelerator => Self::Accelerator,
            skippy::BackendDeviceType::Meta => Self::Meta,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendDevice {
    pub name: String,
    pub description: Option<String>,
    pub device_id: Option<String>,
    pub memory_free: u64,
    pub memory_total: u64,
    pub device_type: BackendDeviceType,
    pub caps: u64,
}

impl From<skippy::BackendDevice> for BackendDevice {
    fn from(device: skippy::BackendDevice) -> Self {
        Self {
            name: device.name,
            description: device.description,
            device_id: device.device_id,
            memory_free: device.memory_free,
            memory_total: device.memory_total,
            device_type: device.device_type.into(),
            caps: device.caps,
        }
    }
}

pub fn backend_devices() -> Result<Vec<BackendDevice>> {
    query_backend_devices(DeviceQuery::Traced)
}

/// [`backend_devices`] without native call timing, for samplers that poll
/// device memory: polling should not fill the trace with spans of its own.
pub fn backend_devices_untraced() -> Result<Vec<BackendDevice>> {
    query_backend_devices(DeviceQuery::Untraced)
}

#[derive(Clone, Copy)]
enum DeviceQuery {
    Traced,
    Untraced,
}

fn query_backend_devices(query: DeviceQuery) -> Result<Vec<BackendDevice>> {
    if !skippy_ffi::native_runtime_loaded() {
        return Err(anyhow::anyhow!(
            "Skippy native runtime library has not been loaded"
        ));
    }
    let devices = match query {
        DeviceQuery::Traced => timed("skippy::backend_devices", skippy::backend_devices),
        DeviceQuery::Untraced => skippy::backend_devices(),
    }?;
    Ok(devices.into_iter().map(BackendDevice::from).collect())
}
