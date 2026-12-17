//! The probe against a stub loader: no Vulkan installation is involved.

use super::*;
use std::cell::{Cell, RefCell};

const INTEGRATED: u32 = 1;
const DISCRETE: u32 = 2;
const VIRTUAL: u32 = 3;
const CPU: u32 = 4;
const VULKAN_1_1: u32 = (1 << 22) | (1 << 12);
const VK_ERROR_INCOMPATIBLE_DRIVER: i32 = -9;

/// What the stub loader and its driver report.
#[derive(Clone)]
struct Host {
    instance_version: u32,
    version_result: i32,
    create_result: i32,
    /// A driver that reports success without an instance.
    null_instance: bool,
    devices: Vec<Device>,
    /// Devices the first count leaves out: they appear before the fetch.
    late_devices: u32,
}

impl Default for Host {
    fn default() -> Self {
        Self {
            instance_version: VULKAN_1_2,
            version_result: VK_SUCCESS,
            create_result: VK_SUCCESS,
            null_instance: false,
            devices: Vec::new(),
            late_devices: 0,
        }
    }
}

fn gpu(device_type: u32) -> Device {
    Device {
        device_type,
        api_version: VULKAN_1_2,
        storage_buffer_16bit_access: true,
    }
}

thread_local! {
    static HOST: RefCell<Host> = RefCell::new(Host::default());
    static COUNT_QUERIES: Cell<u32> = const { Cell::new(0) };
    static FEATURE_QUERIES: Cell<u32> = const { Cell::new(0) };
    static CREATED: Cell<u32> = const { Cell::new(0) };
    static DESTROYED: Cell<u32> = const { Cell::new(0) };
}

unsafe extern "system" fn enumerate_instance_version(version: *mut u32) -> i32 {
    let (reported, result) = HOST.with_borrow(|host| (host.instance_version, host.version_result));
    // SAFETY: the caller passes a valid out pointer.
    unsafe { version.write(reported) };
    result
}

unsafe extern "system" fn create_instance(
    create: *const InstanceCreateInfo,
    _: *const c_void,
    instance: *mut *mut c_void,
) -> i32 {
    // SAFETY: the caller passes a valid create info for the call.
    let create = unsafe { &*create };
    // SAFETY: its application info is valid for the call too.
    let application = unsafe { &*create.application_info };
    assert_eq!((create.s_type, application.s_type), (1, 0));
    assert_eq!(application.api_version, 0x0040_2000, "Vulkan 1.2");
    assert_eq!(
        (create.enabled_layer_count, create.enabled_extension_count),
        (0, 0)
    );
    let (result, null_instance) = HOST.with_borrow(|host| (host.create_result, host.null_instance));
    if result == VK_SUCCESS && !null_instance {
        CREATED.set(CREATED.get() + 1);
        // SAFETY: the caller passes a valid out pointer.
        unsafe { instance.write(std::ptr::dangling_mut::<u8>().cast()) };
    }
    result
}

unsafe extern "system" fn destroy_instance(_: *mut c_void, _: *const c_void) {
    DESTROYED.set(DESTROYED.get() + 1);
}

unsafe extern "system" fn enumerate_physical_devices(
    _: *mut c_void,
    count: *mut u32,
    devices: *mut *mut c_void,
) -> i32 {
    let (available, late) = HOST.with_borrow(|host| {
        (
            u32::try_from(host.devices.len()).expect("few devices"),
            host.late_devices,
        )
    });
    if devices.is_null() {
        let first = COUNT_QUERIES.get() == 0;
        COUNT_QUERIES.set(COUNT_QUERIES.get() + 1);
        let counted = if first { available - late } else { available };
        // SAFETY: the caller passes a valid count pointer.
        unsafe { count.write(counted) };
        return VK_SUCCESS;
    }
    // SAFETY: as above.
    let room = unsafe { count.read() };
    let written = room.min(available);
    for index in 0..written {
        // Device handles are 1-based indexes into `Host::devices`.
        let handle = std::ptr::without_provenance_mut(index as usize + 1);
        // SAFETY: the caller's array has room for `room` handles.
        let slot = unsafe { devices.add(index as usize) };
        // SAFETY: `slot` is inside that array.
        unsafe { slot.write(handle) };
    }
    // SAFETY: as above.
    unsafe { count.write(written) };
    if written < available {
        VK_INCOMPLETE
    } else {
        VK_SUCCESS
    }
}

fn device(handle: *mut c_void) -> Device {
    HOST.with_borrow(|host| host.devices[handle.addr() - 1])
}

unsafe extern "system" fn get_physical_device_properties(
    handle: *mut c_void,
    properties: *mut PhysicalDeviceProperties,
) {
    let device = device(handle);
    // SAFETY: the caller passes a valid properties pointer.
    let properties = unsafe { &mut *properties };
    properties.device_type = device.device_type;
    properties.api_version = device.api_version;
}

unsafe extern "system" fn get_physical_device_features2(
    handle: *mut c_void,
    features: *mut Features2,
) {
    FEATURE_QUERIES.set(FEATURE_QUERIES.get() + 1);
    let device = device(handle);
    assert!(device.api_version >= VULKAN_1_2, "asked of an older device");
    // SAFETY: the caller passes a valid features pointer.
    let features = unsafe { &mut *features };
    assert_eq!(features.s_type, 1_000_059_000);
    // SAFETY: the probe chains exactly one Vulkan 1.1 features structure.
    let vulkan11 = unsafe { &mut *features.next };
    assert_eq!(vulkan11.s_type, 49);
    assert!(vulkan11.next.is_null());
    vulkan11.storage_buffer_16bit_access = u32::from(device.storage_buffer_16bit_access);
}

/// The probe's answer on `host`.
fn has_gpu(host: Host) -> bool {
    HOST.set(host);
    for counter in [&COUNT_QUERIES, &FEATURE_QUERIES, &CREATED, &DESTROYED] {
        counter.set(0);
    }
    let answer = has_supported_gpu(&Loader {
        enumerate_instance_version,
        create_instance,
        destroy_instance,
        enumerate_physical_devices,
        get_physical_device_properties,
        get_physical_device_features2,
    });
    assert_eq!(
        CREATED.get(),
        DESTROYED.get(),
        "every instance is destroyed"
    );
    answer
}

fn with(devices: &[Device]) -> Host {
    Host {
        devices: devices.to_vec(),
        ..Host::default()
    }
}

#[test]
fn a_gpu_among_the_devices_counts() {
    for device_type in [INTEGRATED, DISCRETE, VIRTUAL] {
        assert!(has_gpu(with(&[gpu(device_type)])), "{device_type}");
        assert!(
            has_gpu(with(&[gpu(CPU), gpu(device_type)])),
            "{device_type}"
        );
    }
}

#[test]
fn software_rasterizers_alone_do_not_count() {
    assert!(!has_gpu(with(&[gpu(CPU)])));
    assert!(!has_gpu(with(&[gpu(CPU), gpu(0)])));
}

#[test]
fn an_instance_without_devices_has_no_gpu() {
    // What a driver for a card the host lacks gives: a Radeon manifest on an
    // Intel-only host creates an instance and enumerates nothing.
    assert!(!has_gpu(with(&[])));
    assert_eq!(CREATED.get(), 1);
}

#[test]
fn no_usable_driver_has_no_gpu() {
    assert!(!has_gpu(Host {
        create_result: VK_ERROR_INCOMPATIBLE_DRIVER,
        ..with(&[gpu(DISCRETE)])
    }));
    assert_eq!(CREATED.get(), 0);
}

#[test]
fn success_without_an_instance_has_no_gpu() {
    assert!(!has_gpu(Host {
        null_instance: true,
        ..with(&[gpu(DISCRETE)])
    }));
}

#[test]
fn a_loader_older_than_the_runtime_needs_has_no_gpu() {
    assert!(!has_gpu(Host {
        instance_version: VULKAN_1_1,
        ..with(&[gpu(DISCRETE)])
    }));
    assert_eq!(
        CREATED.get(),
        0,
        "no instance on a loader the runtime rejects"
    );
    assert!(!has_gpu(Host {
        version_result: VK_ERROR_INCOMPATIBLE_DRIVER,
        ..with(&[gpu(DISCRETE)])
    }));
}

#[test]
fn a_gpu_older_than_the_runtime_needs_does_not_count() {
    let old = Device {
        api_version: VULKAN_1_1,
        ..gpu(DISCRETE)
    };
    assert!(!has_gpu(with(&[old])));
    assert_eq!(
        FEATURE_QUERIES.get(),
        0,
        "a Vulkan 1.1 query on a 1.1 device"
    );
    assert!(has_gpu(with(&[old, gpu(INTEGRATED)])));
}

#[test]
fn a_gpu_without_16_bit_storage_buffers_does_not_count() {
    let plain = Device {
        storage_buffer_16bit_access: false,
        ..gpu(DISCRETE)
    };
    assert!(!has_gpu(with(&[plain])));
    assert_eq!(FEATURE_QUERIES.get(), 1);
}

#[test]
fn a_device_that_appears_during_enumeration_is_found_by_asking_again() {
    assert!(has_gpu(Host {
        late_devices: 1,
        ..with(&[gpu(CPU), gpu(DISCRETE)])
    }));
    assert_eq!(COUNT_QUERIES.get(), 2);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn structures_match_the_vulkan_layout() {
    assert_eq!(size_of::<ApplicationInfo>(), 48);
    assert_eq!(size_of::<InstanceCreateInfo>(), 64);
    // VkPhysicalDeviceProperties is 824 bytes with 8-byte alignment.
    assert!(size_of::<PhysicalDeviceProperties>() >= 824);
    assert_eq!(align_of::<PhysicalDeviceProperties>(), 8);
    assert_eq!(
        std::mem::offset_of!(PhysicalDeviceProperties, device_type),
        16
    );
    assert_eq!(size_of::<Features2>(), 240);
    assert_eq!(size_of::<Vulkan11Features>(), 64);
    assert_eq!(
        std::mem::offset_of!(Vulkan11Features, storage_buffer_16bit_access),
        16
    );
}
