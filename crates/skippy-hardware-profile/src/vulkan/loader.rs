//! Asks the Vulkan loader for a GPU the Vulkan runtime accepts.
//!
//! The loader applies its own driver search paths, overrides and filters, as
//! it will for the runtime. The checks follow ggml's Vulkan backend: a loader
//! of version 1.2, and a GPU with 16-bit storage buffers.

use std::ffi::{CStr, c_char, c_void};

const VK_SUCCESS: i32 = 0;
const VK_INCOMPLETE: i32 = 5;
const VULKAN_1_2: u32 = (1 << 22) | (2 << 12);

/// `VkApplicationInfo`.
#[repr(C)]
struct ApplicationInfo {
    s_type: u32,
    next: *const c_void,
    application_name: *const c_char,
    application_version: u32,
    engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

/// `VkInstanceCreateInfo`.
#[repr(C)]
struct InstanceCreateInfo {
    s_type: u32,
    next: *const c_void,
    flags: u32,
    application_info: *const ApplicationInfo,
    enabled_layer_count: u32,
    enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    enabled_extension_names: *const *const c_char,
}

/// The head of `VkPhysicalDeviceProperties`. The driver writes the whole
/// structure (824 bytes on 64-bit targets); `rest` leaves room for it.
#[repr(C, align(8))]
struct PhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    rest: [u8; 1024],
}

/// `VkPhysicalDeviceVulkan11Features`; `storageBuffer16BitAccess` is first.
#[repr(C)]
struct Vulkan11Features {
    s_type: u32,
    next: *mut c_void,
    storage_buffer_16bit_access: u32,
    rest: [u32; 11],
}

/// `VkPhysicalDeviceFeatures2` with its 55 `VkBool32` core features.
#[repr(C)]
struct Features2 {
    s_type: u32,
    next: *mut Vulkan11Features,
    features: [u32; 55],
}

type EnumerateInstanceVersion = unsafe extern "system" fn(*mut u32) -> i32;
type CreateInstance =
    unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
type DestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);
type EnumeratePhysicalDevices =
    unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
type GetPhysicalDeviceProperties =
    unsafe extern "system" fn(*mut c_void, *mut PhysicalDeviceProperties);
type GetPhysicalDeviceFeatures2 = unsafe extern "system" fn(*mut c_void, *mut Features2);

/// The loader's entry points this probe calls. A Vulkan 1.0 loader has none
/// of the two Vulkan 1.1 ones, and then the runtime does not start either.
pub(super) struct Loader {
    enumerate_instance_version: EnumerateInstanceVersion,
    create_instance: CreateInstance,
    destroy_instance: DestroyInstance,
    enumerate_physical_devices: EnumeratePhysicalDevices,
    get_physical_device_properties: GetPhysicalDeviceProperties,
    get_physical_device_features2: GetPhysicalDeviceFeatures2,
}

impl Loader {
    /// Loads `libvulkan.so.1`, the library the Vulkan runtime links. It is
    /// never unloaded: that gains nothing, and the runtime loads it again.
    pub(super) fn open() -> Option<Self> {
        // SAFETY: the name is a NUL-terminated literal; RTLD_LOCAL keeps the
        // loader's symbols out of the global namespace.
        let library = unsafe {
            libc::dlopen(
                c"libvulkan.so.1".as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            )
        };
        if library.is_null() {
            return None;
        }
        let symbol = |name: &CStr| {
            // SAFETY: `library` is a live handle and `name` is NUL-terminated.
            let address = unsafe { libc::dlsym(library, name.as_ptr()) };
            (!address.is_null()).then_some(address)
        };
        let enumerate_instance_version = symbol(c"vkEnumerateInstanceVersion")?;
        let create_instance = symbol(c"vkCreateInstance")?;
        let destroy_instance = symbol(c"vkDestroyInstance")?;
        let enumerate_physical_devices = symbol(c"vkEnumeratePhysicalDevices")?;
        let get_physical_device_properties = symbol(c"vkGetPhysicalDeviceProperties")?;
        let get_physical_device_features2 = symbol(c"vkGetPhysicalDeviceFeatures2")?;
        Some(Self {
            // SAFETY: Vulkan defines each symbol with the signature of the
            // type it is cast to here.
            enumerate_instance_version: unsafe {
                std::mem::transmute::<*mut c_void, EnumerateInstanceVersion>(
                    enumerate_instance_version,
                )
            },
            // SAFETY: as above.
            create_instance: unsafe {
                std::mem::transmute::<*mut c_void, CreateInstance>(create_instance)
            },
            // SAFETY: as above.
            destroy_instance: unsafe {
                std::mem::transmute::<*mut c_void, DestroyInstance>(destroy_instance)
            },
            // SAFETY: as above.
            enumerate_physical_devices: unsafe {
                std::mem::transmute::<*mut c_void, EnumeratePhysicalDevices>(
                    enumerate_physical_devices,
                )
            },
            // SAFETY: as above.
            get_physical_device_properties: unsafe {
                std::mem::transmute::<*mut c_void, GetPhysicalDeviceProperties>(
                    get_physical_device_properties,
                )
            },
            // SAFETY: as above.
            get_physical_device_features2: unsafe {
                std::mem::transmute::<*mut c_void, GetPhysicalDeviceFeatures2>(
                    get_physical_device_features2,
                )
            },
        })
    }

    /// The Vulkan version the loader supports for instances.
    fn instance_version(&self) -> Option<u32> {
        let mut version = 0;
        // SAFETY: `version` is a valid out pointer.
        let result = unsafe { (self.enumerate_instance_version)(&raw mut version) };
        (result == VK_SUCCESS).then_some(version)
    }
}

/// What the runtime looks at in a physical device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Device {
    device_type: u32,
    api_version: u32,
    storage_buffer_16bit_access: bool,
}

impl Device {
    /// An integrated (1), discrete (2) or virtual (3) GPU of Vulkan 1.2 with
    /// 16-bit storage buffers, which ggml's backend requires of a device. A
    /// software rasterizer such as lavapipe is a CPU device (4).
    fn usable(self) -> bool {
        matches!(self.device_type, 1..=3)
            && self.api_version >= VULKAN_1_2
            && self.storage_buffer_16bit_access
    }
}

/// A Vulkan 1.2 instance without enabled layers or extensions, destroyed on
/// drop. Layers the host enables implicitly still load.
struct Instance<'loader> {
    loader: &'loader Loader,
    handle: *mut c_void,
}

impl<'loader> Instance<'loader> {
    fn create(loader: &'loader Loader) -> Option<Self> {
        const NAME: *const c_char = c"skippy".as_ptr();
        let application = ApplicationInfo {
            s_type: 0, // VK_STRUCTURE_TYPE_APPLICATION_INFO
            next: std::ptr::null(),
            application_name: NAME,
            application_version: 0,
            engine_name: NAME,
            engine_version: 0,
            api_version: VULKAN_1_2,
        };
        let create = InstanceCreateInfo {
            s_type: 1, // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
            next: std::ptr::null(),
            flags: 0,
            application_info: &raw const application,
            enabled_layer_count: 0,
            enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            enabled_extension_names: std::ptr::null(),
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: `create` and what it points to outlive the call, the
        // allocator is the default one, and `handle` is a valid out pointer.
        let result = unsafe {
            (loader.create_instance)(&raw const create, std::ptr::null(), &raw mut handle)
        };
        // Built only on success: dropping an `Instance` destroys its handle.
        (result == VK_SUCCESS && !handle.is_null()).then(|| Self { loader, handle })
    }

    /// One enumeration: the device handles and whether the list is complete.
    fn enumerate(&self) -> Option<(Vec<*mut c_void>, bool)> {
        let mut count = 0;
        // SAFETY: a null device array asks only for the count.
        let result = unsafe {
            (self.loader.enumerate_physical_devices)(
                self.handle,
                &raw mut count,
                std::ptr::null_mut(),
            )
        };
        if result != VK_SUCCESS {
            return None;
        }
        if count == 0 {
            return Some((Vec::new(), true));
        }
        let mut devices = vec![std::ptr::null_mut(); usize::try_from(count).ok()?];
        // SAFETY: `devices` has room for the `count` handles passed in.
        let result = unsafe {
            (self.loader.enumerate_physical_devices)(
                self.handle,
                &raw mut count,
                devices.as_mut_ptr(),
            )
        };
        if result != VK_SUCCESS && result != VK_INCOMPLETE {
            return None;
        }
        devices.truncate(usize::try_from(count).ok()?);
        Some((devices, result == VK_SUCCESS))
    }

    /// Every device the loader enumerates. A device that appears between the
    /// count and the fetch leaves the list incomplete, so it is asked again.
    fn devices(&self) -> Option<Vec<Device>> {
        let mut handles = Vec::new();
        for _ in 0..3 {
            let (listed, complete) = self.enumerate()?;
            handles = listed;
            if complete {
                break;
            }
        }
        Some(
            handles
                .into_iter()
                .map(|device| self.device(device))
                .collect(),
        )
    }

    fn device(&self, device: *mut c_void) -> Device {
        let mut properties = PhysicalDeviceProperties {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_type: 0,
            rest: [0; 1024],
        };
        // SAFETY: `device` came from this instance's enumeration and
        // `properties` is larger than `VkPhysicalDeviceProperties`.
        unsafe {
            (self.loader.get_physical_device_properties)(device, &raw mut properties);
        };
        // The feature query is Vulkan 1.1; an older device has no answer.
        let storage_buffer_16bit_access =
            properties.api_version >= VULKAN_1_2 && self.storage_buffer_16bit_access(device);
        Device {
            device_type: properties.device_type,
            api_version: properties.api_version,
            storage_buffer_16bit_access,
        }
    }

    fn storage_buffer_16bit_access(&self, device: *mut c_void) -> bool {
        let mut vulkan11 = Vulkan11Features {
            s_type: 49, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
            next: std::ptr::null_mut(),
            storage_buffer_16bit_access: 0,
            rest: [0; 11],
        };
        let mut features = Features2 {
            s_type: 1_000_059_000, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
            next: &raw mut vulkan11,
            features: [0; 55],
        };
        // SAFETY: `device` came from this instance's enumeration, and
        // `features` chains one structure of the type its `s_type` names.
        unsafe {
            (self.loader.get_physical_device_features2)(device, &raw mut features);
        };
        vulkan11.storage_buffer_16bit_access != 0
    }
}

impl Drop for Instance<'_> {
    fn drop(&mut self) {
        // SAFETY: `handle` is a live instance, destroyed once, with the
        // default allocator it was created with.
        unsafe { (self.loader.destroy_instance)(self.handle, std::ptr::null()) };
    }
}

/// Whether `loader` is of Vulkan 1.2 and enumerates a usable GPU. A driver
/// for a card the host lacks enumerates nothing; no driver at all creates no
/// instance.
pub(super) fn has_supported_gpu(loader: &Loader) -> bool {
    loader
        .instance_version()
        .is_some_and(|version| version >= VULKAN_1_2)
        && Instance::create(loader)
            .and_then(|instance| instance.devices())
            .is_some_and(|devices| devices.into_iter().any(Device::usable))
}

#[cfg(test)]
mod tests;
