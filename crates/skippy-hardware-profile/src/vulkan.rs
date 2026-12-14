//! Vulkan evidence for hosts without `vulkaninfo`.
//!
//! Desktop distributions install the Vulkan loader and Mesa's drivers by
//! default but not `vulkan-tools`, so asking only `vulkaninfo` leaves a usable
//! GPU on the CPU runtime. This asks the loader which devices it has, so the
//! loader's own driver search paths, overrides and filters apply.

/// Whether the Vulkan loader enumerates a GPU. Asked once per process: the
/// answer loads the host's drivers, and several surveys can run at once.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(super) fn hardware_vulkan_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        loader::Loader::open()
            .and_then(|loader| loader::device_types(&loader))
            .is_some_and(|types| types.iter().any(|device_type| device_type.is_gpu()))
    })
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub(super) fn hardware_vulkan_available() -> bool {
    false
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod loader {
    use std::ffi::{CStr, c_char, c_void};

    const VK_SUCCESS: i32 = 0;
    const VK_INCOMPLETE: i32 = 5;

    /// A `VkPhysicalDeviceType`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct DeviceType(u32);

    impl DeviceType {
        /// Integrated (1), discrete (2) or virtual (3) GPU; not "other" (0)
        /// and not a CPU rasterizer such as lavapipe (4).
        pub(super) fn is_gpu(self) -> bool {
            matches!(self.0, 1..=3)
        }
    }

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
    pub(super) struct InstanceCreateInfo {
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
    pub(super) struct PhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        rest: [u8; 1024],
    }

    type CreateInstance = unsafe extern "system" fn(
        *const InstanceCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> i32;
    type DestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);
    type EnumeratePhysicalDevices =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type GetPhysicalDeviceProperties =
        unsafe extern "system" fn(*mut c_void, *mut PhysicalDeviceProperties);

    /// The loader's entry points this probe calls.
    pub(super) struct Loader {
        create_instance: CreateInstance,
        destroy_instance: DestroyInstance,
        enumerate_physical_devices: EnumeratePhysicalDevices,
        get_physical_device_properties: GetPhysicalDeviceProperties,
    }

    impl Loader {
        /// Loads `libvulkan.so.1`, the library the Vulkan runtime links. It is
        /// never unloaded: that gains nothing, and the runtime loads it again.
        pub(super) fn open() -> Option<Self> {
            // SAFETY: the name is a NUL-terminated literal; RTLD_LOCAL keeps
            // the loader's symbols out of the global namespace.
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
            let create_instance = symbol(c"vkCreateInstance")?;
            let destroy_instance = symbol(c"vkDestroyInstance")?;
            let enumerate_physical_devices = symbol(c"vkEnumeratePhysicalDevices")?;
            let get_physical_device_properties = symbol(c"vkGetPhysicalDeviceProperties")?;
            Some(Self {
                // SAFETY: Vulkan 1.0 defines each symbol with the signature
                // of the type it is cast to here.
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
            })
        }
    }

    /// A Vulkan 1.0 instance without layers or extensions, destroyed on drop.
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
                api_version: 1 << 22, // VK_API_VERSION_1_0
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

        fn device_types(&self) -> Option<Vec<DeviceType>> {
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
                return Some(Vec::new());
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
            Some(
                devices
                    .into_iter()
                    .map(|device| self.device_type(device))
                    .collect(),
            )
        }

        fn device_type(&self, device: *mut c_void) -> DeviceType {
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
            DeviceType(properties.device_type)
        }
    }

    impl Drop for Instance<'_> {
        fn drop(&mut self) {
            // SAFETY: `handle` is a live instance, destroyed once, with the
            // default allocator it was created with.
            unsafe { (self.loader.destroy_instance)(self.handle, std::ptr::null()) };
        }
    }

    /// The type of every device `loader` enumerates, or `None` when it cannot
    /// create an instance (no driver at all, for example).
    pub(super) fn device_types(loader: &Loader) -> Option<Vec<DeviceType>> {
        Instance::create(loader)?.device_types()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::cell::{Cell, RefCell};

        const OTHER: u32 = 0;
        const INTEGRATED: u32 = 1;
        const DISCRETE: u32 = 2;
        const VIRTUAL: u32 = 3;
        const CPU: u32 = 4;
        const VK_ERROR_INCOMPATIBLE_DRIVER: i32 = -9;

        thread_local! {
            /// What the fake driver has: the type of each device.
            static DEVICES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            static CREATE_RESULT: Cell<i32> = const { Cell::new(VK_SUCCESS) };
            /// A driver that reports success without an instance.
            static NULL_INSTANCE: Cell<bool> = const { Cell::new(false) };
            /// Devices that appear between the count and the fetch.
            static LATE_DEVICES: Cell<u32> = const { Cell::new(0) };
            static CREATED: Cell<u32> = const { Cell::new(0) };
            static DESTROYED: Cell<u32> = const { Cell::new(0) };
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
            assert_eq!(application.api_version, 0x0040_0000, "Vulkan 1.0");
            assert_eq!(
                (create.enabled_layer_count, create.enabled_extension_count),
                (0, 0)
            );
            let result = CREATE_RESULT.get();
            if result == VK_SUCCESS && !NULL_INSTANCE.get() {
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
            let available = u32::try_from(DEVICES.with_borrow(Vec::len)).expect("few devices");
            if devices.is_null() {
                // SAFETY: the caller passes a valid count pointer.
                unsafe { count.write(available - LATE_DEVICES.get()) };
                return VK_SUCCESS;
            }
            // SAFETY: as above.
            let room = unsafe { count.read() };
            let written = room.min(available);
            for index in 0..written {
                // Device handles are 1-based indexes into DEVICES.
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

        unsafe extern "system" fn get_physical_device_properties(
            device: *mut c_void,
            properties: *mut PhysicalDeviceProperties,
        ) {
            let device_type = DEVICES.with_borrow(|devices| devices[device.addr() - 1]);
            // SAFETY: the caller passes a valid properties pointer.
            unsafe { (*properties).device_type = device_type };
        }

        /// The probe's answer for a host whose driver exposes `devices`.
        fn probe(devices: &[u32]) -> Option<Vec<DeviceType>> {
            DEVICES.set(devices.to_vec());
            CREATED.set(0);
            DESTROYED.set(0);
            let types = device_types(&Loader {
                create_instance,
                destroy_instance,
                enumerate_physical_devices,
                get_physical_device_properties,
            });
            assert_eq!(
                CREATED.get(),
                DESTROYED.get(),
                "every instance is destroyed"
            );
            types
        }

        fn has_gpu(devices: &[u32]) -> bool {
            probe(devices).is_some_and(|types| types.iter().any(|device_type| device_type.is_gpu()))
        }

        #[test]
        fn a_gpu_among_the_devices_counts() {
            for gpu in [INTEGRATED, DISCRETE, VIRTUAL] {
                assert!(has_gpu(&[gpu]), "{gpu}");
                assert!(has_gpu(&[CPU, gpu]), "{gpu}");
            }
        }

        #[test]
        fn software_rasterizers_alone_do_not_count() {
            assert!(!has_gpu(&[CPU]));
            assert!(!has_gpu(&[CPU, OTHER]));
        }

        #[test]
        fn a_driver_for_a_card_the_host_lacks_has_no_gpu() {
            // A Radeon manifest on an Intel-only host: the instance exists
            // but enumerates no device.
            assert_eq!(probe(&[]), Some(Vec::new()));
            assert!(!has_gpu(&[]));
        }

        #[test]
        fn no_usable_driver_has_no_gpu() {
            CREATE_RESULT.set(VK_ERROR_INCOMPATIBLE_DRIVER);
            let types = probe(&[DISCRETE]);
            CREATE_RESULT.set(VK_SUCCESS);
            assert_eq!(types, None);
            assert_eq!(CREATED.get(), 0);
        }

        #[test]
        fn success_without_an_instance_has_no_gpu() {
            NULL_INSTANCE.set(true);
            let types = probe(&[DISCRETE]);
            NULL_INSTANCE.set(false);
            assert_eq!(types, None);
        }

        #[test]
        fn devices_appearing_during_enumeration_are_cut_to_the_first_count() {
            LATE_DEVICES.set(1);
            let types = probe(&[CPU, DISCRETE]);
            LATE_DEVICES.set(0);
            assert_eq!(types, Some(vec![DeviceType(CPU)]));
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
        }
    }
}
