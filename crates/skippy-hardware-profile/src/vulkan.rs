//! Vulkan evidence for hosts without `vulkaninfo`.
//!
//! Desktop distributions install the Vulkan loader and Mesa's drivers by
//! default but not `vulkan-tools`, so asking only `vulkaninfo` leaves a usable
//! GPU on the CPU runtime. This reads what the loader itself would use.

#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
use std::path::{Path, PathBuf};

#[cfg(all(target_os = "linux", target_env = "gnu"))]
const DRM_CLASS: &str = "/sys/class/drm";

/// PCI vendors with hardware Vulkan drivers: Intel, AMD, NVIDIA. Server BMC
/// and virtual display adapters also register DRM cards but have none.
#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
const VULKAN_GPU_VENDORS: [&str; 3] = ["0x8086", "0x1002", "0x10de"];

/// Drivers that render on the CPU: lavapipe and SwiftShader.
#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
const SOFTWARE_DRIVERS: [&str; 2] = ["libvulkan_lvp.so", "libvk_swiftshader.so"];

/// Whether a GPU with a hardware Vulkan driver is present and the Vulkan
/// loader loads. Every part must hold: Mesa installs manifests for all
/// vendors, and the GPU alone says nothing about its driver.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(super) fn hardware_vulkan_available() -> bool {
    has_vulkan_gpu(Path::new(DRM_CLASS))
        && has_hardware_driver(&driver_manifests(&driver_search_paths(|name| {
            std::env::var_os(name).filter(|value| !value.is_empty())
        })))
        && vulkan_loader_loads()
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub(super) fn hardware_vulkan_available() -> bool {
    false
}

/// Whether `drm_class` lists a card from a vendor in [`VULKAN_GPU_VENDORS`].
#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
fn has_vulkan_gpu(drm_class: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(drm_class) else {
        return false;
    };
    entries.flatten().any(|entry| {
        // `card1-HDMI-A-1` and `renderD128` belong to `card1`.
        let name = entry.file_name();
        let is_card = name
            .to_str()
            .and_then(|name| name.strip_prefix("card"))
            .is_some_and(|index| {
                !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit())
            });
        is_card
            && std::fs::read_to_string(entry.path().join("device/vendor"))
                .is_ok_and(|vendor| VULKAN_GPU_VENDORS.contains(&vendor.trim()))
    })
}

/// The system driver search paths of the loader. `VK_DRIVER_FILES` (or the
/// older `VK_ICD_FILENAMES`) replaces them when set, as in the loader.
#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
fn driver_search_paths(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Vec<PathBuf> {
    if let Some(files) = env("VK_DRIVER_FILES").or_else(|| env("VK_ICD_FILENAMES")) {
        return std::env::split_paths(&files).collect();
    }
    let config_dirs = env("XDG_CONFIG_DIRS").unwrap_or_else(|| "/etc/xdg".into());
    let data_dirs = env("XDG_DATA_DIRS").unwrap_or_else(|| "/usr/local/share:/usr/share".into());
    std::env::split_paths(&config_dirs)
        .chain([PathBuf::from("/etc")])
        .chain(std::env::split_paths(&data_dirs))
        .map(|dir| dir.join("vulkan/icd.d"))
        .collect()
}

/// The manifest files under `paths`: a directory contributes its `.json`
/// files, a file itself.
#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
fn driver_manifests(paths: &[PathBuf]) -> Vec<PathBuf> {
    paths
        .iter()
        .flat_map(|path| match std::fs::read_dir(path) {
            Ok(entries) => entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|file| {
                    file.extension()
                        .is_some_and(|extension| extension == "json")
                })
                .collect(),
            Err(_) if path.is_file() => vec![path.clone()],
            Err(_) => Vec::new(),
        })
        .collect()
}

/// Whether a manifest names a driver other than a software rasterizer.
#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
fn has_hardware_driver(manifests: &[PathBuf]) -> bool {
    manifests.iter().any(|manifest| {
        let Ok(text) = std::fs::read_to_string(manifest) else {
            return false;
        };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
            return false;
        };
        json.pointer("/ICD/library_path")
            .and_then(serde_json::Value::as_str)
            .and_then(|library| Path::new(library).file_name())
            .and_then(|library| library.to_str())
            .is_some_and(|library| !SOFTWARE_DRIVERS.contains(&library))
    })
}

/// Whether `libvulkan.so.1` loads, as the Vulkan runtime needs it to.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn vulkan_loader_loads() -> bool {
    // SAFETY: the name is a NUL-terminated literal; RTLD_LOCAL keeps the
    // loader's symbols out of the global namespace.
    let handle = unsafe {
        libc::dlopen(
            c"libvulkan.so.1".as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        )
    };
    if handle.is_null() {
        return false;
    }
    // SAFETY: `handle` came from a successful dlopen and is closed once.
    unsafe { libc::dlclose(handle) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::fs;

    fn card(drm: &Path, name: &str, vendor: &str) {
        let device = drm.join(name).join("device");
        fs::create_dir_all(&device).unwrap();
        fs::write(device.join("vendor"), format!("{vendor}\n")).unwrap();
    }

    fn manifest(dir: &Path, name: &str, library: &str) -> PathBuf {
        fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        let json = serde_json::json!({
            "file_format_version": "1.0.1",
            "ICD": { "library_path": library, "api_version": "1.4.354" }
        });
        fs::write(&path, json.to_string()).unwrap();
        path
    }

    #[test]
    fn a_gpu_card_from_a_vulkan_vendor_counts() {
        for vendor in VULKAN_GPU_VENDORS {
            let drm = tempfile::tempdir().unwrap();
            card(drm.path(), "card1", vendor);
            assert!(has_vulkan_gpu(drm.path()), "{vendor}");
        }
    }

    #[test]
    fn bmc_and_virtual_display_cards_do_not_count() {
        let drm = tempfile::tempdir().unwrap();
        card(drm.path(), "card0", "0x1a03"); // ASPEED BMC
        card(drm.path(), "card1", "0x1af4"); // virtio-gpu
        assert!(!has_vulkan_gpu(drm.path()));
    }

    #[test]
    fn connectors_and_render_nodes_are_not_cards() {
        let drm = tempfile::tempdir().unwrap();
        card(drm.path(), "card1-HDMI-A-1", "0x8086");
        card(drm.path(), "renderD128", "0x8086");
        assert!(!has_vulkan_gpu(drm.path()));
    }

    #[test]
    fn a_missing_drm_class_has_no_gpu() {
        let drm = tempfile::tempdir().unwrap();
        assert!(!has_vulkan_gpu(&drm.path().join("missing")));
    }

    #[test]
    fn a_hardware_driver_manifest_counts() {
        let dir = tempfile::tempdir().unwrap();
        manifest(dir.path(), "lvp_icd.json", "libvulkan_lvp.so");
        manifest(dir.path(), "intel_icd.json", "/usr/lib/libvulkan_intel.so");
        assert!(has_hardware_driver(&driver_manifests(&[dir
            .path()
            .to_path_buf()])));
    }

    #[test]
    fn software_rasterizers_alone_do_not_count() {
        let dir = tempfile::tempdir().unwrap();
        manifest(dir.path(), "lvp_icd.json", "/usr/lib/libvulkan_lvp.so");
        manifest(dir.path(), "swiftshader.json", "libvk_swiftshader.so");
        assert!(!has_hardware_driver(&driver_manifests(&[dir
            .path()
            .to_path_buf()])));
    }

    #[test]
    fn unreadable_or_foreign_manifests_do_not_count() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("broken.json"), "{").unwrap();
        fs::write(dir.path().join("layer.json"), r#"{"layer":{"name":"x"}}"#).unwrap();
        fs::write(dir.path().join("intel_icd.txt"), "libvulkan_intel.so").unwrap();
        assert!(!has_hardware_driver(&driver_manifests(&[dir
            .path()
            .to_path_buf()])));
    }

    #[test]
    fn explicit_driver_files_replace_the_default_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let file = manifest(dir.path(), "radeon_icd.json", "libvulkan_radeon.so");
        let other = dir.path().join("more");
        let joined = std::env::join_paths([&file, &other]).unwrap();
        let env = |name: &str| (name == "VK_ICD_FILENAMES").then(|| joined.clone());
        let paths = driver_search_paths(env);
        assert_eq!(paths, vec![file.clone(), other]);
        assert_eq!(driver_manifests(&paths), vec![file]);
    }

    #[test]
    fn vk_driver_files_wins_over_vk_icd_filenames() {
        let env = |name: &str| match name {
            "VK_DRIVER_FILES" => Some(OsString::from("/new.json")),
            "VK_ICD_FILENAMES" => Some(OsString::from("/old.json")),
            _ => None,
        };
        assert_eq!(driver_search_paths(env), vec![PathBuf::from("/new.json")]);
    }

    #[test]
    fn default_dirs_follow_the_xdg_variables() {
        let unset = |_: &str| None;
        assert_eq!(
            driver_search_paths(unset),
            [
                "/etc/xdg/vulkan/icd.d",
                "/etc/vulkan/icd.d",
                "/usr/local/share/vulkan/icd.d",
                "/usr/share/vulkan/icd.d"
            ]
            .map(PathBuf::from)
        );
        let env = |name: &str| match name {
            "XDG_DATA_DIRS" => Some(OsString::from("/run/opengl-driver/share")),
            _ => None,
        };
        assert_eq!(
            driver_search_paths(env).last(),
            Some(&PathBuf::from("/run/opengl-driver/share/vulkan/icd.d"))
        );
    }
}
