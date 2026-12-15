//! Whether the host has a Vulkan runtime can use.
//!
//! `vulkaninfo` answers when it is installed. Desktop distributions install
//! the Vulkan loader and Mesa's drivers by default but not `vulkan-tools`, so
//! without it the loader itself is asked, on Linux with glibc.

#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
mod deadline;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod loader;

use std::ffi::{OsStr, OsString};

/// What `SKIPPY_VULKAN_AVAILABLE` declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Declared {
    Available,
    /// Vulkan is not declared, and the loader is not to be asked.
    NoLoader,
    Unset,
}

impl Declared {
    fn parse(value: Option<&str>) -> Self {
        let is = |digit: &str, word: &str| {
            value.is_some_and(|value| value == digit || value.eq_ignore_ascii_case(word))
        };
        if is("1", "true") {
            Self::Available
        } else if is("0", "false") {
            Self::NoLoader
        } else {
            Self::Unset
        }
    }
}

/// Whether Vulkan counts as available on this host.
pub(super) fn available(api_version_declared: bool) -> bool {
    let declared = std::env::var("SKIPPY_VULKAN_AVAILABLE").ok();
    decide(
        Declared::parse(declared.as_deref()),
        api_version_declared,
        || {
            crate::probe::output(std::process::Command::new("vulkaninfo").arg("--summary"))
                .is_ok_and(|output| {
                    output.status.success() && str::from_utf8(&output.stdout).is_ok()
                })
        },
        || program_on_path("vulkaninfo", &search_path(std::env::var_os("PATH"))),
        loader_has_gpu,
    )
}

/// Declared by the environment, else by `vulkaninfo`, else by the `loader`.
///
/// The loader runs the host's drivers in this process, so it is asked only
/// when `vulkaninfo` is not installed: a tool that is there but failed, hung
/// or was cancelled says to leave those drivers alone.
fn decide(
    declared: Declared,
    api_version_declared: bool,
    vulkaninfo_ran: impl FnOnce() -> bool,
    vulkaninfo_installed: impl FnOnce() -> bool,
    loader: impl FnOnce() -> bool,
) -> bool {
    if declared == Declared::Available || api_version_declared || vulkaninfo_ran() {
        return true;
    }
    declared != Declared::NoLoader && !vulkaninfo_installed() && loader()
}

/// Where a program is looked for: without `PATH`, in the directories the C
/// library then searches, so an installed `vulkaninfo` is not taken for missing.
fn search_path(path: Option<OsString>) -> OsString {
    path.unwrap_or_else(|| "/bin:/usr/bin".into())
}

/// Whether a file named `program` is in a directory of `path`.
fn program_on_path(program: &str, path: &OsStr) -> bool {
    std::env::split_paths(path).any(|dir| dir.join(program).is_file())
}

/// How long the loader may take. It usually answers within a second; a
/// driver that hangs must not hold up runtime discovery for good.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const LOADER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Whether the Vulkan loader has a GPU the Vulkan runtime accepts. Asked once
/// per process, on its own thread: several surveys can run at once, and the
/// answer loads the host's drivers.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn loader_has_gpu() -> bool {
    static PROBE: deadline::Within = deadline::Within::new();
    PROBE.ask(LOADER_TIMEOUT, crate::probe::is_cancelled, || {
        loader::Loader::open().is_some_and(|loader| loader::has_supported_gpu(&loader))
    })
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn loader_has_gpu() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unasked() -> bool {
        panic!("asked although an earlier answer decided")
    }

    #[test]
    fn the_variable_declares_vulkan_on_off_or_nothing() {
        for on in ["1", "true", "TRUE"] {
            assert_eq!(Declared::parse(Some(on)), Declared::Available);
        }
        for off in ["0", "false", "False"] {
            assert_eq!(Declared::parse(Some(off)), Declared::NoLoader);
        }
        for unset in [None, Some(""), Some("yes"), Some("2")] {
            assert_eq!(Declared::parse(unset), Declared::Unset);
        }
    }

    #[test]
    fn a_declared_vulkan_asks_neither_the_tool_nor_the_loader() {
        assert!(decide(
            Declared::Available,
            false,
            unasked,
            unasked,
            unasked
        ));
        assert!(decide(Declared::Unset, true, unasked, unasked, unasked));
        assert!(decide(Declared::NoLoader, true, unasked, unasked, unasked));
    }

    #[test]
    fn a_vulkaninfo_that_runs_decides_alone() {
        assert!(decide(Declared::Unset, false, || true, unasked, unasked));
        assert!(decide(Declared::NoLoader, false, || true, unasked, unasked));
    }

    #[test]
    fn an_installed_vulkaninfo_that_failed_keeps_the_loader_out() {
        assert!(!decide(Declared::Unset, false, || false, || true, unasked));
    }

    #[test]
    fn the_loader_answers_when_vulkaninfo_is_not_installed() {
        assert!(decide(Declared::Unset, false, || false, || false, || true));
        assert!(!decide(
            Declared::Unset,
            false,
            || false,
            || false,
            || false
        ));
    }

    #[test]
    fn declaring_vulkan_off_keeps_the_loader_out() {
        assert!(!decide(
            Declared::NoLoader,
            false,
            || false,
            unasked,
            unasked
        ));
    }

    #[test]
    fn a_program_is_on_the_path_when_a_directory_holds_it() {
        let empty = tempfile::tempdir().unwrap();
        let tools = tempfile::tempdir().unwrap();
        std::fs::write(tools.path().join("vulkaninfo"), "").unwrap();
        std::fs::create_dir(empty.path().join("vulkaninfo")).unwrap();
        let path = |dirs: &[&std::path::Path]| std::env::join_paths(dirs).unwrap();

        assert!(program_on_path(
            "vulkaninfo",
            &path(&[empty.path(), tools.path()])
        ));
        // A directory of that name is not the program.
        assert!(!program_on_path("vulkaninfo", &path(&[empty.path()])));
        assert!(!program_on_path("vulkaninfo", OsStr::new("")));
    }

    #[test]
    fn without_a_path_the_default_directories_are_searched() {
        assert_eq!(search_path(None), "/bin:/usr/bin");
        assert_eq!(search_path(Some("/opt/bin".into())), "/opt/bin");
        assert_eq!(search_path(Some("".into())), "");
    }
}
