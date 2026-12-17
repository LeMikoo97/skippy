#![cfg(feature = "dynamic-native-runtime")]

#[test]
fn backend_devices_return_error_when_dynamic_runtime_is_not_loaded() {
    assert!(!skippy_runtime::native_runtime_loaded());

    let traced = skippy_runtime::backend_devices()
        .expect_err("traced query should fail without a loaded runtime");
    assert!(traced.to_string().contains("not been loaded"), "{traced}");

    let untraced = skippy_runtime::backend_devices_untraced()
        .expect_err("untraced query should fail without a loaded runtime");
    assert!(
        untraced.to_string().contains("not been loaded"),
        "{untraced}"
    );
}
