//! Compile-time ABI signature parity checks against `crate::bindings`.
//!
//! Dynamic loaders resolve native entry points into facade `extern "C"`
//! function pointers whose pointer parameters use `Opaque` (`c_void`) or
//! matching `#[repr(C)]` integer types. The traits and helpers here type-check
//! every facade signature against its bindgen declaration inside an
//! unmonomorphized generic context so any upstream signature drift fails at
//! compile time without emitting undefined symbol relocations in
//! `dynamic-runtime` builds.

use crate::{Opaque, bindings};

mod sealed {
    pub trait Sealed {}
}

/// Proves a facade FFI type `Self` matches native bindgen type `Native` in
/// representation and pointer constness.
pub trait AbiType<Native>: sealed::Sealed {}

impl<T> sealed::Sealed for T {}
impl<T> AbiType<T> for T {}

impl AbiType<*mut bindings::llama::llama_context> for *mut Opaque {}
impl AbiType<*const bindings::llama::llama_context> for *const Opaque {}
impl AbiType<*mut bindings::llama::llama_model> for *mut Opaque {}
impl AbiType<*const bindings::llama::llama_model> for *const Opaque {}
impl AbiType<*const bindings::llama::llama_vocab> for *const Opaque {}
impl AbiType<bindings::llama::llama_memory_t> for *mut Opaque {}
impl AbiType<bindings::llama::ggml_backend_dev_t> for *mut Opaque {}
impl AbiType<*const bindings::mtmd::mtmd_input_chunk> for *const Opaque {}
impl AbiType<*const bindings::mtmd::mtmd_image_tokens> for *const Opaque {}
impl AbiType<*mut bindings::mtmd::llama_context> for *mut Opaque {}
impl AbiType<*const bindings::mtmd::llama_model> for *const Opaque {}

// `llama_rope_type` is `#[repr(i32)]`; returning raw `i32` avoids Rust enum
// UB if an upstream runtime emits an unrecognized variant over dynamic FFI.
const _: () = assert!(
    std::mem::size_of::<bindings::llama::llama_rope_type>() == std::mem::size_of::<i32>()
        && std::mem::align_of::<bindings::llama::llama_rope_type>() == std::mem::align_of::<i32>()
);
impl AbiType<bindings::llama::llama_rope_type> for i32 {}

/// Proves facade function-pointer type `Self` matches a native `extern "C"`
/// bindgen function-pointer type `NativeFnPtr` in arity, calling convention,
/// argument types, and return type.
pub trait CompatSig<NativeFnPtr> {}

macro_rules! impl_compat_sig {
    ($($f_arg:ident : $n_arg:ident),*) => {
        impl<FRet, NRet $(, $f_arg, $n_arg)*> CompatSig<unsafe extern "C" fn($($n_arg),*) -> NRet>
            for unsafe extern "C" fn($($f_arg),*) -> FRet
        where
            FRet: AbiType<NRet>,
            $($f_arg: AbiType<$n_arg>,)*
        {}
    };
}

impl_compat_sig!();
impl_compat_sig!(F0: N0);
impl_compat_sig!(F0: N0, F1: N1);
impl_compat_sig!(F0: N0, F1: N1, F2: N2);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3, F4: N4);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3, F4: N4, F5: N5);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3, F4: N4, F5: N5, F6: N6);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3, F4: N4, F5: N5, F6: N6, F7: N7);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3, F4: N4, F5: N5, F6: N6, F7: N7, F8: N8);
impl_compat_sig!(F0: N0, F1: N1, F2: N2, F3: N3, F4: N4, F5: N5, F6: N6, F7: N7, F8: N8, F9: N9);

#[allow(dead_code)]
pub fn verify_0<Facade, NRet>(_native: unsafe extern "C" fn() -> NRet)
where
    Facade: CompatSig<unsafe extern "C" fn() -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_1<Facade, N0, NRet>(_native: unsafe extern "C" fn(N0) -> NRet)
where
    Facade: CompatSig<unsafe extern "C" fn(N0) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_2<Facade, N0, N1, NRet>(_native: unsafe extern "C" fn(N0, N1) -> NRet)
where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_3<Facade, N0, N1, N2, NRet>(_native: unsafe extern "C" fn(N0, N1, N2) -> NRet)
where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_4<Facade, N0, N1, N2, N3, NRet>(_native: unsafe extern "C" fn(N0, N1, N2, N3) -> NRet)
where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_5<Facade, N0, N1, N2, N3, N4, NRet>(
    _native: unsafe extern "C" fn(N0, N1, N2, N3, N4) -> NRet,
) where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3, N4) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_6<Facade, N0, N1, N2, N3, N4, N5, NRet>(
    _native: unsafe extern "C" fn(N0, N1, N2, N3, N4, N5) -> NRet,
) where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3, N4, N5) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_7<Facade, N0, N1, N2, N3, N4, N5, N6, NRet>(
    _native: unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6) -> NRet,
) where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_8<Facade, N0, N1, N2, N3, N4, N5, N6, N7, NRet>(
    _native: unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6, N7) -> NRet,
) where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6, N7) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_9<Facade, N0, N1, N2, N3, N4, N5, N6, N7, N8, NRet>(
    _native: unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6, N7, N8) -> NRet,
) where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6, N7, N8) -> NRet>,
{
}

#[allow(dead_code)]
pub fn verify_10<Facade, N0, N1, N2, N3, N4, N5, N6, N7, N8, N9, NRet>(
    _native: unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6, N7, N8, N9) -> NRet,
) where
    Facade: CompatSig<unsafe extern "C" fn(N0, N1, N2, N3, N4, N5, N6, N7, N8, N9) -> NRet>,
{
}

/// Type-check `facade_fn` against `native_sym` inside an unmonomorphized
/// generic function so any upstream signature drift is a compile error with
/// zero linker symbol references.
#[allow(unused_macros)]
macro_rules! verify_native_fn_ty {
    ($facade_fn:ty, $native_sym:path,) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_0::<$facade_fn, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_1::<$facade_fn, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_2::<$facade_fn, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_3::<$facade_fn, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_4::<$facade_fn, _, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt $a4:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_5::<$facade_fn, _, _, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt $a4:tt $a5:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_6::<$facade_fn, _, _, _, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt $a4:tt $a5:tt $a6:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_7::<$facade_fn, _, _, _, _, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt $a4:tt $a5:tt $a6:tt $a7:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_8::<$facade_fn, _, _, _, _, _, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt $a4:tt $a5:tt $a6:tt $a7:tt $a8:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_9::<$facade_fn, _, _, _, _, _, _, _, _, _, _>($native_sym);
        }
    }};
    ($facade_fn:ty, $native_sym:path, $a0:tt $a1:tt $a2:tt $a3:tt $a4:tt $a5:tt $a6:tt $a7:tt $a8:tt $a9:tt) => {{
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            $crate::abi_sig::verify_10::<$facade_fn, _, _, _, _, _, _, _, _, _, _, _>($native_sym);
        }
    }};
}

#[allow(unused_imports)]
pub(crate) use verify_native_fn_ty;
