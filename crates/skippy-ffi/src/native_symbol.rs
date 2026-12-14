//! The native functions a feature family needs, which the capability probe
//! asks about by name.
//!
//! A dynamic runtime answers through its loader. A static one answers from a
//! direct reference to each function, so the linker keeps it and a missing
//! one fails the link. Asking `dlsym` instead finds nothing on Linux, whose
//! executables export none of their own symbols, and turns every family off.

/// A function a feature family needs.
#[derive(Clone, Copy, Debug)]
pub struct NativeSymbol {
    name: &'static [u8],
    #[cfg(not(feature = "dynamic-runtime"))]
    linked: *const std::ffi::c_void,
}

impl NativeSymbol {
    /// The NUL-terminated symbol name.
    pub const fn name(&self) -> &'static [u8] {
        self.name
    }

    /// Whether the runtime has this function.
    ///
    /// # Panics
    ///
    /// In a dynamic build, if no native runtime library has been loaded yet.
    pub fn present(&self) -> bool {
        #[cfg(feature = "dynamic-runtime")]
        {
            crate::dynamic::symbol_present(self.name)
        }
        #[cfg(not(feature = "dynamic-runtime"))]
        {
            // Read at run time, so the reference, and the link it forces, stay.
            !std::hint::black_box(self.linked).is_null()
        }
    }
}

macro_rules! native_symbols {
    ($($constant:ident = $function:ident,)*) => {
        $(
            pub const $constant: NativeSymbol = NativeSymbol {
                name: concat!(stringify!($function), "\0").as_bytes(),
                #[cfg(not(feature = "dynamic-runtime"))]
                linked: crate::static_bindings::$function as *const std::ffi::c_void,
            };
        )*
    };
}

native_symbols! {
    LLAMA_MODEL_LOAD_FROM_FILE_STAGE = llama_model_load_from_file_stage,
    LLAMA_MODEL_LOAD_FROM_PARTS_STAGE = llama_model_load_from_parts_stage,
    LLAMA_INIT_FROM_MODEL_STAGE = llama_init_from_model_stage,
    LLAMA_SET_RUNTIME_EVENT_CALLBACK = llama_set_runtime_event_callback,
    LLAMA_CLEAR_RUNTIME_EVENT_CALLBACK = llama_clear_runtime_event_callback,
    LLAMA_EMIT_RUNTIME_EVENT_V1 = llama_emit_runtime_event_v1,
}
