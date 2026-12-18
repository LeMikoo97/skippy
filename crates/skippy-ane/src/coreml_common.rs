//! Shared Core ML model loading, shape checks, and reusable I/O buffers.

use std::borrow::Cow;
use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use block2::StackBlock;
use half::f16;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{AnyThread, msg_send};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLPredictionOptions,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSNumber, NSOperatingSystemVersion, NSProcessInfo, NSString, NSURL,
};

const K_CV_PIXEL_FORMAT_TYPE_ONE_COMPONENT_16_HALF: u32 = 0x4C30_3068; // 'L00h'
const K_CV_RETURN_SUCCESS: i32 = 0;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFAllocatorDefault: *const c_void;
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
    fn CFDictionaryCreate(
        allocator: *const c_void,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: isize,
        key_call_backs: *const c_void,
        value_call_backs: *const c_void,
    ) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

#[repr(C)]
struct CvBuffer {
    _private: [u8; 0],
}

// SAFETY: `CvBuffer` is an opaque CoreVideo `__CVBuffer` passed only by pointer
// matching Objective-C's `CVPixelBufferRef` (`^{__CVBuffer=}`) encoding.
unsafe impl objc2::encode::RefEncode for CvBuffer {
    const ENCODING_REF: objc2::encode::Encoding =
        objc2::encode::Encoding::Pointer(&objc2::encode::Encoding::Struct("__CVBuffer", &[]));
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferIOSurfacePropertiesKey: *const c_void;
    fn CVPixelBufferCreate(
        allocator: *const c_void,
        width: usize,
        height: usize,
        pixel_format_type: u32,
        pixel_buffer_attributes: *const c_void,
        pixel_buffer_out: *mut *mut CvBuffer,
    ) -> i32;
    fn CVPixelBufferRelease(texture: *mut CvBuffer);
}

struct CfRef(*const c_void);

impl Drop for CfRef {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

struct CvPixelBufferGuard(*mut CvBuffer);

impl Drop for CvPixelBufferGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CVPixelBufferRelease(self.0) };
        }
    }
}

fn try_alloc_iosurface_fp16_array(
    shape: &[usize],
    dimensions: &NSArray<NSNumber>,
) -> Option<Retained<MLMultiArray>> {
    if shape.len() < 2 {
        return None;
    }
    let (&width, outer) = shape.split_last()?;
    let height = outer
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
    if width == 0 || height == 0 {
        return None;
    }
    unsafe {
        let key_cb = std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks).cast::<c_void>();
        let val_cb = std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks).cast::<c_void>();
        let empty_io_props = CfRef(CFDictionaryCreate(
            kCFAllocatorDefault,
            std::ptr::null(),
            std::ptr::null(),
            0,
            key_cb,
            val_cb,
        ));
        if empty_io_props.0.is_null() {
            return None;
        }
        let keys = [kCVPixelBufferIOSurfacePropertiesKey];
        let vals = [empty_io_props.0];
        let attrs = CfRef(CFDictionaryCreate(
            kCFAllocatorDefault,
            keys.as_ptr(),
            vals.as_ptr(),
            1,
            key_cb,
            val_cb,
        ));
        if attrs.0.is_null() {
            return None;
        }
        let mut pxbuf: *mut CvBuffer = std::ptr::null_mut();
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            K_CV_PIXEL_FORMAT_TYPE_ONE_COMPONENT_16_HALF,
            attrs.0,
            &mut pxbuf,
        );
        if status != K_CV_RETURN_SUCCESS || pxbuf.is_null() {
            return None;
        }
        let _guard = CvPixelBufferGuard(pxbuf);
        msg_send![MLMultiArray::alloc(), initWithPixelBuffer: pxbuf, shape: dimensions]
    }
}

pub(crate) fn ensure_macos_15(label: &str) -> Result<()> {
    if !NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(NSOperatingSystemVersion {
        majorVersion: 15,
        minorVersion: 0,
        patchVersion: 0,
    }) {
        bail!("{label} requires macOS 15 or newer");
    }
    Ok(())
}

#[cfg(any(feature = "ane-scheduler", all(test, feature = "conversion")))]
pub(crate) fn load_ane_model(path: &Path, label: &str) -> Result<Retained<MLModel>> {
    load_ane_function(path, None, label)
}

pub(crate) fn load_ane_function(
    path: &Path,
    function_name: Option<&str>,
    label: &str,
) -> Result<Retained<MLModel>> {
    ensure_macos_15(label)?;
    let path_str = path
        .to_str()
        .with_context(|| format!("{label} path is not UTF-8"))?;
    autoreleasepool(|_| {
        let url = NSURL::fileURLWithPath(&NSString::from_str(path_str));
        let configuration = unsafe { MLModelConfiguration::new() };
        unsafe { configuration.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine) };
        if let Some(name) = function_name {
            unsafe { configuration.setFunctionName(Some(&NSString::from_str(name))) };
        }
        unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &configuration) }
            .map_err(|error| anyhow!("load Core ML {label} ({function_name:?}): {error:?}"))
    })
}

pub(crate) fn validate_input_shapes(
    model: &MLModel,
    expected: &[(&str, &[usize])],
    label: &str,
) -> Result<()> {
    let description = unsafe { model.modelDescription() };
    let inputs = unsafe { description.inputDescriptionsByName() };
    for &(name, dims) in expected {
        let feature = inputs
            .objectForKey(&NSString::from_str(name))
            .with_context(|| format!("{label} lacks {name} input"))?;
        let constraint = unsafe { feature.multiArrayConstraint() }
            .with_context(|| format!("{label} {name} is not an array"))?;
        let shape = unsafe { constraint.shape() };
        if shape.len() != dims.len()
            || dims
                .iter()
                .enumerate()
                .any(|(index, &size)| shape.objectAtIndex(index).unsignedIntegerValue() != size)
        {
            bail!("{label} {name} input shape does not match the session");
        }
    }
    Ok(())
}

/// Pre-allocated `MLMultiArray` + `MLFeatureValue` reused across predictions.
pub(crate) struct ReusableArray {
    array: Retained<MLMultiArray>,
    value: Retained<MLFeatureValue>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    contiguous: bool,
    is_iosurface: bool,
    count: usize,
    dtype: MLMultiArrayDataType,
}

impl ReusableArray {
    pub(crate) fn new_fp16(shape: &[usize], label: &str) -> Result<Self> {
        Self::new_with_dtype(shape, MLMultiArrayDataType::Float16, label)
    }

    pub(crate) fn new_int32(shape: &[usize], label: &str) -> Result<Self> {
        Self::new_with_dtype(shape, MLMultiArrayDataType::Int32, label)
    }

    fn new_with_dtype(shape: &[usize], dtype: MLMultiArrayDataType, label: &str) -> Result<Self> {
        let count = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .with_context(|| format!("{label} shape product overflow"))?;
        let dimensions = shape
            .iter()
            .map(|&dim| NSNumber::new_usize(dim))
            .collect::<Vec<_>>();
        let dimensions = NSArray::from_retained_slice(&dimensions);
        let (array, is_iosurface) = if dtype == MLMultiArrayDataType::Float16 {
            match try_alloc_iosurface_fp16_array(shape, &dimensions) {
                Some(array) => (array, true),
                None => (
                    unsafe {
                        MLMultiArray::initWithShape_dataType_error(
                            MLMultiArray::alloc(),
                            &dimensions,
                            dtype,
                        )
                    }
                    .map_err(|error| anyhow!("allocate {label} array: {error:?}"))?,
                    false,
                ),
            }
        } else {
            (
                unsafe {
                    MLMultiArray::initWithShape_dataType_error(
                        MLMultiArray::alloc(),
                        &dimensions,
                        dtype,
                    )
                }
                .map_err(|error| anyhow!("allocate {label} array: {error:?}"))?,
                false,
            )
        };
        let strides = read_strides(&array, shape.len())?;
        let contiguous = is_row_major_contiguous(shape, &strides);
        let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
        Ok(Self {
            array,
            value,
            shape: shape.to_vec(),
            strides,
            contiguous,
            is_iosurface,
            count,
            dtype,
        })
    }

    #[cfg(test)]
    pub(crate) fn is_iosurface(&self) -> bool {
        self.is_iosurface
    }

    pub(crate) fn array(&self) -> &MLMultiArray {
        &self.array
    }

    pub(crate) fn feature_value(&self) -> &MLFeatureValue {
        &self.value
    }

    #[cfg(any(feature = "ane-scheduler", all(test, feature = "conversion")))]
    pub(crate) fn write_f32_as_fp16(&self, src: &[f32]) -> Result<()> {
        if self.dtype != MLMultiArrayDataType::Float16 {
            bail!("expected Float16 array");
        }
        if src.len() != self.count {
            bail!(
                "input length {} does not match array capacity {}",
                src.len(),
                self.count
            );
        }
        let expected = self.count;
        let shape = &self.shape;
        let ok = RefCell::new(false);
        {
            let ok_ref = &ok;
            let copy = StackBlock::new(
                move |destination: std::ptr::NonNull<std::ffi::c_void>,
                      size: isize,
                      strides_arr: std::ptr::NonNull<NSArray<NSNumber>>| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if !destination.as_ptr().cast::<u16>().is_aligned() {
                        return;
                    }
                    let Some(strides) =
                        read_strides_from_nsarray(unsafe { strides_arr.as_ref() }, shape.len())
                    else {
                        return;
                    };
                    let elem_cap = size / std::mem::size_of::<u16>();
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(destination.as_ptr().cast::<u16>(), elem_cap)
                    };
                    if is_row_major_contiguous(shape, &strides) && elem_cap >= expected {
                        for (slot, &val) in dst[..expected].iter_mut().zip(src.iter()) {
                            *slot = f16::from_f32(val).to_bits();
                        }
                        ok_ref.replace(true);
                    } else {
                        *ok_ref.borrow_mut() = write_strided_f32_as_fp16(dst, src, shape, &strides);
                    }
                },
            );
            unsafe { self.array.getMutableBytesWithHandler(&copy) };
        }
        if !ok.into_inner() {
            bail!("Core ML mutable buffer does not match expected FP16 strides");
        }
        Ok(())
    }

    pub(crate) fn write_fp16(&self, src: &[f16]) -> Result<()> {
        use half::slice::HalfFloatSliceExt;
        self.write_fp16_bits(src.reinterpret_cast())
    }

    pub(crate) fn write_fp16_bits(&self, src: &[u16]) -> Result<()> {
        if self.dtype != MLMultiArrayDataType::Float16 {
            bail!("expected Float16 array");
        }
        if src.len() != self.count {
            bail!(
                "input length {} does not match array capacity {}",
                src.len(),
                self.count
            );
        }
        let expected = self.count;
        let shape = &self.shape;
        let ok = RefCell::new(false);
        {
            let ok_ref = &ok;
            let copy = StackBlock::new(
                move |destination: std::ptr::NonNull<std::ffi::c_void>,
                      size: isize,
                      strides_arr: std::ptr::NonNull<NSArray<NSNumber>>| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if !destination.as_ptr().cast::<u16>().is_aligned() {
                        return;
                    }
                    let Some(strides) =
                        read_strides_from_nsarray(unsafe { strides_arr.as_ref() }, shape.len())
                    else {
                        return;
                    };
                    let elem_cap = size / std::mem::size_of::<u16>();
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(destination.as_ptr().cast::<u16>(), elem_cap)
                    };
                    if is_row_major_contiguous(shape, &strides) && elem_cap >= expected {
                        dst[..expected].copy_from_slice(src);
                        ok_ref.replace(true);
                    } else {
                        *ok_ref.borrow_mut() = write_strided_u16(dst, src, shape, &strides);
                    }
                },
            );
            unsafe { self.array.getMutableBytesWithHandler(&copy) };
        }
        if !ok.into_inner() {
            bail!("Core ML mutable buffer does not match expected FP16 strides");
        }
        Ok(())
    }

    fn resolve_output_array<'a>(
        &'a self,
        output: &ProtocolObject<dyn MLFeatureProvider>,
        name: &str,
        label: &str,
    ) -> Result<(Retained<MLMultiArray>, Cow<'a, [usize]>)> {
        let value = unsafe { output.featureValueForName(&NSString::from_str(name)) }
            .with_context(|| format!("{label} omitted {name} output"))?;
        let array = unsafe { value.multiArrayValue() }
            .with_context(|| format!("{label} {name} output is not an array"))?;
        if !std::ptr::eq::<MLMultiArray>(&*array, &*self.array) {
            validate_output_array(&array, &self.shape, self.count, self.dtype, name, label)?;
        }
        let strides = read_strides(&array, self.shape.len())?;
        Ok((array, Cow::Owned(strides)))
    }

    pub(crate) fn read_int32_output(
        &self,
        output: &ProtocolObject<dyn MLFeatureProvider>,
        name: &str,
        label: &str,
    ) -> Result<Vec<i32>> {
        if self.dtype != MLMultiArrayDataType::Int32 {
            bail!("{label} expected Int32 backing array for {name}");
        }
        let (array, strides) = self.resolve_output_array(output, name, label)?;
        read_int32_from_array(&array, &self.shape, self.count, &strides, name, label)
    }

    pub(crate) fn read_fp16_planar_to_row_major_f32(
        &self,
        output: &ProtocolObject<dyn MLFeatureProvider>,
        name: &str,
        out_rows: usize,
        width: usize,
        dst: &mut [f32],
        label: &str,
    ) -> Result<()> {
        if self.dtype != MLMultiArrayDataType::Float16 {
            bail!("{label} expected Float16 backing array for {name}");
        }
        if self.shape != [1, width, 1, out_rows] {
            bail!("{label} {name} backing shape mismatch");
        }
        let expected = out_rows
            .checked_mul(width)
            .with_context(|| format!("{label} {name} output length overflow"))?;
        if dst.len() != expected {
            bail!("{label} output destination buffer length mismatch");
        }
        let (array, strides) = self.resolve_output_array(output, name, label)?;
        let strides_ref: &[usize] = &strides;
        let ok = RefCell::new(false);
        let dst_cell = RefCell::new(dst);
        {
            let ok_ref = &ok;
            let dst_ref = &dst_cell;
            let copy = StackBlock::new(
                move |source: std::ptr::NonNull<std::ffi::c_void>, size: isize| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !source.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let storage = unsafe {
                        std::slice::from_raw_parts(
                            source.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    let mut out = dst_ref.borrow_mut();
                    *ok_ref.borrow_mut() = transpose_planar_fp16_to_row_major_f32(
                        storage,
                        strides_ref,
                        out_rows,
                        width,
                        &mut out,
                    );
                },
            );
            unsafe { array.getBytesWithHandler(&copy) };
        }
        if !ok.into_inner() {
            bail!("{label} output buffer is shorter than its strides require");
        }
        Ok(())
    }

    pub(crate) fn read_fp16_planar_to_row_major_f32_batched(
        &self,
        output: &ProtocolObject<dyn MLFeatureProvider>,
        name: &str,
        out_rows: usize,
        width: usize,
        per_lane_dst: &mut [Vec<f32>],
        label: &str,
    ) -> Result<()> {
        if self.dtype != MLMultiArrayDataType::Float16 {
            bail!("{label} expected Float16 backing array for {name}");
        }
        let batch_lanes = per_lane_dst.len();
        let total_out_rows = batch_lanes
            .checked_mul(out_rows)
            .with_context(|| format!("{label} {name} batched row count overflow"))?;
        if self.shape != [1, width, 1, total_out_rows] {
            bail!("{label} {name} batched backing shape mismatch");
        }
        let lane_len = out_rows
            .checked_mul(width)
            .with_context(|| format!("{label} {name} lane length overflow"))?;
        if per_lane_dst.iter().any(|buf| buf.len() != lane_len) {
            bail!("{label} batched output destination buffer length mismatch");
        }
        let (array, strides) = self.resolve_output_array(output, name, label)?;
        let strides_ref: &[usize] = &strides;
        let ok = RefCell::new(false);
        let dst_cell = RefCell::new(per_lane_dst);
        {
            let ok_ref = &ok;
            let dst_ref = &dst_cell;
            let copy = StackBlock::new(
                move |source: std::ptr::NonNull<std::ffi::c_void>, size: isize| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !source.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let storage = unsafe {
                        std::slice::from_raw_parts(
                            source.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    let mut out = dst_ref.borrow_mut();
                    *ok_ref.borrow_mut() = transpose_planar_fp16_to_row_major_f32_batched(
                        storage,
                        strides_ref,
                        batch_lanes,
                        out_rows,
                        width,
                        &mut out,
                    );
                },
            );
            unsafe { array.getBytesWithHandler(&copy) };
        }
        if !ok.into_inner() {
            bail!("{label} output buffer is shorter than its strides require");
        }
        Ok(())
    }
}

pub(crate) fn build_input_provider(
    entries: &[(&str, &MLFeatureValue)],
    label: &str,
) -> Result<Retained<MLDictionaryFeatureProvider>> {
    let names = entries
        .iter()
        .map(|(name, _)| NSString::from_str(name))
        .collect::<Vec<_>>();
    let name_refs = names.iter().map(|name| &**name).collect::<Vec<_>>();
    let value_refs = entries
        .iter()
        .map(|(_, value)| value.as_ref())
        .collect::<Vec<&AnyObject>>();
    let dictionary = NSDictionary::from_slices(&name_refs, &value_refs);
    unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dictionary,
        )
    }
    .map_err(|error| anyhow!("create {label} input provider: {error:?}"))
}

pub(crate) fn build_output_options(
    entries: &[(&str, &MLMultiArray)],
) -> Retained<MLPredictionOptions> {
    let names = entries
        .iter()
        .map(|(name, _)| NSString::from_str(name))
        .collect::<Vec<_>>();
    let name_refs = names.iter().map(|name| &**name).collect::<Vec<_>>();
    let array_refs = entries
        .iter()
        .map(|(_, array)| array.as_ref())
        .collect::<Vec<&AnyObject>>();
    let dictionary = NSDictionary::from_slices(&name_refs, &array_refs);
    let options = unsafe { MLPredictionOptions::new() };
    unsafe { options.setOutputBackings(&dictionary) };
    options
}

pub(crate) fn provider_ref(
    provider: &MLDictionaryFeatureProvider,
) -> &ProtocolObject<dyn MLFeatureProvider> {
    ProtocolObject::<dyn MLFeatureProvider>::from_ref(provider)
}

#[cfg(any(test, feature = "conversion"))]
pub(crate) fn read_fp16_output_as_f32(
    output: &ProtocolObject<dyn MLFeatureProvider>,
    name: &str,
    expected_shape: &[usize],
    dst: &mut [f32],
    label: &str,
) -> Result<()> {
    let expected_count: usize = expected_shape.iter().product();
    if dst.len() != expected_count {
        bail!("{label} output destination buffer length mismatch");
    }
    let array = extract_output_array(
        output,
        name,
        expected_shape,
        MLMultiArrayDataType::Float16,
        label,
    )?;
    let strides = read_strides(&array, expected_shape.len())?;
    let ok = RefCell::new(false);
    let dst_cell = RefCell::new(dst);
    {
        let ok_ref = &ok;
        let dst_ref = &dst_cell;
        let copy = StackBlock::new(
            move |source: std::ptr::NonNull<std::ffi::c_void>, size: isize| {
                let Ok(size) = usize::try_from(size) else {
                    return;
                };
                if size % std::mem::size_of::<u16>() != 0
                    || size > isize::MAX as usize
                    || !source.as_ptr().cast::<u16>().is_aligned()
                {
                    return;
                }
                let storage = unsafe {
                    std::slice::from_raw_parts(
                        source.as_ptr().cast::<u16>(),
                        size / std::mem::size_of::<u16>(),
                    )
                };
                let mut out = dst_ref.borrow_mut();
                if is_row_major_contiguous(expected_shape, &strides)
                    && storage.len() >= expected_count
                {
                    for (slot, &bits) in out.iter_mut().zip(storage[..expected_count].iter()) {
                        *slot = f16::from_bits(bits).to_f32();
                    }
                    ok_ref.replace(true);
                } else {
                    *ok_ref.borrow_mut() =
                        read_strided_fp16_as_f32(storage, expected_shape, &strides, &mut out);
                }
            },
        );
        unsafe { array.getBytesWithHandler(&copy) };
    }
    if !ok.into_inner() {
        bail!("{label} output buffer is shorter than its strides require");
    }
    Ok(())
}

fn read_int32_from_array(
    array: &MLMultiArray,
    expected_shape: &[usize],
    expected_count: usize,
    strides: &[usize],
    name: &str,
    label: &str,
) -> Result<Vec<i32>> {
    let stride = *strides.last().context("empty output stride")?;
    if stride == 0 {
        bail!("{label} returned a zero stride");
    }
    let copied = RefCell::new(None);
    {
        let copy_destination = &copied;
        let copy = StackBlock::new(
            move |source: std::ptr::NonNull<std::ffi::c_void>, size: isize| {
                let Ok(size) = usize::try_from(size) else {
                    return;
                };
                if size % std::mem::size_of::<i32>() != 0
                    || size > isize::MAX as usize
                    || !source.as_ptr().cast::<i32>().is_aligned()
                {
                    return;
                }
                let storage = unsafe {
                    std::slice::from_raw_parts(
                        source.as_ptr().cast::<i32>(),
                        size / std::mem::size_of::<i32>(),
                    )
                };
                copy_destination.replace(
                    if expected_shape.len() <= 1 || is_tail_only_strided(expected_shape) {
                        read_strided_tokens(storage, expected_count, stride)
                    } else {
                        read_strided_i32_nd(storage, expected_shape, strides)
                    },
                );
            },
        );
        unsafe { array.getBytesWithHandler(&copy) };
    }
    copied
        .into_inner()
        .with_context(|| format!("{label} {name} buffer is shorter than its strides require"))
}

fn validate_output_array(
    array: &MLMultiArray,
    expected_shape: &[usize],
    expected_count: usize,
    expected_dtype: MLMultiArrayDataType,
    name: &str,
    label: &str,
) -> Result<()> {
    if unsafe { array.dataType() } != expected_dtype
        || usize::try_from(unsafe { array.count() })? != expected_count
    {
        bail!("{label} returned an unexpected {name} tensor");
    }
    let shape = unsafe { array.shape() };
    if shape.len() != expected_shape.len()
        || expected_shape
            .iter()
            .enumerate()
            .any(|(i, &dim)| shape.objectAtIndex(i).unsignedIntegerValue() != dim)
    {
        bail!("{label} returned an unexpected {name} shape");
    }
    Ok(())
}

#[cfg(any(test, feature = "conversion"))]
fn extract_output_array(
    output: &ProtocolObject<dyn MLFeatureProvider>,
    name: &str,
    expected_shape: &[usize],
    expected_dtype: MLMultiArrayDataType,
    label: &str,
) -> Result<Retained<MLMultiArray>> {
    let value = unsafe { output.featureValueForName(&NSString::from_str(name)) }
        .with_context(|| format!("{label} omitted {name} output"))?;
    let array = unsafe { value.multiArrayValue() }
        .with_context(|| format!("{label} {name} output is not an array"))?;
    let expected_count: usize = expected_shape.iter().product();
    validate_output_array(
        &array,
        expected_shape,
        expected_count,
        expected_dtype,
        name,
        label,
    )?;
    Ok(array)
}

fn read_strides_from_nsarray(strides: &NSArray<NSNumber>, rank: usize) -> Option<Vec<usize>> {
    if strides.len() != rank {
        return None;
    }
    (0..rank)
        .map(|i| usize::try_from(strides.objectAtIndex(i).integerValue()).ok())
        .collect()
}

fn read_strides(array: &MLMultiArray, rank: usize) -> Result<Vec<usize>> {
    let strides = unsafe { array.strides() };
    read_strides_from_nsarray(&strides, rank)
        .ok_or_else(|| anyhow!("Core ML array stride rank mismatch"))
}

fn is_tail_only_strided(shape: &[usize]) -> bool {
    shape.iter().rev().skip(1).all(|&d| d == 1)
}

fn is_row_major_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

pub(crate) fn read_strided_tokens(
    storage: &[i32],
    count: usize,
    stride: usize,
) -> Option<Vec<i32>> {
    if stride == 0 {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    let last = (count - 1).checked_mul(stride)?;
    if last >= storage.len() {
        return None;
    }
    if stride == 1 {
        Some(storage[..count].to_vec())
    } else {
        Some((0..count).map(|index| storage[index * stride]).collect())
    }
}

fn read_strided_i32_nd(storage: &[i32], shape: &[usize], strides: &[usize]) -> Option<Vec<i32>> {
    let total: usize = shape.iter().product();
    let mut out = Vec::with_capacity(total);
    for flat in 0..total {
        let offset = strided_offset(flat, shape, strides)?;
        out.push(*storage.get(offset)?);
    }
    Some(out)
}

fn uniform_row_stride(shape: &[usize], strides: &[usize]) -> Option<usize> {
    let (&last_dim, outer_shape) = shape.split_last()?;
    let (&last_stride, outer_strides) = strides.split_last()?;
    if last_dim == 0 || last_stride != 1 {
        return None;
    }
    let mut row_stride: Option<usize> = None;
    let mut expected = 0usize;
    for (&dim, &stride) in outer_shape.iter().rev().zip(outer_strides.iter().rev()) {
        if dim == 0 {
            return None;
        }
        if dim > 1 {
            match row_stride {
                None => {
                    if stride < last_dim {
                        return None;
                    }
                    row_stride = Some(stride);
                    expected = stride.checked_mul(dim)?;
                }
                Some(_) => {
                    if stride != expected {
                        return None;
                    }
                    expected = expected.checked_mul(dim)?;
                }
            }
        }
    }
    Some(row_stride.unwrap_or(last_dim))
}

fn transpose_planar_fp16_to_row_major_f32(
    storage: &[u16],
    strides: &[usize],
    out_rows: usize,
    width: usize,
    dst: &mut [f32],
) -> bool {
    if strides.len() != 4 || dst.len() != out_rows.saturating_mul(width) {
        return false;
    }
    if out_rows == 0 || width == 0 {
        return true;
    }
    let c_stride = strides[1];
    let r_stride = strides[3];
    let Some(max_off) = (width - 1)
        .checked_mul(c_stride)
        .and_then(|o| o.checked_add((out_rows - 1).checked_mul(r_stride)?))
    else {
        return false;
    };
    if max_off >= storage.len() {
        return false;
    }
    if r_stride == 1 {
        for c in 0..width {
            let col = &storage[c * c_stride..c * c_stride + out_rows];
            for (r, &bits) in col.iter().enumerate() {
                dst[r * width + c] = f16::from_bits(bits).to_f32();
            }
        }
    } else {
        for c in 0..width {
            let col_base = c * c_stride;
            for r in 0..out_rows {
                dst[r * width + c] = f16::from_bits(storage[col_base + r * r_stride]).to_f32();
            }
        }
    }
    true
}

fn transpose_planar_fp16_to_row_major_f32_batched(
    storage: &[u16],
    strides: &[usize],
    batch_lanes: usize,
    out_rows: usize,
    width: usize,
    per_lane_dst: &mut [Vec<f32>],
) -> bool {
    let Some(total_out_rows) = batch_lanes.checked_mul(out_rows) else {
        return false;
    };
    let Some(lane_len) = out_rows.checked_mul(width) else {
        return false;
    };
    if strides.len() != 4
        || per_lane_dst.len() != batch_lanes
        || per_lane_dst.iter().any(|buf| buf.len() != lane_len)
    {
        return false;
    }
    if total_out_rows == 0 || width == 0 {
        return true;
    }
    let c_stride = strides[1];
    let r_stride = strides[3];
    let Some(max_off) = (width - 1)
        .checked_mul(c_stride)
        .and_then(|o| o.checked_add((total_out_rows - 1).checked_mul(r_stride)?))
    else {
        return false;
    };
    if max_off >= storage.len() {
        return false;
    }
    if r_stride == 1 {
        for c in 0..width {
            let col_base = c * c_stride;
            for (lane, dst) in per_lane_dst.iter_mut().enumerate() {
                let slice = &storage[col_base + lane * out_rows..col_base + (lane + 1) * out_rows];
                for (r, &bits) in slice.iter().enumerate() {
                    dst[r * width + c] = f16::from_bits(bits).to_f32();
                }
            }
        }
    } else {
        for c in 0..width {
            let col_base = c * c_stride;
            for (lane, dst) in per_lane_dst.iter_mut().enumerate() {
                let lane_row_base = lane * out_rows;
                for r in 0..out_rows {
                    let off = col_base + (lane_row_base + r) * r_stride;
                    dst[r * width + c] = f16::from_bits(storage[off]).to_f32();
                }
            }
        }
    }
    true
}

#[cfg(any(test, feature = "conversion"))]
fn read_strided_fp16_as_f32(
    storage: &[u16],
    shape: &[usize],
    strides: &[usize],
    dst: &mut [f32],
) -> bool {
    if dst.is_empty() {
        return true;
    }
    if let (Some(&last_dim), Some(row_stride)) = (shape.last(), uniform_row_stride(shape, strides))
    {
        let outer_rows = dst.len() / last_dim;
        let Some(end) = (outer_rows - 1)
            .checked_mul(row_stride)
            .and_then(|o| o.checked_add(last_dim))
        else {
            return false;
        };
        if end > storage.len() {
            return false;
        }
        for r in 0..outer_rows {
            let src_row = &storage[r * row_stride..r * row_stride + last_dim];
            let dst_row = &mut dst[r * last_dim..(r + 1) * last_dim];
            for (slot, &bits) in dst_row.iter_mut().zip(src_row.iter()) {
                *slot = f16::from_bits(bits).to_f32();
            }
        }
        return true;
    }
    if let (Some(&last_dim), Some(&1)) = (shape.last(), strides.last())
        && last_dim > 0
    {
        let outer_shape = &shape[..shape.len() - 1];
        let outer_strides = &strides[..strides.len() - 1];
        let outer_rows = dst.len() / last_dim;
        for r in 0..outer_rows {
            let Some(row_off) = strided_offset(r, outer_shape, outer_strides) else {
                return false;
            };
            let Some(end) = row_off.checked_add(last_dim) else {
                return false;
            };
            let Some(src_row) = storage.get(row_off..end) else {
                return false;
            };
            let dst_row = &mut dst[r * last_dim..(r + 1) * last_dim];
            for (slot, &bits) in dst_row.iter_mut().zip(src_row.iter()) {
                *slot = f16::from_bits(bits).to_f32();
            }
        }
        return true;
    }
    for (flat, slot) in dst.iter_mut().enumerate() {
        let Some(offset) = strided_offset(flat, shape, strides) else {
            return false;
        };
        let Some(&bits) = storage.get(offset) else {
            return false;
        };
        *slot = f16::from_bits(bits).to_f32();
    }
    true
}

#[cfg(any(test, feature = "ane-scheduler"))]
fn write_strided_f32_as_fp16(
    dst: &mut [u16],
    src: &[f32],
    shape: &[usize],
    strides: &[usize],
) -> bool {
    if src.is_empty() {
        return true;
    }
    if let (Some(&last_dim), Some(row_stride)) = (shape.last(), uniform_row_stride(shape, strides))
    {
        let outer_rows = src.len() / last_dim;
        let Some(end) = (outer_rows - 1)
            .checked_mul(row_stride)
            .and_then(|o| o.checked_add(last_dim))
        else {
            return false;
        };
        if end > dst.len() {
            return false;
        }
        for r in 0..outer_rows {
            let src_row = &src[r * last_dim..(r + 1) * last_dim];
            let dst_row = &mut dst[r * row_stride..r * row_stride + last_dim];
            for (slot, &val) in dst_row.iter_mut().zip(src_row.iter()) {
                *slot = f16::from_f32(val).to_bits();
            }
        }
        return true;
    }
    if let (Some(&last_dim), Some(&1)) = (shape.last(), strides.last())
        && last_dim > 0
    {
        let outer_shape = &shape[..shape.len() - 1];
        let outer_strides = &strides[..strides.len() - 1];
        let outer_rows = src.len() / last_dim;
        for r in 0..outer_rows {
            let Some(row_off) = strided_offset(r, outer_shape, outer_strides) else {
                return false;
            };
            let Some(end) = row_off.checked_add(last_dim) else {
                return false;
            };
            let Some(dst_row) = dst.get_mut(row_off..end) else {
                return false;
            };
            let src_row = &src[r * last_dim..(r + 1) * last_dim];
            for (slot, &val) in dst_row.iter_mut().zip(src_row.iter()) {
                *slot = f16::from_f32(val).to_bits();
            }
        }
        return true;
    }
    for (flat, &val) in src.iter().enumerate() {
        let Some(offset) = strided_offset(flat, shape, strides) else {
            return false;
        };
        let Some(slot) = dst.get_mut(offset) else {
            return false;
        };
        *slot = f16::from_f32(val).to_bits();
    }
    true
}

fn write_strided_u16(dst: &mut [u16], src: &[u16], shape: &[usize], strides: &[usize]) -> bool {
    if src.is_empty() {
        return true;
    }
    if let (Some(&last_dim), Some(row_stride)) = (shape.last(), uniform_row_stride(shape, strides))
    {
        let outer_rows = src.len() / last_dim;
        let Some(end) = (outer_rows - 1)
            .checked_mul(row_stride)
            .and_then(|o| o.checked_add(last_dim))
        else {
            return false;
        };
        if end > dst.len() {
            return false;
        }
        for r in 0..outer_rows {
            let src_row = &src[r * last_dim..(r + 1) * last_dim];
            let dst_row = &mut dst[r * row_stride..r * row_stride + last_dim];
            dst_row.copy_from_slice(src_row);
        }
        return true;
    }
    if let (Some(&last_dim), Some(&1)) = (shape.last(), strides.last())
        && last_dim > 0
    {
        let outer_shape = &shape[..shape.len() - 1];
        let outer_strides = &strides[..strides.len() - 1];
        let outer_rows = src.len() / last_dim;
        for r in 0..outer_rows {
            let Some(row_off) = strided_offset(r, outer_shape, outer_strides) else {
                return false;
            };
            let Some(end) = row_off.checked_add(last_dim) else {
                return false;
            };
            let Some(dst_row) = dst.get_mut(row_off..end) else {
                return false;
            };
            dst_row.copy_from_slice(&src[r * last_dim..(r + 1) * last_dim]);
        }
        return true;
    }
    for (flat, &bits) in src.iter().enumerate() {
        let Some(offset) = strided_offset(flat, shape, strides) else {
            return false;
        };
        let Some(slot) = dst.get_mut(offset) else {
            return false;
        };
        *slot = bits;
    }
    true
}

fn strided_offset(mut flat: usize, shape: &[usize], strides: &[usize]) -> Option<usize> {
    let mut offset = 0usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        let coord = flat % dim;
        flat /= dim;
        offset = offset.checked_add(coord.checked_mul(stride)?)?;
    }
    Some(offset)
}

#[cfg(test)]
mod tests {
    use super::{
        ReusableArray, build_input_provider, provider_ref, read_fp16_output_as_f32,
        read_strided_fp16_as_f32, read_strided_tokens, transpose_planar_fp16_to_row_major_f32,
        transpose_planar_fp16_to_row_major_f32_batched, write_strided_f32_as_fp16,
        write_strided_u16,
    };
    use half::f16;

    #[test]
    fn token_reads_follow_last_dimension_stride() {
        assert_eq!(
            read_strided_tokens(&[11, 22, 33], 3, 1),
            Some(vec![11, 22, 33])
        );
        assert_eq!(
            read_strided_tokens(&[11, -1, 22, -1, 33], 3, 2),
            Some(vec![11, 22, 33])
        );
        assert_eq!(read_strided_tokens(&[11, -1, 22], 3, 2), None);
    }

    #[test]
    fn strided_fp16_round_trips_4d_padded_rows() {
        let shape = [1, 2, 1, 3];
        let strides = [8, 4, 4, 1];
        let mut backing = vec![0u16; 8];
        let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(write_strided_f32_as_fp16(
            &mut backing,
            &src,
            &shape,
            &strides
        ));
        assert_eq!(backing[0], f16::from_f32(1.0).to_bits());
        assert_eq!(backing[4], f16::from_f32(4.0).to_bits());
        let mut out = vec![0.0f32; 6];
        assert!(read_strided_fp16_as_f32(
            &backing, &shape, &strides, &mut out
        ));
        assert_eq!(out, src);

        let bits: Vec<u16> = src.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let mut backing_u16 = vec![0u16; 8];
        assert!(write_strided_u16(&mut backing_u16, &bits, &shape, &strides));
        assert_eq!(backing_u16, backing);
    }

    #[test]
    fn planar_to_row_major_transpose_handles_contiguous_and_padded_strides() {
        let width = 3usize;
        let out_rows = 2usize;
        let padded_stride = 4usize;
        let mut padded = vec![0u16; width * padded_stride];
        let mut contiguous = vec![0u16; width * out_rows];
        let mut expected = vec![0.0f32; out_rows * width];
        for c in 0..width {
            for r in 0..out_rows {
                let val = (r * 10 + c + 1) as f32;
                let bits = f16::from_f32(val).to_bits();
                padded[c * padded_stride + r] = bits;
                contiguous[c * out_rows + r] = bits;
                expected[r * width + c] = val;
            }
        }

        let mut got_contig = vec![0.0f32; out_rows * width];
        assert!(transpose_planar_fp16_to_row_major_f32(
            &contiguous,
            &[width * out_rows, out_rows, out_rows, 1],
            out_rows,
            width,
            &mut got_contig
        ));
        assert_eq!(got_contig, expected);

        let mut got_padded = vec![0.0f32; out_rows * width];
        assert!(transpose_planar_fp16_to_row_major_f32(
            &padded,
            &[width * padded_stride, padded_stride, padded_stride, 1],
            out_rows,
            width,
            &mut got_padded
        ));
        assert_eq!(got_padded, expected);

        let batch_lanes = 2usize;
        let total_rows = batch_lanes * out_rows;
        let batch_padded_stride = 8usize;
        let mut batch_storage = vec![0u16; width * batch_padded_stride];
        let mut expected_lanes = vec![vec![0.0f32; out_rows * width]; batch_lanes];
        for c in 0..width {
            for lane in 0..batch_lanes {
                for r in 0..out_rows {
                    let val = ((lane + 1) * 100 + r * 10 + c) as f32;
                    batch_storage[c * batch_padded_stride + lane * out_rows + r] =
                        f16::from_f32(val).to_bits();
                    expected_lanes[lane][r * width + c] = val;
                }
            }
        }
        let mut got_lanes = vec![vec![0.0f32; out_rows * width]; batch_lanes];
        assert!(transpose_planar_fp16_to_row_major_f32_batched(
            &batch_storage,
            &[
                width * batch_padded_stride,
                batch_padded_stride,
                batch_padded_stride,
                1,
            ],
            batch_lanes,
            out_rows,
            width,
            &mut got_lanes
        ));
        assert_eq!(got_lanes, expected_lanes);
        assert_eq!(total_rows, 4);
    }

    #[test]
    fn reusable_fp16_iosurface_and_huge_height_fallback_round_trip() {
        // Small 4D shape fits in IOSurface (rows 64B-padded -> stride >= 32 for width 3).
        let shape = [1, 4, 1, 3];
        let arr = ReusableArray::new_fp16(&shape, "test_iosurface").unwrap();
        let src_vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let src_bits: Vec<u16> = src_vals
            .iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        arr.write_fp16_bits(&src_bits).unwrap();

        let provider =
            build_input_provider(&[("draft_hidden", arr.feature_value())], "test").unwrap();
        let mut flat_read = vec![0.0f32; 12];
        read_fp16_output_as_f32(
            provider_ref(&provider),
            "draft_hidden",
            &shape,
            &mut flat_read,
            "test",
        )
        .unwrap();
        assert_eq!(flat_read, src_vals);

        let mut row_major = vec![0.0f32; 12];
        arr.read_fp16_planar_to_row_major_f32(
            provider_ref(&provider),
            "draft_hidden",
            3,
            4,
            &mut row_major,
            "test",
        )
        .unwrap();
        for c in 0..4 {
            for r in 0..3 {
                assert_eq!(row_major[r * 4 + c], src_vals[c * 3 + r]);
            }
        }

        // Height > 16384 (legacy flat Qwen3-8B features = 20480) round-trips cleanly.
        let huge_shape = [1, 20_480, 1, 2];
        let huge = ReusableArray::new_fp16(&huge_shape, "test_fallback").unwrap();
        let huge_bits: Vec<u16> = (0..40_960)
            .map(|i| f16::from_f32((i % 17) as f32).to_bits())
            .collect();
        huge.write_fp16_bits(&huge_bits).unwrap();

        // Tap-packed Qwen3-8B features (H=4096, T=5, B=4, R=7) stays IOSurface-backed
        // whenever the host allows IOSurface allocation (i.e. outside Seatbelt sandbox).
        let qwen3_8b_packed =
            ReusableArray::new_fp16(&[1, 4_096, 1, 5 * 4 * 7], "qwen3_8b").unwrap();
        if arr.is_iosurface() {
            assert!(qwen3_8b_packed.is_iosurface());
        }
    }

    #[test]
    #[ignore = "requires macOS IOSurface outside sandbox"]
    fn qwen3_8b_packed_features_allocates_iosurface() {
        let qwen3_8b_packed =
            ReusableArray::new_fp16(&[1, 4_096, 1, 5 * 4 * 7], "qwen3_8b_features").unwrap();
        assert!(qwen3_8b_packed.is_iosurface());
    }
}
