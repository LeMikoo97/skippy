//! Shared Core ML model loading, shape checks, and reusable I/O buffers.

use std::cell::RefCell;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use block2::StackBlock;
#[cfg(any(test, feature = "ane-scheduler"))]
use half::f16;
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLPredictionOptions,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSNumber, NSOperatingSystemVersion, NSProcessInfo, NSString, NSURL,
};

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

#[cfg(feature = "ane-scheduler")]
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
        let array = unsafe {
            MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &dimensions, dtype)
        }
        .map_err(|error| anyhow!("allocate {label} array: {error:?}"))?;
        let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
        Ok(Self {
            array,
            value,
            shape: shape.to_vec(),
            count,
            dtype,
        })
    }

    pub(crate) fn array(&self) -> &MLMultiArray {
        &self.array
    }

    pub(crate) fn feature_value(&self) -> &MLFeatureValue {
        &self.value
    }

    #[cfg(feature = "ane-scheduler")]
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
        let strides = read_strides(&self.array, self.shape.len())?;
        let expected = self.count;
        let shape = &self.shape;
        let ok = RefCell::new(false);
        {
            let ok_ref = &ok;
            let copy = StackBlock::new(
                move |destination: std::ptr::NonNull<std::ffi::c_void>, size: isize, _| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if !destination.as_ptr().cast::<u16>().is_aligned() {
                        return;
                    }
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
        let strides = read_strides(&self.array, self.shape.len())?;
        let expected = self.count;
        let shape = &self.shape;
        let ok = RefCell::new(false);
        {
            let ok_ref = &ok;
            let copy = StackBlock::new(
                move |destination: std::ptr::NonNull<std::ffi::c_void>, size: isize, _| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if !destination.as_ptr().cast::<u16>().is_aligned() {
                        return;
                    }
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

#[cfg(any(test, feature = "ane-scheduler"))]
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

pub(crate) fn read_int32_output(
    output: &ProtocolObject<dyn MLFeatureProvider>,
    name: &str,
    expected_shape: &[usize],
    label: &str,
) -> Result<Vec<i32>> {
    let expected_count: usize = expected_shape.iter().product();
    let array = extract_output_array(
        output,
        name,
        expected_shape,
        MLMultiArrayDataType::Int32,
        label,
    )?;
    let strides = read_strides(&array, expected_shape.len())?;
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
                        read_strided_i32_nd(storage, expected_shape, &strides)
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
    Ok(array)
}

fn read_strides(array: &MLMultiArray, rank: usize) -> Result<Vec<usize>> {
    let strides = unsafe { array.strides() };
    if strides.len() != rank {
        bail!("Core ML array stride rank mismatch");
    }
    (0..rank)
        .map(|i| usize::try_from(strides.objectAtIndex(i).integerValue()).map_err(Into::into))
        .collect()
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

#[cfg(any(test, feature = "ane-scheduler"))]
fn read_strided_fp16_as_f32(
    storage: &[u16],
    shape: &[usize],
    strides: &[usize],
    dst: &mut [f32],
) -> bool {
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
    use super::{read_strided_fp16_as_f32, read_strided_tokens, write_strided_f32_as_fp16};
    #[cfg(any(test, feature = "ane-scheduler"))]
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
    }
}
