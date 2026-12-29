//! Optional benchmark only. The wheel has no Rust dependency.
use numpy::{PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

#[link(name = "blood_geometry")]
unsafe extern "C" {
    fn geo_lonlat_to_mercator(
        rows: *const f64,
        n: usize,
        out: *mut f64,
        capacity: usize,
        info: *mut u64,
        slots: usize,
    ) -> i32;
}

// Only the benchmark owns these arrays. No other thread may resize or mutate
// them while Python is detached, including through a different view.
#[pyfunction]
fn project(
    py: Python<'_>,
    rows: PyReadonlyArray2<'_, f64>,
    mut out: PyReadwriteArray2<'_, f64>,
) -> PyResult<i32> {
    if rows.shape()[1] != 2
        || rows.shape() != out.shape()
        || !rows.is_c_contiguous()
        || !out.is_c_contiguous()
    {
        return Err(PyValueError::new_err("expected contiguous (n, 2) arrays"));
    }
    let input = rows.as_slice()?;
    let output = out.as_slice_mut()?;
    Ok(py.detach(|| {
        let mut info = [0u64; 8];
        // SAFETY: rust-numpy holds shared and exclusive borrows over the
        // entire call. The C ABI takes element counts and retains no pointers.
        unsafe {
            geo_lonlat_to_mercator(
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                output.len(),
                info.as_mut_ptr(),
                info.len(),
            )
        }
    }))
}

#[pymodule]
fn bench_pyo3(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(project, module)?)?;
    Ok(())
}
