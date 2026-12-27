//! Zero-dependency dynamic CUDA Driver API loader (`nvcuda.dll` / `libcuda.so.1`).
//!
//! Loads the NVIDIA GPU driver directly at runtime with zero CUDA Toolkit / `nvcc` /
//! `nvrtc` / `cublas` dependencies, keeping Underkeel's ~1.5 MB standalone binary
//! footprint on Windows and Linux.

#![cfg(not(any(target_os = "macos", target_os = "ios")))]
#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;

// CUdevice_attribute constants
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;

// CUjit_option constants
const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;

#[cfg(windows)]
mod dynlib {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open_cuda() -> Option<*mut c_void> {
        let name = CString::new("nvcuda.dll").ok()?;
        let h = LoadLibraryA(name.as_ptr());
        if h.is_null() { None } else { Some(h) }
    }

    pub unsafe fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let p = GetProcAddress(handle, c.as_ptr());
        if p.is_null() { None } else { Some(p) }
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::CString;
    use std::os::raw::c_void;

    pub unsafe fn open_cuda() -> Option<*mut c_void> {
        for lib in ["libcuda.so.1", "libcuda.so"] {
            let name = CString::new(lib).ok()?;
            let h = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let p = libc::dlsym(handle, c.as_ptr());
        if p.is_null() { None } else { Some(p) }
    }
}

pub struct CudaApi {
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemsetD8_v2: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyDtoD_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyHtoDAsync_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoDAsync_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, c_uint) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

static CUDA_API: OnceLock<Option<CudaApi>> = OnceLock::new();

#[cfg(all(test, feature = "disable-cuda"))]
#[test]
fn disabled_driver_is_never_initialized() {
    assert!(cuda_api().is_none());
    assert!(query_device_info(0).is_err());
    assert!(CUDA_API.get().is_none());
}

pub fn cuda_api() -> Option<&'static CudaApi> {
    #[cfg(windows)]
    if crate::cuda_guard::active() {
        return None;
    }
    if cfg!(feature = "disable-cuda") {
        return None;
    }
    CUDA_API
        .get_or_init(|| unsafe {
            let h = dynlib::open_cuda()?;
            macro_rules! load {
                ($name:ident) => {
                    std::mem::transmute(dynlib::sym(h, stringify!($name))?)
                };
            }
            let api = CudaApi {
                cuInit: load!(cuInit),
                cuDeviceGetCount: load!(cuDeviceGetCount),
                cuDeviceGet: load!(cuDeviceGet),
                cuDeviceGetName: load!(cuDeviceGetName),
                cuDeviceTotalMem_v2: load!(cuDeviceTotalMem_v2),
                cuDeviceGetAttribute: load!(cuDeviceGetAttribute),
                cuCtxCreate_v2: load!(cuCtxCreate_v2),
                cuCtxSetCurrent: load!(cuCtxSetCurrent),
                cuCtxDestroy_v2: load!(cuCtxDestroy_v2),
                cuCtxSynchronize: load!(cuCtxSynchronize),
                cuStreamCreate: load!(cuStreamCreate),
                cuStreamSynchronize: load!(cuStreamSynchronize),
                cuStreamDestroy_v2: load!(cuStreamDestroy_v2),
                cuMemAlloc_v2: load!(cuMemAlloc_v2),
                cuMemFree_v2: load!(cuMemFree_v2),
                cuMemsetD8_v2: load!(cuMemsetD8_v2),
                cuMemsetD8Async: load!(cuMemsetD8Async),
                cuMemcpyHtoD_v2: load!(cuMemcpyHtoD_v2),
                cuMemcpyDtoH_v2: load!(cuMemcpyDtoH_v2),
                cuMemcpyDtoD_v2: load!(cuMemcpyDtoD_v2),
                cuMemcpyHtoDAsync_v2: load!(cuMemcpyHtoDAsync_v2),
                cuMemcpyDtoHAsync_v2: load!(cuMemcpyDtoHAsync_v2),
                cuMemcpyDtoDAsync_v2: load!(cuMemcpyDtoDAsync_v2),
                cuModuleLoadDataEx: load!(cuModuleLoadDataEx),
                cuModuleUnload: load!(cuModuleUnload),
                cuModuleGetFunction: load!(cuModuleGetFunction),
                cuFuncSetAttribute: load!(cuFuncSetAttribute),
                cuLaunchKernel: load!(cuLaunchKernel),
                cuStreamBeginCapture_v2: load!(cuStreamBeginCapture_v2),
                cuStreamEndCapture: load!(cuStreamEndCapture),
                cuGraphInstantiateWithFlags: load!(cuGraphInstantiateWithFlags),
                cuGraphLaunch: load!(cuGraphLaunch),
                cuGraphExecDestroy: load!(cuGraphExecDestroy),
                cuGraphDestroy: load!(cuGraphDestroy),
                cuEventCreate: load!(cuEventCreate),
                cuEventRecord: load!(cuEventRecord),
                cuEventElapsedTime: load!(cuEventElapsedTime),
                cuEventDestroy_v2: load!(cuEventDestroy_v2),
            };
            if (api.cuInit)(0) != CUDA_SUCCESS {
                return None;
            }
            Some(api)
        })
        .as_ref()
}

/// Device metadata queried from `nvcuda.dll`.
#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub ordinal: c_int,
    pub name: String,
    pub total_mem_bytes: usize,
    pub sm_major: c_int,
    pub sm_minor: c_int,
    pub sm_count: c_int,
}

/// Owned CUDA device buffer (`CUdeviceptr`) with automatic `cuMemFree_v2` on drop.
pub struct CudaBuffer {
    pub ptr: CUdeviceptr,
    pub len: u64,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub fn alloc(bytes: u64) -> Result<Self, String> {
        let api = cuda_api().ok_or_else(|| "CUDA driver unavailable".to_string())?;
        let alloc_bytes = (bytes as usize).max(256);
        let mut ptr: CUdeviceptr = 0;
        let rc = unsafe { (api.cuMemAlloc_v2)(&mut ptr, alloc_bytes) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemAlloc_v2({alloc_bytes} B) failed: error {rc}"));
        }
        Ok(CudaBuffer { ptr, len: alloc_bytes as u64 })
    }

    pub fn zero_sync(&self) {
        if let Some(api) = cuda_api() {
            unsafe {
                let _ = (api.cuMemsetD8_v2)(self.ptr, 0, self.len as usize);
            }
        }
    }

    pub fn length(&self) -> u64 {
        self.len
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Some(api) = cuda_api() {
                unsafe {
                    let _ = (api.cuMemFree_v2)(self.ptr);
                }
            }
            self.ptr = 0;
        }
    }
}

pub fn query_device_info(ordinal: c_int) -> Result<CudaDeviceInfo, String> {
    let api = cuda_api().ok_or_else(|| "CUDA driver not found".to_string())?;
    unsafe {
        let mut count: c_int = 0;
        let rc = (api.cuDeviceGetCount)(&mut count);
        if rc != CUDA_SUCCESS || count <= ordinal {
            return Err(format!("No CUDA device at ordinal {ordinal} (count={count}, rc={rc})"));
        }
        let mut dev: CUdevice = 0;
        let rc = (api.cuDeviceGet)(&mut dev, ordinal);
        if rc != CUDA_SUCCESS {
            return Err(format!("cuDeviceGet failed: {rc}"));
        }
        let mut name_buf = [0u8; 256];
        let _ = (api.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, dev);
        let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
            .to_string_lossy()
            .trim()
            .to_string();
        let mut total_mem: usize = 0;
        let _ = (api.cuDeviceTotalMem_v2)(&mut total_mem, dev);
        let mut sm_major: c_int = 0;
        let mut sm_minor: c_int = 0;
        let mut sm_count: c_int = 0;
        let _ = (api.cuDeviceGetAttribute)(&mut sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        let _ = (api.cuDeviceGetAttribute)(&mut sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        let _ = (api.cuDeviceGetAttribute)(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        Ok(CudaDeviceInfo {
            ordinal,
            name,
            total_mem_bytes: total_mem,
            sm_major,
            sm_minor,
            sm_count,
        })
    }
}

/// Compile a PTX source string into a `CUmodule` using the NVIDIA driver's built-in JIT.
pub fn load_ptx_module(ptx: &str) -> Result<CUmodule, String> {
    let api = cuda_api().ok_or_else(|| "CUDA driver not found".to_string())?;
    let c_ptx = CString::new(ptx).map_err(|_| "PTX contains interior NUL byte".to_string())?;
    let mut err_buf = vec![0u8; 16384];
    let mut err_len: usize = err_buf.len();
    let mut opt_level: usize = 4;

    let mut options: [c_int; 3] = [
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_OPTIMIZATION_LEVEL,
    ];
    let mut opt_vals: [*mut c_void; 3] = [
        err_buf.as_mut_ptr() as *mut c_void,
        err_len as *mut c_void,
        opt_level as *mut c_void,
    ];
    let _ = &mut err_len;
    let _ = &mut opt_level;

    let mut module: CUmodule = std::ptr::null_mut();
    let rc = unsafe {
        (api.cuModuleLoadDataEx)(
            &mut module,
            c_ptx.as_ptr() as *const c_void,
            options.len() as c_uint,
            options.as_mut_ptr(),
            opt_vals.as_mut_ptr(),
        )
    };
    if rc != CUDA_SUCCESS {
        let log = unsafe {
            CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .to_string()
        };
        return Err(format!("cuModuleLoadDataEx failed (rc={rc}): {log}"));
    }
    Ok(module)
}

pub fn get_kernel(module: CUmodule, name: &str) -> Result<CUfunction, String> {
    let api = cuda_api().ok_or_else(|| "CUDA driver not found".to_string())?;
    let c_name = CString::new(name).map_err(|_| "invalid kernel name".to_string())?;
    let mut func: CUfunction = std::ptr::null_mut();
    let rc = unsafe { (api.cuModuleGetFunction)(&mut func, module, c_name.as_ptr()) };
    if rc != CUDA_SUCCESS {
        return Err(format!("cuModuleGetFunction('{name}') failed: rc={rc}"));
    }
    Ok(func)
}

#[inline]
pub unsafe fn launch_kernel(
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_bytes: u32,
    stream: CUstream,
    params: &mut [*mut c_void],
) -> Result<(), String> {
    let api = cuda_api().ok_or_else(|| "CUDA driver not found".to_string())?;
    let rc = (api.cuLaunchKernel)(
        func,
        grid.0,
        grid.1,
        grid.2,
        block.0,
        block.1,
        block.2,
        shared_bytes,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    );
    if rc != CUDA_SUCCESS {
        #[cfg(windows)]
        crate::cuda_guard::record(rc);
        return Err(format!("cuLaunchKernel failed: rc={rc}"));
    }
    Ok(())
}
