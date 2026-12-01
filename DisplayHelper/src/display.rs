//! RAM-only display frame source cropping the centered square region on GPU.

use std::time::{Duration, Instant};

use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_DEVICE_REMOVED,
    DXGI_ERROR_DEVICE_RESET, DXGI_ERROR_INVALID_CALL, DXGI_ERROR_NOT_CURRENTLY_AVAILABLE,
    DXGI_ERROR_SESSION_DISCONNECTED, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
    IDXGIAdapter, IDXGIFactory1, IDXGIOutput1, IDXGIOutput5, IDXGIOutputDuplication, IDXGIResource,
};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::core::{HRESULT, Interface};

/// Outcome of a single non-blocking duplication poll.
pub enum CaptureStatus {
    /// New centered RGB frame written into the caller buffer.
    Updated(Instant),
    /// Timeout reached with no desktop update; previous buffer remains valid.
    Unchanged,
}

/// Auto-recovering DXGI Desktop Duplication center-cropper.
pub struct DxgiCapture {
    display: u32,
    side: u32,
    state: Option<Session>,
}

struct Session {
    context: ID3D11DeviceContext,
    dupl: IDXGIOutputDuplication,
    staging: ID3D11Texture2D,
    staging_fmt: DXGI_FORMAT,
    full_width: u32,
    full_height: u32,
    has_surface: bool,
    qpc_frequency: u64,
    device: ID3D11Device,
}

impl DxgiCapture {
    /// Initializes DXGI duplication for `display` and prepares a `side x side` staging crop.
    pub fn new(display: u32, side: u32) -> Result<Self, String> {
        let mut cap = Self {
            display,
            side,
            state: None,
        };
        cap.state = Some(Session::open(display, side)?);
        Ok(cap)
    }

    /// Full desktop resolution reported by the duplicated DXGI output.
    pub fn full_dimensions(&self) -> (u16, u16) {
        match &self.state {
            Some(s) => (s.full_width as u16, s.full_height as u16),
            None => (0, 0),
        }
    }

    /// Captures the center `side x side` ROI into `rgb_out` (length must equal `side*side*3`).
    /// Rebuilds the DXGI session transparently if the desktop mode/session changes.
    pub fn capture_center(&mut self, timeout_ms: u32, rgb_out: &mut [u8]) -> Result<CaptureStatus, String> {
        debug_assert_eq!(rgb_out.len(), (self.side * self.side * 3) as usize);
        if self.state.is_none() {
            self.state = Some(Session::open(self.display, self.side)?);
        }

        let res = {
            let sess = self.state.as_mut().expect("session present");
            sess.grab_into(self.side, timeout_ms, rgb_out)
        };
        match res {
            Ok(status) => Ok(status),
            Err(CaptureErr::ResetNeeded(msg)) => {
                self.state = None;
                Err(msg)
            }
            Err(CaptureErr::Fatal(msg)) => Err(msg),
        }
    }
}

enum CaptureErr {
    ResetNeeded(String),
    Fatal(String),
}

impl Session {
    fn open(display: u32, side: u32) -> Result<Self, String> {
        unsafe {
            let factory: IDXGIFactory1 =
                CreateDXGIFactory1().map_err(|e| format!("display factory: {e}"))?;

            // Walk all adapters and their outputs so multi-GPU / Optimus laptops resolve cleanly.
            let mut global_idx = 0u32;
            let mut adapter_idx = 0u32;
            let (chosen_adapter, chosen_output) = loop {
                let Ok(adapter) = factory.EnumAdapters1(adapter_idx) else {
                    return Err(format!("monitor index {display} not found"));
                };
                let mut out_idx = 0u32;
                let found = loop {
                    let Ok(output) = adapter.EnumOutputs(out_idx) else {
                        break None;
                    };
                    if global_idx == display {
                        break Some(output);
                    }
                    global_idx += 1;
                    out_idx += 1;
                };
                if let Some(output) = found {
                    break (adapter, output);
                }
                adapter_idx += 1;
            };

            let output1: IDXGIOutput1 = chosen_output
                .cast()
                .map_err(|e| format!("display output: {e}"))?;
            let adapter_base: IDXGIAdapter = chosen_adapter
                .cast()
                .map_err(|e| format!("display adapter: {e}"))?;
            let mut device = None;
            let mut context = None;
            D3D11CreateDevice(
                Some(&adapter_base),
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .map_err(|e| format!("graphics device: {e}"))?;

            let device = device.ok_or("graphics device unavailable")?;
            let context = context.ok_or("graphics context unavailable")?;

            // Prefer DuplicateOutput1 (Windows 10+) so 10-bit/HDR fullscreen swapchains pass through directly.
            let supported_formats = [
                DXGI_FORMAT_B8G8R8A8_UNORM,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_R10G10B10A2_UNORM,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ];
            let dupl = if let Ok(output5) = chosen_output.cast::<IDXGIOutput5>()
                && let Ok(d) = output5.DuplicateOutput1(&device, 0, &supported_formats)
            {
                d
            } else {
                output1
                    .DuplicateOutput(&device)
                    .map_err(|e| format!("display attach: {e}"))?
            };
            let dupl_desc = dupl.GetDesc();
            let full_width = dupl_desc.ModeDesc.Width.max(1);
            let full_height = dupl_desc.ModeDesc.Height.max(1);

            let staging_fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
            let staging = create_staging(&device, side, staging_fmt)?;
            let mut frequency = 0;
            QueryPerformanceFrequency(&mut frequency)
                .map_err(|e| format!("display clock: {e}"))?;

            Ok(Self {
                context,
                dupl,
                staging,
                staging_fmt,
                full_width,
                full_height,
                has_surface: false,
                qpc_frequency: frequency as u64,
                device,
            })
        }
    }

    fn grab_into(
        &mut self,
        side: u32,
        timeout_ms: u32,
        rgb_out: &mut [u8],
    ) -> Result<CaptureStatus, CaptureErr> {
        let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut resource: Option<IDXGIResource> = None;
        unsafe {
            if let Err(err) = self.dupl.AcquireNextFrame(timeout_ms, &mut info, &mut resource) {
                let code = err.code();
                if code == DXGI_ERROR_WAIT_TIMEOUT {
                    return Ok(CaptureStatus::Unchanged);
                }
                if is_reset_error(code) {
                    return Err(CaptureErr::ResetNeeded(format!("display reset: {err}")));
                }
                return Err(CaptureErr::Fatal(format!("frame acquire: {err}")));
            }
        }
        let _guard = FrameReleaseGuard(&self.dupl);

        // Skip pointer-only wakes without dropping hardware-flipped fullscreen frames.
        if self.has_surface
            && info.LastPresentTime == 0
            && info.AccumulatedFrames == 0
            && info.LastMouseUpdateTime != 0
        {
            return Ok(CaptureStatus::Unchanged);
        }

        let Some(res) = resource else {
            return Ok(CaptureStatus::Unchanged);
        };
        let acquired_at = Instant::now();
        let sampled_at = if info.LastPresentTime != 0 {
            let mut counter = 0;
            unsafe { QueryPerformanceCounter(&mut counter) }
                .map_err(|e| CaptureErr::Fatal(format!("display clock: {e}")))?;
            acquired_at - presentation_age(counter, info.LastPresentTime, self.qpc_frequency)
        } else {
            // Some surface updates have no presentation timestamp.
            acquired_at
        };
        let src_tex: ID3D11Texture2D = res
            .cast()
            .map_err(|e| CaptureErr::Fatal(format!("display frame: {e}")))?;
        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { src_tex.GetDesc(&mut src_desc) };

        if src_desc.Width != self.full_width || src_desc.Height != self.full_height {
            return Err(CaptureErr::ResetNeeded("display dimensions changed".into()));
        }

        if src_desc.Format != self.staging_fmt {
            self.staging = create_staging(&self.device, side, src_desc.Format)
                .map_err(CaptureErr::Fatal)?;
            self.staging_fmt = src_desc.Format;
        }

        let copy_w = self.full_width.min(side);
        let copy_h = self.full_height.min(side);
        let src_x = (self.full_width - copy_w) / 2;
        let src_y = (self.full_height - copy_h) / 2;
        let dst_x = (side - copy_w) / 2;
        let dst_y = (side - copy_h) / 2;

        if copy_w < side || copy_h < side {
            rgb_out.fill(0);
        }

        let src_box = D3D11_BOX {
            left: src_x,
            top: src_y,
            front: 0,
            right: src_x + copy_w,
            bottom: src_y + copy_h,
            back: 1,
        };

        unsafe {
            self.context.CopySubresourceRegion(
                &self.staging,
                0,
                dst_x,
                dst_y,
                0,
                &src_tex,
                0,
                Some(&src_box),
            );

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| CaptureErr::Fatal(format!("frame map: {e}")))?;

            let decode_res = decode_rows(
                mapped.pData as *const u8,
                mapped.RowPitch as usize,
                self.staging_fmt,
                side as usize,
                dst_x as usize,
                dst_y as usize,
                copy_w as usize,
                copy_h as usize,
                rgb_out,
            );
            self.context.Unmap(&self.staging, 0);
            decode_res.map_err(CaptureErr::Fatal)?;
        }

        self.has_surface = true;
        Ok(CaptureStatus::Updated(sampled_at))
    }
}

fn presentation_age(counter: i64, present: i64, frequency: u64) -> Duration {
    let ticks = counter.saturating_sub(present).max(0) as u128;
    let nanos = ticks * 1_000_000_000 / u128::from(frequency);
    Duration::from_nanos(nanos.min(u128::from(u64::MAX)) as u64)
}

#[cfg(test)]
mod clock_tests {
    use super::*;

    #[test]
    fn converts_present_counter_to_age_without_using_system_time() {
        assert_eq!(presentation_age(6_150_000, 6_000_000, 10_000_000), Duration::from_millis(15));
        assert_eq!(presentation_age(100, 101, 10_000_000), Duration::ZERO);
    }
}

struct FrameReleaseGuard<'a>(&'a IDXGIOutputDuplication);

impl Drop for FrameReleaseGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.ReleaseFrame();
        }
    }
}

fn is_reset_error(code: HRESULT) -> bool {
    code == DXGI_ERROR_ACCESS_LOST
        || code == DXGI_ERROR_INVALID_CALL
        || code == DXGI_ERROR_SESSION_DISCONNECTED
        || code == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE
        || code == DXGI_ERROR_DEVICE_REMOVED
        || code == DXGI_ERROR_DEVICE_RESET
}

fn create_staging(
    device: &ID3D11Device,
    side: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D11Texture2D, String> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: side,
        Height: side,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
    };
    let mut tex = None;
    unsafe {
        device
            .CreateTexture2D(&desc, None, Some(&mut tex))
            .map_err(|e| format!("frame buffer: {e}"))?;
    }
    tex.ok_or_else(|| "frame buffer unavailable".to_owned())
}

#[allow(clippy::too_many_arguments)]
unsafe fn decode_rows(
    src_ptr: *const u8,
    row_pitch: usize,
    format: DXGI_FORMAT,
    side: usize,
    dst_x: usize,
    dst_y: usize,
    copy_w: usize,
    copy_h: usize,
    rgb_out: &mut [u8],
) -> Result<(), String> {
    let bpp = match format {
        DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
        DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R10G10B10A2_UNORM => 4,
        other => return Err(format!("unsupported display format: {}", other.0)),
    };

    for row in 0..copy_h {
        let y = dst_y + row;
        let src_row = unsafe {
            std::slice::from_raw_parts(src_ptr.add(y * row_pitch + dst_x * bpp), copy_w * bpp)
        };
        let dst_row = &mut rgb_out[(y * side + dst_x) * 3..(y * side + dst_x + copy_w) * 3];

        match format {
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                for (px, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(3)) {
                    dst[0] = px[2];
                    dst[1] = px[1];
                    dst[2] = px[0];
                }
            }
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
                for (px, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(3)) {
                    dst[0] = px[0];
                    dst[1] = px[1];
                    dst[2] = px[2];
                }
            }
            DXGI_FORMAT_R10G10B10A2_UNORM => {
                for (px, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(3)) {
                    let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    dst[0] = ((v & 0x3FF) >> 2) as u8;
                    dst[1] = (((v >> 10) & 0x3FF) >> 2) as u8;
                    dst[2] = (((v >> 20) & 0x3FF) >> 2) as u8;
                }
            }
            DXGI_FORMAT_R16G16B16A16_FLOAT => {
                for (px, dst) in src_row.chunks_exact(8).zip(dst_row.chunks_exact_mut(3)) {
                    dst[0] = f16_to_srgb_u8(u16::from_le_bytes([px[0], px[1]]));
                    dst[1] = f16_to_srgb_u8(u16::from_le_bytes([px[2], px[3]]));
                    dst[2] = f16_to_srgb_u8(u16::from_le_bytes([px[4], px[5]]));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Fast linear f16 -> sRGB u8 curve for HDR desktops.
fn f16_to_srgb_u8(bits: u16) -> u8 {
    let sign = (bits >> 15) & 1;
    if sign != 0 {
        return 0;
    }
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as f32 / 1024.0;
    let linear = if exp == 0 {
        frac * 2f32.powi(-14)
    } else if exp == 31 {
        1.0
    } else {
        (1.0 + frac) * 2f32.powi(exp - 15)
    };
    let c = linear.clamp(0.0, 1.0);
    let srgb = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0 + 0.5) as u8
}
