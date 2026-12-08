//! WDDM video-memory residency priorities (`ID3D12Device1::SetResidencyPriority`).
//!
//! D3D12's default is `D3D12_RESIDENCY_PRIORITY_NORMAL` for every heap and
//! committed resource. Tiered priorities are enabled by default only on
//! adapters reporting at least 7 GiB of dedicated VRAM (the 8 GiB card class).
//! A/B reports show tagging can help that class but regress 6 GiB cards, where
//! pinning hot render targets can leave too little room for WDDM eviction.
//!
//! This module assigns a four-tier priority hierarchy strictly within D3D12's
//! guaranteed non-privileged range (`LOW`..=`HIGH`; `MAXIMUM` is avoided per
//! Microsoft's D3D12 guidance because it is not guaranteed on all systems):
//!
//! - [`Priority::Critical`] (`D3D12_RESIDENCY_PRIORITY_HIGH`, `0xA001_0000`):
//!   committed render targets, depth-stencil textures and depth twins, frame
//!   generation and sharpening surfaces, and card-local buffer heaps (`heaps::Kind::Card`).
//! - [`Priority::Elevated`] (`0x9000_0000`, midpoint between `NORMAL` and `HIGH`):
//!   committed unordered-access textures, shader-writable card buffers, and
//!   CPU-visible VRAM (`GPU_UPLOAD` / NVAPI CVV) allocations.
//! - *(Untouched WDDM default `NORMAL`, `0x7800_0000`)*: read-only streamed and
//!   sampled textures, so WDDM trims cold streamed textures before hot targets.
//! - [`Priority::Low`] (`D3D12_RESIDENCY_PRIORITY_LOW`, `0x5000_0000`):
//!   system-memory upload, read-back, and shared staging heaps/buffers.
//!
//! Note: D3D12 requires `SetResidencyPriority` to be called on committed
//! resources or on the owning `ID3D12Heap` (never on placed resources).
//!
//! Set `LARP_RESIDENCY_PRIORITY=1` to force priorities on any adapter, or
//! `0`/`off`/`false`/`no` to disable them regardless of adapter memory.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Foundation::{E_NOINTERFACE, E_NOTIMPL};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESIDENCY_PRIORITY, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW,
    ID3D12Device, ID3D12Device1, ID3D12Heap, ID3D12Pageable, ID3D12Resource,
};
use windows::core::Interface;

/// Midpoint between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and
/// `D3D12_RESIDENCY_PRIORITY_HIGH` (`0xA001_0000`).
const PRIORITY_ELEVATED: D3D12_RESIDENCY_PRIORITY = D3D12_RESIDENCY_PRIORITY(0x9000_0000_u32 as i32);

/// Residency tier for a committed resource or `ID3D12Heap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Priority {
    /// Render targets, depth-stencil buffers, frame-gen/sharpening surfaces,
    /// and card-local buffer heaps (`D3D12_RESIDENCY_PRIORITY_HIGH`).
    Critical,
    /// Shader-writable UAV textures, card UAV buffers, and CPU-visible VRAM
    /// buffers (strictly above WDDM `NORMAL`, below `Critical`).
    Elevated,
    /// System-memory upload, read-back, and shared staging allocations
    /// (`D3D12_RESIDENCY_PRIORITY_LOW`).
    Low,
}

impl Priority {
    #[inline]
    pub(crate) const fn raw(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Critical => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Elevated => PRIORITY_ELEVATED,
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
        }
    }

    #[inline]
    const fn bucket(self) -> usize {
        match self {
            Self::Critical => 0,
            Self::Elevated => 1,
            Self::Low => 2,
        }
    }
}

/// Applied residency priority calls by tier (`[Critical, Elevated, Low]`) plus failures.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Cleared once if the runtime reports `ID3D12Device1` / `SetResidencyPriority` unsupported.
static SUPPORTED: AtomicBool = AtomicBool::new(true);

const MIN_DEFAULT_DEDICATED_VRAM_BYTES: u64 = 7 * 1024 * 1024 * 1024;

fn flag_setting(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    value.map(|v| {
        v.to_str().map(str::trim).is_none_or(|v| {
            v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
                && !v.eq_ignore_ascii_case("no")
        })
    })
}

fn default_enabled_for_dedicated_vram(dedicated_vram_bytes: u64) -> bool {
    dedicated_vram_bytes >= MIN_DEFAULT_DEDICATED_VRAM_BYTES
}

fn enabled_for_dedicated_vram(
    dedicated_vram_bytes: u64,
    override_setting: Option<bool>,
) -> bool {
    override_setting.unwrap_or_else(|| default_enabled_for_dedicated_vram(dedicated_vram_bytes))
}

/// Whether WDDM residency priority tagging is active (default on at 7 GiB+
/// reported dedicated VRAM).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(on) = ON.get() {
        return *on;
    }

    let override_setting =
        flag_setting(std::env::var_os("LARP_RESIDENCY_PRIORITY").as_deref());
    let Some(host) = crate::host::host_if_initialized() else {
        // Do not permanently cache the conservative pre-host answer. The first
        // resource can be created while the host is still being published.
        return override_setting.unwrap_or(false);
    };
    let dedicated_vram_bytes = host.adapter_memory();
    let on = enabled_for_dedicated_vram(dedicated_vram_bytes, override_setting);
    *ON.get_or_init(|| {
        tracing::info!(
            on,
            dedicated_vram_mib = dedicated_vram_bytes / (1024 * 1024),
            override_setting = ?override_setting,
            "residency: WDDM tiered residency priorities (LARP_RESIDENCY_PRIORITY)"
        );
        on
    })
}

/// Classifies a committed texture's `D3D12_RESOURCE_FLAGS` bitmask into a
/// residency tier, or `None` to leave read-only/streamed textures at WDDM's
/// default `NORMAL` priority.
///
/// Bit definitions match `D3D12_RESOURCE_FLAGS`:
/// `0x1` = `ALLOW_RENDER_TARGET`, `0x2` = `ALLOW_DEPTH_STENCIL`,
/// `0x4` = `ALLOW_UNORDERED_ACCESS`.
#[inline]
pub(crate) const fn for_texture_flags(flags: u32) -> Option<Priority> {
    const ALLOW_RENDER_TARGET: u32 = 1;
    const ALLOW_DEPTH_STENCIL: u32 = 2;
    const ALLOW_UNORDERED_ACCESS: u32 = 4;
    if flags & (ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL) != 0 {
        Some(Priority::Critical)
    } else if flags & ALLOW_UNORDERED_ACCESS != 0 {
        Some(Priority::Elevated)
    } else {
        None
    }
}

/// Sets the WDDM residency priority of a **committed** `ID3D12Resource`.
///
/// Must not be called on placed resources (call [`set_heap`] on their owning
/// `ID3D12Heap` instead).
pub(crate) fn set_resource(device: &ID3D12Device, resource: &ID3D12Resource, priority: Priority) {
    if !enabled() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

/// Sets the WDDM residency priority of an `ID3D12Heap` (covering all resources
/// placed inside it).
pub(crate) fn set_heap(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    if !enabled() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

fn set_pageable(device: &ID3D12Device, pageable: &ID3D12Pageable, priority: Priority) {
    let Ok(device1) = device.cast::<ID3D12Device1>() else {
        if SUPPORTED.swap(false, Ordering::Relaxed) {
            tracing::info!("residency: ID3D12Device1 unavailable; leaving default residency priorities");
        }
        return;
    };
    let objects = [Some(pageable.clone())];
    let priorities = [priority.raw()];
    // SAFETY: `objects` and `priorities` are valid 1-element arrays backed by a live pageable.
    let result = unsafe { device1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
    match result {
        Ok(()) => {
            COUNTS[priority.bucket()].fetch_add(1, Ordering::Relaxed);
        }
        Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
            if SUPPORTED.swap(false, Ordering::Relaxed) {
                tracing::info!(error = %e, "residency: SetResidencyPriority unsupported; leaving default priorities");
            }
        }
        Err(e) => {
            COUNTS[3].fetch_add(1, Ordering::Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %e, ?priority, "residency: SetResidencyPriority failed (said once)");
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn counts() -> [u64; 4] {
    [
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed),
        COUNTS[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESIDENCY_PRIORITY_HIGH,
        D3D12_RESIDENCY_PRIORITY_LOW, D3D12_RESIDENCY_PRIORITY_MAXIMUM, D3D12_RESIDENCY_PRIORITY_MINIMUM,
        D3D12_RESIDENCY_PRIORITY_NORMAL, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12CreateDevice, ID3D12Device,
        ID3D12Heap, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    use super::{
        Priority, counts, enabled_for_dedicated_vram, flag_setting, for_texture_flags, set_heap,
        set_resource,
    };

    #[test]
    fn env_flag_parses_explicit_overrides() {
        assert_eq!(flag_setting(None), None);
        assert_eq!(flag_setting(Some(OsStr::new(""))), Some(true));
        assert_eq!(flag_setting(Some(OsStr::new("1"))), Some(true));
        assert_eq!(flag_setting(Some(OsStr::new("on"))), Some(true));
        assert_eq!(flag_setting(Some(OsStr::new("true"))), Some(true));
        for off in [
            "0", "off", "OFF", "false", "FALSE", "no", "NO", " 0 ", "off\r\n", "\tfalse ",
        ] {
            assert_eq!(
                flag_setting(Some(OsStr::new(off))),
                Some(false),
                "{off:?} should disable residency priorities"
            );
        }
    }

    #[test]
    fn low_vram_defaults_to_normal_but_explicit_override_wins() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        assert!(!enabled_for_dedicated_vram(0, None));
        assert!(!enabled_for_dedicated_vram(6 * GIB, None));
        assert!(!enabled_for_dedicated_vram(7 * GIB - 1, None));
        assert!(enabled_for_dedicated_vram(7 * GIB, None));
        assert!(enabled_for_dedicated_vram(7_956 * MIB, None));
        assert!(enabled_for_dedicated_vram(8 * GIB, None));
        assert!(enabled_for_dedicated_vram(12 * GIB, None));
        assert!(enabled_for_dedicated_vram(6 * GIB, Some(true)));
        assert!(!enabled_for_dedicated_vram(12 * GIB, Some(false)));
    }

    #[test]
    fn priority_ordering_stays_within_d3d12_guaranteed_range() {
        let min = D3D12_RESIDENCY_PRIORITY_MINIMUM.0 as u32;
        let low = Priority::Low.raw().0 as u32;
        let normal = D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32;
        let elevated = Priority::Elevated.raw().0 as u32;
        let critical = Priority::Critical.raw().0 as u32;
        let max = D3D12_RESIDENCY_PRIORITY_MAXIMUM.0 as u32;

        assert_eq!(low, D3D12_RESIDENCY_PRIORITY_LOW.0 as u32);
        assert_eq!(critical, D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32);
        assert!(min < low);
        assert!(low < normal);
        assert!(normal < elevated);
        assert!(elevated < critical);
        assert!(critical < max);
    }

    #[test]
    fn texture_flags_classify_targets_uavs_and_read_only_textures() {
        // Plain read-only / streamed texture -> untouched WDDM NORMAL.
        assert_eq!(for_texture_flags(0), None);
        // Deny-shader-resource (0x8) without RT/DS/UAV -> untouched NORMAL.
        assert_eq!(for_texture_flags(0x8), None);
        // Render target, depth-stencil, or combined with UAV -> Critical.
        assert_eq!(for_texture_flags(0x1), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x2), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x1 | 0x4), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x2 | 0x4), Some(Priority::Critical));
        // Compute UAV-only texture -> Elevated.
        assert_eq!(for_texture_flags(0x4), Some(Priority::Elevated));
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn set_residency_priority_succeeds_for_all_tiers_on_hardware() {
        // SAFETY: this ignored hardware test is run in isolation; force the
        // opt-in so it still exercises SetResidencyPriority on low-VRAM hosts.
        unsafe { std::env::set_var("LARP_RESIDENCY_PRIORITY", "1") };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device missing");

        let before = counts();

        // 1. Committed DEFAULT UAV buffer -> Elevated.
        let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let uav_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 65536,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut uav_buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &uav_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut uav_buf,
            )
        }
        .expect("CreateCommittedResource (default) failed");
        set_resource(&device, uav_buf.as_ref().unwrap(), Priority::Elevated);

        // 2. Committed UPLOAD buffer -> Low.
        let upload_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let upload_desc = D3D12_RESOURCE_DESC { Flags: Default::default(), ..uav_desc };
        let mut upload_buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed upload buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &upload_heap,
                D3D12_HEAP_FLAG_NONE,
                &upload_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut upload_buf,
            )
        }
        .expect("CreateCommittedResource (upload) failed");
        set_resource(&device, upload_buf.as_ref().unwrap(), Priority::Low);

        // 3. Card ID3D12Heap -> Critical.
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 65536,
            Properties: default_heap,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut card_heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation.
        unsafe { device.CreateHeap(&heap_desc, &mut card_heap) }.expect("CreateHeap failed");
        set_heap(&device, card_heap.as_ref().unwrap(), Priority::Critical);

        let after = counts();
        assert_eq!(after[0] - before[0], 1, "Critical heap priority should succeed");
        assert_eq!(after[1] - before[1], 1, "Elevated resource priority should succeed");
        assert_eq!(after[2] - before[2], 1, "Low resource priority should succeed");
        assert_eq!(after[3] - before[3], 0, "no SetResidencyPriority errors expected");
    }
}
