//! The flags of the title's file opens (`CreateFileW`, `CreateFileA`),
//! outside DirectStorage.
//!
//! `LARP_FILES_BUFFERED` (on by default; `0` or `off` turns it off): the
//! title's opens for reading (read access, no write access) that ask for
//! `FILE_FLAG_NO_BUFFERING` lose it and gain `FILE_FLAG_SEQUENTIAL_SCAN`
//! unless `FILE_FLAG_RANDOM_ACCESS` is set, so their reads go through the system's
//! file cache: a second start, or a second load of the same data, reads
//! from memory, and the cache reads ahead. Opens without
//! `FILE_FLAG_NO_BUFFERING` keep their flags either way: the cache already
//! serves them, and a read-ahead hint on archives read at random would
//! only waste reads. Off: the flags are passed through as the title gave
//! them.
//!
//! Promotion/removal plan: keep `LARP_FILES_BUFFERED` on by default with `=0`
//! kill-switch for A/B testing on RX 9070 XT; remove the kill-switch once A/B
//! confirms streaming gains with zero regressions.
//!
//! DirectStorage's own opens do not come through here
//! (`super::open_w_as_given`): its file handles are read at random by its
//! workers and keep the flags they were opened with.

use std::sync::OnceLock;

#[cfg(test)]
pub(super) const OVERLAPPED: u32 = 0x4000_0000;
pub(super) const NO_BUFFERING: u32 = 0x2000_0000;
pub(super) const RANDOM_ACCESS: u32 = 0x1000_0000;
pub(super) const SEQUENTIAL_SCAN: u32 = 0x0800_0000;

/// Whether the title's opens for reading go through the file cache
/// ([`flags_for`]): `LARP_FILES_BUFFERED`, read once.
pub(super) fn buffered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked(std::env::var_os("LARP_FILES_BUFFERED").as_deref());
        if !on {
            tracing::info!(
                "files: the title's opens for reading keep FILE_FLAG_NO_BUFFERING (LARP_FILES_BUFFERED=0)"
            );
        }
        on
    })
}

/// Whether `LARP_FILES_BUFFERED`'s value asks for buffered reads: unset or
/// anything but `0` and `off`.
fn asked(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// Whether an open with `access` reads and does not write.
fn for_reading(access: u32) -> bool {
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const GENERIC_ALL: u32 = 0x1000_0000;
    const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
    const FILE_READ_DATA: u32 = 0x1;
    const FILE_WRITE_DATA: u32 = 0x2;
    const FILE_APPEND_DATA: u32 = 0x4;
    let reads = access & (GENERIC_READ | FILE_READ_DATA) != 0;
    let writes = access
        & (GENERIC_WRITE | GENERIC_ALL | MAXIMUM_ALLOWED | FILE_WRITE_DATA | FILE_APPEND_DATA)
        != 0;
    reads && !writes
}

/// The flags an open is given: the title's `flags`, unless `buffered` and
/// the open is for reading past the cache (`NO_BUFFERING`); then without
/// `NO_BUFFERING`, and with `SEQUENTIAL_SCAN` unless `RANDOM_ACCESS` is set.
pub(super) fn flags_for(access: u32, flags: u32, buffered: bool) -> u32 {
    if !buffered || flags & NO_BUFFERING == 0 || !for_reading(access) {
        return flags;
    }
    let flags = flags & !NO_BUFFERING;
    if flags & RANDOM_ACCESS != 0 {
        flags
    } else {
        flags | SEQUENTIAL_SCAN
    }
}

/// Says once, the first time the title opens a file for reading past the
/// file cache, what it asked for and what the host was given, so the log
/// shows whether the title opens files that way at all, switch on or off.
pub(super) fn note(access: u32, flags: u32, given: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if flags & NO_BUFFERING == 0 || !for_reading(access) {
        return;
    }
    ONCE.call_once(|| {
        tracing::info!(
            access = format_args!("{access:#x}"),
            flags = format_args!("{flags:#x}"),
            given = format_args!("{given:#x}"),
            "files: the title opens files for reading with FILE_FLAG_NO_BUFFERING (the first; \
             LARP_FILES_BUFFERED gives them the file cache, now {})",
            if given & NO_BUFFERING == 0 {
                "on"
            } else {
                "off"
            },
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_unless_0_or_off() {
        assert!(asked(None));
        assert!(asked(Some("1".as_ref())));
        assert!(asked(Some("yes".as_ref())));
        assert!(!asked(Some("0".as_ref())));
        assert!(!asked(Some("off".as_ref())));
        assert!(!asked(Some("OFF".as_ref())));
    }

    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    const WRITE_THROUGH: u32 = 0x8000_0000;

    #[test]
    fn only_reads_lose_no_buffering_and_only_with_the_switch() {
        let title = NO_BUFFERING | OVERLAPPED | FILE_ATTRIBUTE_NORMAL;
        // Off: as the title gave them, whatever the access.
        for access in [
            GENERIC_READ,
            GENERIC_WRITE,
            GENERIC_READ | GENERIC_WRITE,
            0x1,
            0,
        ] {
            assert_eq!(flags_for(access, title, false), title);
        }
        // On, for reading: buffered, scanned in order.
        assert_eq!(
            flags_for(GENERIC_READ, title, true),
            OVERLAPPED | FILE_ATTRIBUTE_NORMAL | SEQUENTIAL_SCAN
        );
        assert_eq!(
            flags_for(0x1, NO_BUFFERING, true),
            SEQUENTIAL_SCAN,
            "FILE_READ_DATA reads"
        );
        // Opens the cache already serves keep their flags.
        assert_eq!(flags_for(GENERIC_READ, 0, true), 0);
        assert_eq!(flags_for(GENERIC_READ, OVERLAPPED | RANDOM_ACCESS, true), OVERLAPPED | RANDOM_ACCESS);
        // ... unless the title reads at random.
        assert_eq!(
            flags_for(GENERIC_READ, NO_BUFFERING | RANDOM_ACCESS, true),
            RANDOM_ACCESS
        );
        // On, but writing (or not reading): as the title gave them.
        for access in [
            GENERIC_WRITE,
            GENERIC_READ | GENERIC_WRITE,
            GENERIC_READ | 0x4,
            0x1000_0000,
            0x0200_0000,
            0,
        ] {
            assert_eq!(flags_for(access, title, true), title, "{access:#x}");
        }
        // A write-through unbuffered write open keeps both.
        let write = NO_BUFFERING | WRITE_THROUGH;
        assert_eq!(flags_for(GENERIC_READ | GENERIC_WRITE, write, true), write);
    }
}
