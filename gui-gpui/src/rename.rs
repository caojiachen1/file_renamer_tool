use super::*;
use std::os::windows::{ffi::OsStrExt, fs::OpenOptionsExt, io::AsRawHandle};
use windows_sys::Win32::Storage::FileSystem::*;

// Re-hash with write/delete sharing denied. Rename that same handle, with
// ReplaceIfExists=false, so a late conflict cannot overwrite another file.
pub(super) fn checked(
    row: &Row,
    algorithm: Algorithm,
    scratch: &mut [u8],
    cancel: &AtomicBool,
) -> Option<Status> {
    let Ok(mut file) = File::options()
        .access_mode(windows_sys::Win32::Foundation::GENERIC_READ | DELETE)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(&row.path)
    else {
        return Some(Status::WriteError);
    };
    let Ok(meta) = file.metadata() else {
        return Some(Status::ReadError);
    };
    if meta.len() != row.size || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Some(Status::Changed);
    }
    let hash = hash_reader(&mut file, algorithm, scratch, cancel);
    if cancel.load(Relaxed) {
        return None;
    }
    let Ok(hash) = hash else {
        return Some(Status::ReadError);
    };
    if Path::new(&row.target).file_stem() != Some(hash.as_ref()) {
        return Some(Status::Changed);
    }
    let Ok(target) = std::path::absolute(row.path.with_file_name(&row.target)) else {
        return Some(Status::WriteError);
    };
    let name: Vec<u16> = target.as_os_str().encode_wide().collect();
    let bytes = name.len() * 2;
    let len = size_of::<FILE_RENAME_INFO>() + bytes;
    // Aligned backing store with space for the variable UTF-16 tail and NUL.
    let mut storage = vec![0usize; len.div_ceil(size_of::<usize>())];
    let info = storage.as_mut_ptr().cast::<FILE_RENAME_INFO>();
    // SAFETY: storage is zero-initialized, pointer-aligned and lives through the
    // synchronous call. FileNameLength excludes the trailing zero.
    let ok = unsafe {
        (*info).FileNameLength = bytes as u32;
        std::ptr::copy_nonoverlapping(
            name.as_ptr(),
            std::ptr::addr_of_mut!((*info).FileName).cast(),
            name.len(),
        );
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileRenameInfo,
            info.cast(),
            len as u32,
        )
    };
    Some(if ok != 0 {
        Status::Renamed
    } else {
        match std::io::Error::last_os_error().raw_os_error() {
            Some(80 | 183) => Status::Conflict,
            _ => Status::WriteError,
        }
    })
}
