# File Renamer Tool

A batch file renaming tool that uses hash algorithms (MD5, SHA1, SHA256, SHA512, CRC32, BLAKE2B) to rename files. Available as CLI tools (C++ and Rust), a Tauri desktop application, and GPUI, egui and iced native GUIs.

## GPUI desktop edition for Windows

Build with Rust (MSVC), Visual Studio C++ build tools and a Windows SDK with `fxc.exe`. The script detects the SDK installation, including installations outside the system drive. Set `GPUI_FXC_PATH` to override detection.

```powershell
.\gui-gpui\build.ps1 -Test -Benchmark
.\gui-gpui\target\release\FileRenamer.exe
```

Choose a folder with **Ctrl+O**, drop it onto the window, or paste a path with **Ctrl+V**. Each starts a read-only preview. Passing a directory on the command line fills the path without starting the scan. Press **F5** to rescan after changing settings. The default scans common image extensions in the selected directory. Enable **子目录** for recursion. Directory entries marked as reparse points are skipped.

- Click the read mode to cycle through **自动读取** (default), **稳速读取** and **缓存读取**. Auto budgets buffered reads using 80% of available physical memory at scan start. This is a routing estimate, with no memory reservation. Files of at least 64 KiB that exceed the remaining budget use aligned direct reads. Steady uses direct reads from 64 KiB onward. Cached uses the Windows file cache throughout. Direct reads fall back to buffered I/O if necessary. Every preview still reads and hashes each matching file in full.
- Automatic preview concurrency starts at up to four workers to reduce contention when opening many tiny files. A matching file of at least 64 KiB during the first queue window raises the pool to the CPU-based limit. The thread button shows the limit before scanning and the actual pool size during and after a preview. Use **−** or **+** to set a fixed count and click the count to restore automatic selection. Rename execution retains its own limit of 32 workers.
- The engine starts hashing while reading directory entries, distributes work across threads and mixes queued files instead of sorting by size. The UI draws only visible rows and refreshes counters in batches. The preview and collision index use memory proportional to the file count. File names and digests are not written to a log.
- Select a row to inspect its path and copy the proposed name with **Ctrl+C**. Use **Home** and **End** to jump through the list. Select **冲突与失败** to review problems after the scan.
- Right-click a row to open the file, reveal it in Explorer, or copy the original name, target name, digest or current path. Successful renames use the new path. Right-click the empty list area to choose a folder or rescan. Press **Esc** to dismiss the menu.
- Drag the scrollbar thumb anywhere across the window while holding the left mouse button. Clicking the track jumps to that position. Releasing the button or switching windows ends the drag.
- **执行重命名** requires a completed preview and confirmation. Duplicate targets are skipped. The app verifies the digest again on the open file handle and renames without replacing an existing file. **Esc** stops work. Completed renames remain in place and there is no automatic undo.

### Aggregate-only benchmark

Omit the thread count or use `0` for automatic concurrency. A positive count fixes the pool size (up to 64). The output reports the final worker count.

```powershell
.\gui-gpui\target\release\examples\throughput.exe 'D:\SampleImages'
.\gui-gpui\target\release\examples\throughput.exe 'D:\SampleImages' 24
.\gui-gpui\target\release\examples\throughput.exe 'D:\SampleImages' 24 steady
.\gui-gpui\target\release\examples\throughput.exe 'D:\SampleImages' 24 cached
```

These commands run a recursive MD5 preview without opening the GUI. They print totals, first result and enumeration timings, and throughput over five equal-count groups. Enumeration overlaps hashing. The measured duration excludes GUI startup and rename execution. Compare repeated runs on the same files with similar background disk activity. An initial burst from the OS cache can raise the average while increasing variation between groups.

## Project Structure

```
FileRenamerTool/
├── cpp/                    # C++ CLI implementation
│   ├── file_renamer_cli.cpp
│   ├── CMakeLists.txt
│   └── build.bat
├── rust/                   # Rust library + CLI
│   ├── Cargo.toml
│   ├── build.bat
│   └── src/
├── gui-gpui/               # GPUI desktop application and parallel preview engine
├── gui-iced/               # iced native GUI
├── gui/                    # egui native GUI
│   ├── Cargo.toml
│   └── src/
├── src-tauri/              # Tauri desktop application
│   ├── src/
│   ├── Cargo.toml
│   └── tauri.conf.json
└── package.json
```

## CLI Versions

Both C++ and Rust versions provide identical functionality with the same command-line interface.

### C++ Version

Uses Windows CryptoAPI for hash computation. Built with Visual Studio and CMake.

**Requirements:**
- Windows 10/11
- Visual Studio 2022 with C++ development tools
- CMake 3.20 or later

**Build:**
```cmd
cd cpp
build.bat
```

### Rust Version

Uses SIMD-optimized hash libraries (md-5, sha1, sha2, crc32fast, blake2). Generally faster than the C++ version due to optimized crypto implementations.

**Requirements:**
- Windows 10/11
- Rust toolchain (https://rustup.rs/)

**Build:**
```cmd
cd rust
build.bat
```

### CLI Usage

Both versions share the same interface:

```cmd
file_renamer.exe <directory> [options]
```

**Options:**
- `-a, --algorithm <hash>`: Hash algorithm (MD5, SHA1, SHA256, SHA512, CRC32, BLAKE2B) [default: MD5]
- `-r, --recursive`: Scan subdirectories recursively
- `-e, --execute`: Execute renaming (default is preview mode)
- `-x, --extensions <ext>`: Only process files with specified extensions (e.g., jpg,png,txt)
- `-y, --yes`: Auto-confirm without user interaction
- `-t, --threads <n>`: Number of processing threads [default: auto-detect]
- `-b, --batch <n>`: Batch size for processing [default: auto-calculate]
- `--single-thread`: Use single-threaded processing
- `--multi-thread`: Use multi-threaded processing [default]
- `--batch-mode`: Use batch processing mode (best for large datasets)
- `-h, --help`: Show help message

**Examples:**
```cmd
# Preview all files with MD5
file_renamer.exe C:\MyFiles

# Preview only jpg and png files
file_renamer.exe C:\MyFiles -x jpg,png

# Execute renaming with SHA256, recursive
file_renamer.exe C:\MyFiles -a SHA256 -r -e

# Execute renaming for txt files using 8 threads
file_renamer.exe C:\MyFiles -e -x txt -t 8

# Auto-confirm execution
file_renamer.exe C:\MyFiles -e -y
```

## Legacy egui Native GUI

A native desktop application built with egui, featuring a Fluent Design dark theme.

**Features:**
- Native GPU-accelerated rendering
- Fluent Design dark theme (accent colors, rounded corners, clean typography)
- Real-time streaming output with scrollable text area
- All CLI options available in the GUI
- Direct library integration (no external process spawning)

**Build:**
```cmd
cd gui
cargo build --release
```

**Run:**
```cmd
gui\target\release\FileRenamer.exe
```

## Tauri Desktop Application

A desktop GUI built with Tauri 2, providing a visual interface for the CLI tool.

**Features:**
- Browse and select directories
- Choose hash algorithm and processing mode
- Configure thread count and batch size
- Real-time streaming output
- Start/stop processing

**Development:**
```cmd
npm install
npm run dev
```

**Build:**
```cmd
npm run build
```

The Tauri app looks for the CLI executable in the following order:
1. `file_renamer.exe` (project root)
2. `rust/target/release/file_renamer.exe`
3. `rust/target/debug/file_renamer.exe`
4. `cpp/build/Release/file_renamer_cli.exe`
5. `cpp/build/Debug/file_renamer_cli_d.exe`

## How It Works

1. **Scan**: The tool scans the specified directory for files
2. **Filter**: Applies extension filters if specified
3. **Hash**: Calculates the hash value using the selected algorithm
4. **Rename**: Renames files to `<hash>.<extension>` format

## Safety Features

- **Preview mode by default**: Shows what changes will be made without executing
- **Confirmation prompt**: Asks for confirmation before executing rename operations
- **Duplicate detection**: Warns if target filename already exists
- **Error handling**: Graceful error handling with detailed messages

## Error Reporting

The tool provides comprehensive error reporting for failed rename operations:

- **FILE_EXISTS**: Target filename already exists
- **FILE_READONLY**: Source file has read-only attribute
- **SOURCE_ACCESS_ERROR**: Permission denied or file locked
- **RENAME_FAILED_5**: Access denied
- **RENAME_FAILED_32**: File locked by another process
- **RENAME_FAILED_112**: Disk full
- **RENAME_FAILED_19**: Disk write-protected
