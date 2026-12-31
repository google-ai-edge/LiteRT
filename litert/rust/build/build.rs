// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use build_print::info;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, copy};
use std::path::{Path, PathBuf};
use std::process::Command;

// Constansts that are used by the build script.

// The environment variable that contains the output directory where it's possible to write or
// modify files.
const OUT_DIR_ENV_VAR: &str = "OUT_DIR";
// Cargo environment variable to definbe target os and architecture.
const CARGO_CFG_TARGET_OS_ENV_VAR: &str = "CARGO_CFG_TARGET_OS";
const CARGO_CFG_TARGET_ARCH_ENV_VAR: &str = "CARGO_CFG_TARGET_ARCH";
// If we are generating docuemntation in hermetic environment for docs.rs
const CARGO_DOCS_RS: &str = "DOCS_RS";

// The version of LiteRT SDK to be used.
// It's defined as a macro, so it can be used inside concat! macros below.
macro_rules! litert_sdk_version {
    () => {
        "2.5.1"
    };
}

const LITERT_RUNTIME_DOWNLOAD_URL: &str =
    concat!("https://storage.googleapis.com/litert/binaries/", litert_sdk_version!(), "/");
const LITERT_CC_SDK_DOWNLOAD_URL: &str = concat!(
    "https://github.com/google-ai-edge/LiteRT/releases/download/v",
    litert_sdk_version!(),
    "/litert_cc_sdk.zip"
);

#[derive(Debug, PartialEq, Clone, Copy)]
enum Platform {
    AndroidArm64,
    AndroidX86,
    LinuxArm64,
    LinuxX86,
    MacosArm64,
    WindowsX86,
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum LiteRtAccelerator {
    Metal,
    OpenGL,
    WebGPU,
    None,
}

impl LiteRtAccelerator {
    fn as_str(&self) -> &str {
        match self {
            Self::Metal => "metal",
            Self::OpenGL => "opengl",
            Self::WebGPU => "webgpu",
            Self::None => "none",
        }
    }
}

#[derive(Debug, PartialEq)]
struct TargetPlatform {
    platform: Platform,
    accelerator: LiteRtAccelerator,
}

impl TargetPlatform {
    // Create target platform from cargo environment variables.
    fn from_cargo_env() -> Result<Self, String> {
        let os = env::var(CARGO_CFG_TARGET_OS_ENV_VAR).unwrap_or_else(|_| "unknown".to_string());
        let arch =
            env::var(CARGO_CFG_TARGET_ARCH_ENV_VAR).unwrap_or_else(|_| "unknown".to_string());
        info!("Target os {} platform {}", os.as_str(), arch.as_str());

        // Detect accelerator based on the features in Cargo.toml.
        let accelerator = if env::var("CARGO_FEATURE_METAL").is_ok() {
            LiteRtAccelerator::Metal
        } else if env::var("CARGO_FEATURE_WEBGPU").is_ok() {
            LiteRtAccelerator::WebGPU
        } else if env::var("CARGO_FEATURE_OPENGL").is_ok() {
            LiteRtAccelerator::OpenGL
        } else {
            LiteRtAccelerator::None
        };
        info!("Target accelerator {}", accelerator.as_str());

        match (os.as_str(), arch.as_str(), accelerator.as_str()) {
            ("android", "aarch64", "none") => Ok(TargetPlatform {
                platform: Platform::AndroidArm64,
                accelerator: LiteRtAccelerator::None,
            }),
            ("android", "aarch64", "opengl") => Ok(TargetPlatform {
                platform: Platform::AndroidArm64,
                accelerator: LiteRtAccelerator::OpenGL,
            }),
            ("android", "x86_64", "none") => Ok(TargetPlatform {
                platform: Platform::AndroidX86,
                accelerator: LiteRtAccelerator::None,
            }),
            ("android", "x86_64", "opengl") => Ok(TargetPlatform {
                platform: Platform::AndroidX86,
                accelerator: LiteRtAccelerator::OpenGL,
            }),
            ("linux", "aarch64", "none") => Ok(TargetPlatform {
                platform: Platform::LinuxArm64,
                accelerator: LiteRtAccelerator::None,
            }),
            ("linux", "aarch64", "webgpu") => Ok(TargetPlatform {
                platform: Platform::LinuxArm64,
                accelerator: LiteRtAccelerator::WebGPU,
            }),
            ("linux", "x86_64", "none") => Ok(TargetPlatform {
                platform: Platform::LinuxX86,
                accelerator: LiteRtAccelerator::None,
            }),
            ("linux", "x86_64", "webgpu") => Ok(TargetPlatform {
                platform: Platform::LinuxX86,
                accelerator: LiteRtAccelerator::WebGPU,
            }),
            ("macos", "aarch64", "none") => Ok(TargetPlatform {
                platform: Platform::MacosArm64,
                accelerator: LiteRtAccelerator::None,
            }),
            ("macos", "aarch64", "metal") => Ok(TargetPlatform {
                platform: Platform::MacosArm64,
                accelerator: LiteRtAccelerator::Metal,
            }),
            ("windows", "x86_64", "none") => Ok(TargetPlatform {
                platform: Platform::WindowsX86,
                accelerator: LiteRtAccelerator::None,
            }),
            ("windows", "x86_64", "webgpu") => Ok(TargetPlatform {
                platform: Platform::WindowsX86,
                accelerator: LiteRtAccelerator::WebGPU,
            }),
            _ => Err(format!(
                "Unknown target platform os:{} aarch:{} accelerator:{}",
                os,
                arch,
                accelerator.as_str()
            )),
        }
    }

    // See https://ai.google.dev/edge/litert/next/cpp_sdk
    fn runtime_name(&self) -> String {
        match self.platform {
            Platform::AndroidArm64
            | Platform::AndroidX86
            | Platform::LinuxArm64
            | Platform::LinuxX86 => "libLiteRt.so".to_string(),
            Platform::MacosArm64 => "libLiteRt.dylib".to_string(),
            Platform::WindowsX86 => "libLiteRt.dll".to_string(),
        }
    }

    fn accelerator_runtime_name(&self) -> Option<String> {
        match (self.platform, self.accelerator) {
            (Platform::AndroidArm64, LiteRtAccelerator::OpenGL) => {
                Some("libLiteRtClGlAccelerator.so".to_string())
            }
            (Platform::AndroidX86, LiteRtAccelerator::OpenGL) => {
                Some("libLiteRtClGlAccelerator.so".to_string())
            }
            (Platform::LinuxArm64, LiteRtAccelerator::WebGPU) => {
                Some("libLiteRtWebGpuAccelerator.so".to_string())
            }
            (Platform::LinuxX86, LiteRtAccelerator::WebGPU) => {
                Some("libLiteRtWebGpuAccelerator.so".to_string())
            }
            (Platform::MacosArm64, LiteRtAccelerator::Metal) => {
                Some("libLiteRtMetalAccelerator.dylib".to_string())
            }
            (Platform::WindowsX86, LiteRtAccelerator::WebGPU) => {
                Some("libLiteRtWebGpuAccelerator.dll".to_string())
            }
            _ => None,
        }
    }

    fn runtime_link_name(&self) -> String {
        "LiteRt".to_string()
    }

    fn accelerator_runtime_link_name(&self) -> Option<String> {
        // On Windows, `download_accelerator_runtime` only downloads the `.dll` (no `.lib` import
        // library exists, and CMake does not generate one), and LiteRT loads accelerator DLLs
        // dynamically at runtime.
        if self.platform == Platform::WindowsX86 {
            return None;
        }
        let name = self.accelerator_runtime_name()?;
        let stripped = name.strip_prefix("lib").unwrap_or(&name);
        let stem = stripped.split('.').next().unwrap_or(stripped);
        Some(stem.to_string())
    }

    fn cpp_stdlib_link_name(&self) -> Option<&'static str> {
        match self.platform {
            Platform::LinuxArm64 | Platform::LinuxX86 => Some("stdc++"),
            Platform::MacosArm64 => Some("c++"),
            Platform::AndroidArm64 | Platform::AndroidX86 => Some("c++_shared"),
            // Windows MSVC embeds C++ runtime directives in `.lib` objects automatically.
            Platform::WindowsX86 => None,
        }
    }

    fn runtime_directory(&self) -> String {
        match self.platform {
            Platform::AndroidArm64 => "android_arm64".to_string(),
            Platform::AndroidX86 => "android_x86_64".to_string(),
            Platform::LinuxArm64 => "linux_arm64".to_string(),
            Platform::LinuxX86 => "linux_x86_64".to_string(),
            Platform::MacosArm64 => "macos_arm64".to_string(),
            Platform::WindowsX86 => "windows_x86_64".to_string(),
        }
    }
}

// Helper function to check if a tool is installed
fn check_tool_installed(tool: &str) -> Result<(), String> {
    match Command::new(tool).arg("--version").output() {
        Ok(output) if output.status.success() => Ok(()),
        _ => Err(format!("Required tool '{}' is not installed or not in PATH.", tool)),
    }
}

// Verify that `clang++` can compile and link a minimal C++20 program using the standard library.
// `clang++ --version` alone succeeds even when C++ standard library headers, runtime libraries, or
// C++20 support are missing, which would otherwise fail later inside CMake or linking after
// downloading the SDK.
fn check_cpp_toolchain(out_dir: &Path) -> Result<(), String> {
    const PROBE_SOURCE: &str = "\
#include <string>
#if __cplusplus < 202002L
#error \"C++20 support is required\"
#endif
int main() {
    std::string s = \"litert_cpp20_probe_string_exceeding_sso\";
    return s.empty() ? 1 : 0;
}
";

    let probe_dir = out_dir.join("cxx_probe");
    let _ = fs::remove_dir_all(&probe_dir);
    fs::create_dir_all(&probe_dir).map_err(|err| {
        format!("Failed to create C++ probe directory '{}': {}", probe_dir.display(), err)
    })?;

    let result = (|| -> Result<(), String> {
        let src_path = probe_dir.join("probe.cc");
        let mut bin_path = probe_dir.join("probe");
        bin_path.set_extension(env::consts::EXE_EXTENSION);

        fs::write(&src_path, PROBE_SOURCE).map_err(|err| {
            format!("Failed to write C++ probe source '{}': {}", src_path.display(), err)
        })?;

        let output = Command::new("clang++")
            .arg("-std=c++20")
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .map_err(|err| format!("Failed to execute 'clang++' for C++20 probe: {}", err))?;

        if output.status.success() {
            return Ok(());
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        match (stdout.trim(), stderr.trim()) {
            ("", "") => {}
            (out, "") => eprintln!("clang++ C++20 probe output:\n{}", out),
            ("", err) => eprintln!("clang++ C++20 probe output:\n{}", err),
            (out, err) => eprintln!("clang++ C++20 probe output:\n{}\n{}", out, err),
        }
        Err(format!(
            "'clang++' failed to compile and link a minimal C++20 program ({}). Ensure a \
             C++20-capable clang++ and the C++ standard library headers and runtime are installed.",
            output.status
        ))
    })();

    let _ = fs::remove_dir_all(&probe_dir);
    result
}

// Resolve a program name against PATH, returning its absolute path. If `program`
// already contains a path separator it is returned as-is when it exists.
fn resolve_in_path(program: &str) -> Option<PathBuf> {
    let direct = Path::new(program);
    if direct.components().count() > 1 {
        return if direct.is_file() { Some(direct.to_path_buf()) } else { None };
    }
    let path_var = env::var_os("PATH")?;
    env::split_paths(&path_var).map(|dir| dir.join(program)).find(|candidate| candidate.is_file())
}

// Find an archiver and ranlib that belong to the same toolchain as the given C
// compiler. CMake would otherwise select each independently from PATH, which can
// mix incompatible toolchains (for example GNU binutils `ar` with LLVM
// `llvm-ranlib`) and corrupt static archives. Resolving both from the
// compiler's own directory keeps them mutually consistent on any platform.
fn matched_archiver_tools(c_compiler: &str) -> Option<(PathBuf, PathBuf)> {
    let compiler_dir = resolve_in_path(c_compiler)?.parent()?.to_path_buf();
    // A clang install ships `llvm-ar`/`llvm-ranlib`; a gcc install ships the
    // binutils `ar`/`ranlib` siblings. Prefer the LLVM pair, then plain names.
    for (ar_name, ranlib_name) in [("llvm-ar", "llvm-ranlib"), ("ar", "ranlib")] {
        let ar = compiler_dir.join(ar_name);
        let ranlib = compiler_dir.join(ranlib_name);
        if ar.is_file() && ranlib.is_file() {
            return Some((ar, ranlib));
        }
    }
    None
}

// Helper function to download a file
fn download_file(url: &str, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let client = reqwest::blocking::Client::builder()
        .timeout(None) // Disable total request timeout
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;
    let mut response = client.get(url).send()?;
    let mut dest = File::create(path)?;
    copy(&mut response, &mut dest)?;
    Ok(())
}

fn unzip_archive(
    archive_path: &Path,
    extract_to: &Path,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let file = File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(file)?;
    // Assume that the directory of the archive has one top directory, that the function return.
    let mut root_directory = PathBuf::new();

    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let file_name = file.mangled_name();
        let outpath = extract_to.join(&file_name);

        // Extract the root directory of the file.
        if let Some(rd) = Path::new(&file_name).iter().next() {
            root_directory = Path::new(rd).to_path_buf();
        }
        if file.name().ends_with('/') {
            fs::create_dir_all(&outpath)?;
        } else {
            if let Some(p) = outpath.parent() {
                if !p.exists() {
                    fs::create_dir_all(p)?;
                }
            }
            let mut outfile = File::create(&outpath)?;
            io::copy(&mut file, &mut outfile)?;
        }
    }
    Ok(root_directory)
}

fn download_runtime(
    target_plarform: &TargetPlatform,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    info!("Downloading LiteRT ");

    let runtime_name = target_plarform.runtime_name();
    let runtime_dir = target_plarform.runtime_directory();
    let runtime_download_url = String::from(LITERT_RUNTIME_DOWNLOAD_URL)
        + runtime_dir.as_str()
        + "/"
        + runtime_name.as_str();
    let runtime_local_name = out_dir.join(runtime_name);
    download_file(&runtime_download_url, &runtime_local_name)?;
    return Ok(());
}

fn download_accelerator_runtime(
    target_plarform: &TargetPlatform,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let runtime_accelerator_name = target_plarform.accelerator_runtime_name().unwrap();
    let runtime_dir = target_plarform.runtime_directory();
    let runtime_download_url = String::from(LITERT_RUNTIME_DOWNLOAD_URL)
        + runtime_dir.as_str()
        + "/"
        + runtime_accelerator_name.as_str();
    let runtime_local_name = out_dir.join(runtime_accelerator_name);
    download_file(&runtime_download_url, &runtime_local_name)?;
    return Ok(());
}

struct LiteRTSdk {
    sdk_root_dir: PathBuf,
    sdk_build_dir: PathBuf,
}

impl LiteRTSdk {
    fn new(sdk_root_dir: PathBuf, sdk_build_dir: PathBuf) -> Self {
        Self { sdk_root_dir, sdk_build_dir }
    }
}

// Following LiteRT C++ SDK build process.
// https://ai.google.dev/edge/litert/next/cpp_sdk
fn download_and_build_cpp_sdk(
    target_platform: &TargetPlatform,
    out_dir: &Path,
) -> Result<LiteRTSdk, Box<dyn std::error::Error>> {
    info!("Downloading LiteRT C++ SDK...");
    let sdk_zip_path = out_dir.join("litert_cc_sdk.zip");
    download_file(LITERT_CC_SDK_DOWNLOAD_URL, &sdk_zip_path)?;

    info!("Unzipping LiteRT C++ SDK...");
    let sdk_extract_dir = out_dir.join("litert_cc_sdk_extracted");
    if !sdk_extract_dir.exists() {
        fs::create_dir_all(&sdk_extract_dir)?;
    }
    let zip_root_dir = unzip_archive(&sdk_zip_path, &sdk_extract_dir)?;
    let sdk_root = sdk_extract_dir.join(zip_root_dir);

    info!("Downloading prebuilt runtime for SDK to {}", sdk_root.display());
    download_runtime(target_platform, &sdk_root)?;
    if let Some(accel_runtime_name) = target_platform.accelerator_runtime_name() {
        info!("Downloading accelerator runtime: {}", accel_runtime_name);
        download_accelerator_runtime(target_platform, &sdk_root)?;
    }

    let build_dir = out_dir.join("litert_cc_sdk_build");
    info!("Building C++ SDK with CMake in {}", build_dir.display());

    let mut cmake_configure = Command::new("cmake");
    cmake_configure
        .arg("-S")
        .arg(&sdk_root)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_C_COMPILER=clang")
        .arg("-DCMAKE_CXX_COMPILER=clang++");

    // CMake picks `ar` and `ranlib` separately from PATH. A mixed pair (GNU `ar`
    // with `llvm-ranlib`, common on Homebrew) breaks the abseil archives with:
    //   llvm-ranlib: error: ...: '__.SYMDEF': The end of the file was unexpectedly encountered
    // Use the pair that ships with the chosen compiler.
    if let Some((ar, ranlib)) = matched_archiver_tools("clang") {
        info!("Using archiver {} and ranlib {}", ar.display(), ranlib.display());
        cmake_configure
            .arg(format!("-DCMAKE_AR={}", ar.display()))
            .arg(format!("-DCMAKE_RANLIB={}", ranlib.display()));
    }

    let status = cmake_configure.status()?;

    if !status.success() {
        return Err(format!("CMake configure failed with status: {}", status).into());
    }

    let mut cmake_build = Command::new("cmake");
    cmake_build.arg("--build").arg(&build_dir);
    if target_platform.platform == Platform::WindowsX86 {
        // Multi-config generators (Visual Studio) default to Debug unless `--config` is passed.
        cmake_build.arg("--config").arg("Release");
    }
    let status = cmake_build.arg("-j").status()?;

    if !status.success() {
        return Err(format!("CMake build failed with status: {}", status).into());
    }

    Ok(LiteRTSdk::new(sdk_root, build_dir))
}

// The wrapper.h is moved to output directory, to avoid include of local files when
// cargo is called from the source tree.
fn copy_wrapper_h(out_dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let wrapper_h = "wrapper.h";
    let wrapper_h_path = out_dir.join(wrapper_h);
    let mut outfile = File::create(&wrapper_h_path)?;
    let mut infile = File::open(wrapper_h)?;
    copy(&mut infile, &mut outfile)?;
    Ok(wrapper_h_path)
}

// Extracts the linkable library name (e.g. `absl_strings`) from an Abseil static archive filename
// (`libabsl_*.a` on Unix, `absl_*.lib` on Windows).
fn absl_lib_name(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?;
    if let Some(stem) = name.strip_prefix("lib").and_then(|s| s.strip_suffix(".a")) {
        if stem.starts_with("absl_") {
            return Some(stem);
        }
    }
    if let Some(stem) = name.strip_suffix(".lib") {
        if stem.starts_with("absl_") {
            return Some(stem);
        }
    }
    None
}

// Preference rank for deduplicating multi-config CMake outputs (lower is preferred).
fn archive_config_rank(path: &Path) -> u8 {
    match path.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) {
        Some("Release") => 0,
        Some("RelWithDebInfo") => 1,
        Some("MinSizeRel") => 2,
        Some("Debug") => 4,
        _ => 3,
    }
}

// Topological dependency layer for Abseil static archives (lower numbers are emitted earlier so
// higher-level consumers precede foundational dependencies under single-pass linkers like GNU
// `ld`). Verified against all compiled targets in Abseil's `CMakeLists.txt` files; unknown or
// future `absl_*` libraries default to layer 0 (before foundational libraries).
fn absl_link_priority(lib_name: &str) -> u8 {
    match lib_name {
        "absl_flags_parse" => 1,
        "absl_flags_usage" => 2,
        "absl_flags_usage_internal" | "absl_hashtable_profiler" | "absl_log_flags" => 3,
        "absl_die_if_null"
        | "absl_flags_internal"
        | "absl_flags_reflection"
        | "absl_log_internal_check_op"
        | "absl_profile_builder"
        | "absl_status_builder"
        | "absl_statusor" => 4,
        "absl_btree" | "absl_log_internal_message" | "absl_raw_hash_set" | "absl_status" => 5,
        "absl_cord"
        | "absl_cordz_sample_token"
        | "absl_log_initialize"
        | "absl_log_internal_log_sink_set" => 6,
        "absl_cordz_info"
        | "absl_flags_config"
        | "absl_log_globals"
        | "absl_random_seed_sequences" => 7,
        "absl_clock_interface"
        | "absl_cord_internal"
        | "absl_cordz_handle"
        | "absl_failure_signal_handler"
        | "absl_flags_program_name"
        | "absl_hashtablez_sampler"
        | "absl_random_internal_entropy_pool"
        | "absl_random_internal_pool_urbg"
        | "absl_vlog_config_internal" => 8,
        "absl_crc_cord_state"
        | "absl_examine_stack"
        | "absl_log_internal_format"
        | "absl_log_sink"
        | "absl_synchronization" => 9,
        "absl_crc32c"
        | "absl_generic_printer_internal"
        | "absl_kernel_timeout_internal"
        | "absl_log_entry"
        | "absl_log_internal_globals"
        | "absl_symbolize" => 10,
        "absl_demangle_internal"
        | "absl_flags_marshalling"
        | "absl_random_distributions"
        | "absl_random_internal_randen"
        | "absl_random_internal_seed_material"
        | "absl_str_format_internal"
        | "absl_time" => 11,
        "absl_demangle_rust"
        | "absl_graphcycles_internal"
        | "absl_hash"
        | "absl_log_internal_structured_proto"
        | "absl_poison"
        | "absl_random_internal_randen_hwaes"
        | "absl_stacktrace"
        | "absl_strings" => 12,
        "absl_low_level_hash" | "absl_random_internal_randen_hwaes_impl" => 13,
        "absl_city"
        | "absl_crc_internal"
        | "absl_decode_rust_punycode"
        | "absl_int128"
        | "absl_log_internal_conditions"
        | "absl_log_internal_proto"
        | "absl_malloc_internal"
        | "absl_random_internal_chacha_impl"
        | "absl_strings_internal"
        | "absl_tracing_internal" => 14,
        "absl_bad_any_cast_impl"
        | "absl_bad_optional_access"
        | "absl_bad_variant_access"
        | "absl_base"
        | "absl_cordz_functions"
        | "absl_debugging_internal"
        | "absl_flags_private_handle_accessor"
        | "absl_random_seed_gen_exception"
        | "absl_scoped_set_env"
        | "absl_throw_delegate" => 15,
        "absl_flags_commandlineflag"
        | "absl_periodic_sampler"
        | "absl_random_internal_randen_slow"
        | "absl_raw_logging_internal" => 16,
        "absl_base_cpu_detect"
        | "absl_civil_time"
        | "absl_crc_cpu_detect"
        | "absl_exponential_biased"
        | "absl_flags_commandlineflag_internal"
        | "absl_leak_check"
        | "absl_log_internal_fnmatch"
        | "absl_log_internal_nullguard"
        | "absl_log_severity"
        | "absl_random_internal_platform"
        | "absl_source_location"
        | "absl_spinlock_wait"
        | "absl_strerror"
        | "absl_time_zone"
        | "absl_utf8_for_code_point" => 17,
        _ => 0,
    }
}

// Recursively collects Abseil static archives built alongside the C++ SDK.
// Uses `entry.file_type()` (which does not follow symlinks) to avoid symlink cycles.
fn find_absl_archives(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            find_absl_archives(&path, out);
        } else if absl_lib_name(&path).is_some() {
            out.push(path);
        }
    }
}

fn dump_all_env_vars() {
    println!("cargo::rerun-if-env-changed=LITERT_RUST_BUILD_DUMP_ENV_VARS");
    if env::var("LITERT_RUST_BUILD_DUMP_ENV_VARS").is_ok() {
        for (key, value) in env::vars() {
            info!("Environment: {}: {}", key, value);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    dump_all_env_vars();
    println!("cargo::rustc-check-cfg=cfg(bazel_bindgen, cargo_bindgen, docsrs, async_support)");
    // Check if we are currently generating documentation
    let is_doc_gen = env::var(CARGO_DOCS_RS).is_ok();

    if is_doc_gen {
        info!("Skipping heavy lifting because we are just building docs!");
        println!("cargo::rustc-cfg=docsrs");
        // Force async support for docs.rs
        println!("cargo::rustc-cfg=async_support");
        return Ok(());
    }
    println!("cargo::rerun-if-changed=build/build.rs");
    println!("cargo::rerun-if-changed=wrapper.h");
    if env::var("CARGO_FEATURE_ASYNC_SUPPORT").is_ok() {
        println!("cargo::rustc-cfg=async_support");
    }

    if let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR") {
        info!("Manifest dir {}", manifest_dir);
    }

    let target_platform = TargetPlatform::from_cargo_env()?;

    check_tool_installed("cmake")?;
    check_tool_installed("clang")?;
    // The LiteRT C++ SDK is built with CMake using `clang++` and C++20, and the crate links
    // against its static C++ archives and the platform C++ standard library. Check `clang++` and
    // run a minimal C++20 compile-and-link probe before downloading the SDK so missing compilers,
    // headers, or runtime libraries fail fast with a clear error.
    check_tool_installed("clang++")?;

    let out_dir = PathBuf::from(env::var(OUT_DIR_ENV_VAR)?);
    check_cpp_toolchain(&out_dir)?;
    let litert_sdk = download_and_build_cpp_sdk(&target_platform, &out_dir)?;
    info!("Runtime dir {}", litert_sdk.sdk_root_dir.display());
    info!("Build dir {}", litert_sdk.sdk_build_dir.display());

    println!("cargo::rustc-link-search=native={}", litert_sdk.sdk_root_dir.display());
    println!("cargo::rustc-link-lib=dylib={}", target_platform.runtime_link_name());
    let release_build_dir = litert_sdk.sdk_build_dir.join("Release");
    if release_build_dir.is_dir() {
        println!("cargo::rustc-link-search=native={}", release_build_dir.display());
    }
    println!("cargo::rustc-link-search=native={}", litert_sdk.sdk_build_dir.display());
    println!("cargo::rustc-link-lib=static=litert_cc_api");

    // Link Abseil archives built alongside the SDK (needed by the CPU options encoder).
    // Emit `rustc-link-lib=static=` directives in topological dependency order rather than using
    // linker group flags via `rustc-link-arg`, because `rustc-link-lib` directives propagate
    // in-order through `rlib` metadata to downstream crates (unlike `rustc-link-arg`) while
    // allowing single-pass linkers such as Linux GNU `ld` to resolve all symbols cleanly.
    let absl_deps_dir = litert_sdk.sdk_build_dir.join("_deps");
    let mut absl_archives = Vec::new();
    if !absl_deps_dir.is_dir() {
        println!(
            "cargo::warning=Abseil build directory '{}' not found; skipping Abseil static archives",
            absl_deps_dir.display()
        );
    } else {
        find_absl_archives(&absl_deps_dir, &mut absl_archives);
        if absl_archives.is_empty() {
            println!(
                "cargo::warning=No Abseil static archives found under '{}'; linking may fail",
                absl_deps_dir.display()
            );
        }
    }

    // Deduplicate archives by library name, preferring `Release` over `Debug` outputs on
    // multi-config CMake generators (for example, Visual Studio on Windows).
    let mut deduped_archives: BTreeMap<String, PathBuf> = BTreeMap::new();
    for archive_path in absl_archives {
        let Some(lib_name) = absl_lib_name(&archive_path).map(str::to_owned) else {
            continue;
        };
        match deduped_archives.get_mut(&lib_name) {
            Some(existing) => {
                if (archive_config_rank(&archive_path), archive_path.as_os_str())
                    < (archive_config_rank(existing), existing.as_os_str())
                {
                    *existing = archive_path;
                }
            }
            None => {
                deduped_archives.insert(lib_name, archive_path);
            }
        }
    }

    let mut ordered_archives: Vec<(String, PathBuf)> = deduped_archives.into_iter().collect();
    ordered_archives.sort_by(|(a_name, _), (b_name, _)| {
        absl_link_priority(a_name).cmp(&absl_link_priority(b_name)).then_with(|| a_name.cmp(b_name))
    });

    let mut search_dirs = BTreeSet::new();
    for (lib_name, archive_path) in &ordered_archives {
        if let Some(parent) = archive_path.parent() {
            if search_dirs.insert(parent.to_path_buf()) {
                println!("cargo::rustc-link-search=native={}", parent.display());
            }
        }
        println!("cargo::rustc-link-lib=static={}", lib_name);
    }

    if let Some(accel_link_name) = target_platform.accelerator_runtime_link_name() {
        println!("cargo::rustc-link-lib=dylib={}", accel_link_name);
    }

    // Link the C++ standard library after `litert_cc_api` and all `absl_*` static archives so C++
    // runtime symbols (`std::string`, `operator new`/`delete`, EH) resolve under single-pass
    // linkers when Cargo invokes the C linker driver.
    if let Some(cpp_stdlib) = target_platform.cpp_stdlib_link_name() {
        println!("cargo::rustc-link-lib=dylib={}", cpp_stdlib);
    }

    let wrapper_h_path = copy_wrapper_h(&out_dir)?;
    let bindings = bindgen::Builder::default()
        .header(wrapper_h_path.to_str().unwrap())
        // Add the include path so clang can find dependent headers
        .clang_arg(format!("-I{}", litert_sdk.sdk_root_dir.display()))
        .clang_arg(format!("-I{}", litert_sdk.sdk_root_dir.join("litert").join("c").display()))
        .clang_arg(format!("-I{}", litert_sdk.sdk_build_dir.join("include").display()))
        .clang_arg("-DLITERT_DISABLE_GPU")
        .layout_tests(false)
        .derive_default(true)
        .generate()
        .expect("Unable to generate bindings");

    // Write the bindings to the $OUT_DIR/bindings.rs file.
    let bindings_out_path = out_dir.join("bindings.rs");
    info!("Writing binding.rs to {}", bindings_out_path.display());
    bindings.write_to_file(bindings_out_path).expect("Couldn't write bindings!");
    println!("cargo::rustc-cfg=cargo_bindgen");

    Ok(())
}
