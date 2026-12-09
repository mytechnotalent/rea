//! Native Binary Analysis Engine
//!
//! **File:** `lib.rs`
//! **Author:** Kevin Thomas
//! **Date:** 2026
//!
//! MIT License
//!
//! Copyright (c) 2026 Kevin Thomas
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

#![forbid(unsafe_code)]
#![deny(clippy::all, clippy::pedantic)]
#![deny(missing_docs)]
#![deny(clippy::missing_docs_in_private_items)]

/// Whole-target analysis orchestration.
pub mod analysis;

/// Import-based capability classification.
pub mod capabilities;

/// .NET CIL method-body disassembly.
pub mod cil;

/// Differential comparison between two targets.
pub mod compare;

/// Firmware container header decoding.
pub mod container;

/// File format identification by signature.
pub mod detect;

/// Runtime string discovery from emulated memory.
pub mod discover;

/// Emulated execution over lifted p-code.
pub mod emulate;

/// Recursive-descent x86 and x86-64 disassembly.
pub mod disasm;

/// Shannon entropy measurement.
pub mod entropy;

/// Engine error type.
pub mod error;

/// Audit-grade evidence bundles.
pub mod evidence;

/// Cryptographic file fingerprints.
pub mod hashes;

/// Function ranking by analyst relevance.
pub mod insights;

/// Indicator extraction from strings.
pub mod iocs;

/// Formatted instruction listings.
pub mod listing;

/// Executable format dispatch.
mod loader;

/// Mach-O loader.
mod macho;

/// Multi-architecture disassembly via SLEIGH.
pub mod multiarch;

/// Capability rule engine with an embedded rule pack.
pub mod rules;

/// Behavioral narrative synthesis from recovered code.
pub mod narrative;

/// Format-neutral binary model.
pub mod model;

/// ELF loader.
mod elf;

/// Raw Cortex-M firmware loader.
mod firmware;

/// Raw ARM-mode firmware loader.
mod armfw;

/// U-Boot legacy image loader.
mod uimage;

/// Packing and obfuscation assessment.
pub mod packer;

/// PE loader.
mod pe;

/// Packed relative relocation decoding.
mod relr;

/// SquashFS rootfs extraction and binary triage.
pub mod squashfs;

/// Printable string extraction.
pub mod strings;

/// Emulation-driven unpacking with stubbed imports.
pub mod unpack;

/// Sink-based vulnerability audit with SARIF export.
pub mod vulns;

/// WebAssembly module parsing and validation.
pub mod wasm;

/// SQLite database schema and row recovery.
pub mod sqlite;

/// ELF core dump and recorded crash analysis.
pub mod core;

/// Ethereum Virtual Machine bytecode analysis.
pub mod evm;

/// Apple property list and application bundle analysis.
pub mod plist;

/// GGUF and safetensors model artifact inspection.
pub mod model_artifact;

/// Godot PCK resource archive inspection.
pub mod godot;

/// Build provenance recovery.
pub mod provenance;

/// Software bill of materials generation.
pub mod sbom;

/// JavaScript source map resolution.
pub mod sourcemap;

/// Network capture analysis for PCAP and HAR.
pub mod netcap;

/// Flutter application and APK native library analysis.
pub mod flutter;

/// MS-DOS MZ executable analysis and 16-bit disassembly.
pub mod dos;

/// Java class file and JAR parsing.
pub mod jvm;

/// Android resource table (resources.arsc) parsing.
pub mod arsc;

/// DWARF debug information recovery.
pub mod dwarf;

/// YARA-subset signature matching.
pub mod yara;

/// Target region segmentation and crypto classification.
pub mod regions;

/// Raw firmware ELF wrapper for external analysis engines.
pub mod elfwrap;

/// Intel 8051 (MCS-51) disassembly.
pub mod i8051;

/// Windows PDB (MSF) container parsing.
pub mod pdb;

/// Calendar formatting of timestamps.
mod time;

/// Small numeric conversion helpers.
mod numeric;

/// Firmware security forensics and vulnerability catalog.
pub mod forensics;

/// Electron ASAR archive parsing and JavaScript triage.
pub mod asar;

/// Semantic instruction analysis, function summarization, and data disambiguation.
pub mod semantics;

/// Go runtime and build metadata extraction.
pub mod go;

/// .NET ECMA-335 CLI managed assembly metadata extraction.
pub mod dotnet;

/// ECMA-335 metadata table walk for managed assembly references.
mod dotnet_tables;

/// Android DEX and APK package forensics.
pub mod dex;

/// Android package (APK) assembly and metadata.
pub mod apk;

/// Android binary XML manifest parsing.
pub mod axml;

/// ZIP central directory access and entry extraction.
pub mod zip;

/// Cipher recovery for obfuscated strings and configuration.
pub mod decrypt;

/// Cryptographic constant detection.
pub mod crypto;

/// Structured p-code decompilation into pseudo-C.
pub mod decompiler;

pub use analysis::{analyze, analyze_path, Analysis};
pub use apk::{format_apk_summary, parse_apk, ApkMetadata};
pub use arsc::{format_arsc_summary, is_arsc, parse_arsc, ArscTable};
pub use asar::{AsarIpcChannel, AsarSecret, AsarTriage, AsarWarning};
pub use axml::{Component as ApkComponent, Manifest as ApkManifest};
pub use core::{format_core_summary, is_core, parse_core, CoreDump};
pub use decompiler::decompile;
pub use decrypt::{recover, Decoded};
pub use detect::Format;
pub use dex::{parse_dex_header, DexMetadata};
pub use discover::Finding;
pub use dos::{format_dos_summary, is_dos_exe, parse_dos, DosHeader};
pub use dotnet::{format_dotnet_summary, parse_dotnet_metadata, DotNetAssemblyRef, DotNetMetadata};
pub use dwarf::{format_dwarf_summary, parse_dwarf, DwarfInfo};
pub use elfwrap::{wrap_arm, Wrapped};
pub use emulate::{Emulation, Stop};
pub use error::EngineError;
pub use evm::{decode_hex, format_evm_summary, is_hex_text, parse_evm, EvmBytecode};
pub use flutter::{format_flutter_summary, parse_flutter, FlutterApk};
pub use forensics::{
    all_exploit_chains, all_vulnerabilities, format_findings_json, ExploitChain, Vulnerability,
};
pub use go::{format_go_summary, parse_go_metadata, GoMetadata, GoModule};
pub use i8051::disassemble as disassemble_8051;
pub use jvm::{format_java_summary, is_class, parse_class, JavaClass};
pub use netcap::{format_har_summary, format_pcap_summary, is_har, is_pcap, parse_har, parse_pcap};
pub use pdb::{format_pdb_summary, is_pdb, parse_pdb, PdbInfo};
pub use plist::{
    analyze_bundle, format_bundle_summary, format_plist_summary, is_plist, parse_plist,
};
pub use regions::{format_regions, segment as segment_regions, Region, RegionKind};
pub use sourcemap::{
    decode_mappings, find_source_map_url, format_sourcemap_summary, is_source_map, parse_sourcemap,
    SourceSegment,
};
pub use sqlite::{format_sqlite_summary, is_sqlite, parse_sqlite, SqliteDb};
pub use squashfs::{FirmwareTriage, SecurityArtifact, SquashfsMeta};
pub use wasm::{format_wasm_summary, is_wasm, parse_wasm, WasmModule};
pub use yara::{scan as yara_scan, Match as YaraMatch};
pub use zip::{is_zip, ZipEntry};
