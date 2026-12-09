//! Android Package (APK) Forensics
//!
//! **File:** `apk.rs`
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

// Import dependencies from std
use std::fmt::Write as _;

// Import dependencies from sha2
use sha2::{Digest, Sha256};

// Import crate items
use crate::{
    axml::{self, Component, Manifest},
    dex::{self, DexMetadata},
    hashes,
    zip::{self, ZipEntry},
};

/// Central directory name of the compiled manifest.
pub const MANIFEST_ENTRY: &str = "AndroidManifest.xml";

/// Marker of the APK signing block.
const SIGNING_BLOCK: &[u8] = b"APK Sig Block 42";

/// Identifier of the APK Signature Scheme v2 block.
const SIGNATURE_V2: u32 = 0x7109_871a;

/// Identifier of the APK Signature Scheme v3 block.
const SIGNATURE_V3: u32 = 0xf053_68c0;

/// Identifier of the APK Signature Scheme v3.1 block.
const SIGNATURE_V31: u32 = 0x1b93_ad61;

/// Largest number of DEX files inventoried.
const MAX_DEX: usize = 32;

/// Largest number of native ABI directories listed.
const MAX_ABIS: usize = 8;

/// Largest number of signing-block pairs inspected.
const MAX_PAIRS: usize = 32;

/// Largest number of signer certificates fingerprinted.
const MAX_CERTS: usize = 8;

/// Extracted Android package metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ApkMetadata {
    /// Android application package name.
    pub package_name: String,
    /// Application label.
    pub label: String,
    /// `versionName` attribute.
    pub version_name: String,
    /// `versionCode` attribute.
    pub version_code: String,
    /// Minimum supported API level.
    pub min_sdk: String,
    /// Target API level.
    pub target_sdk: String,
    /// Application class name.
    pub app_class: String,
    /// Requested permissions.
    pub permissions: Vec<String>,
    /// Declared activities, services, receivers, and providers.
    pub components: Vec<Component>,
    /// Manifest meta-data pairs.
    pub meta_data: Vec<(String, String)>,
    /// Number of DEX files in the archive.
    pub dex_count: usize,
    /// Parsed DEX files.
    pub dexes: Vec<DexMetadata>,
    /// Native library ABI directories.
    pub native_abis: Vec<String>,
    /// Detected signature schemes, in inspection order.
    pub signature_schemes: Vec<String>,
    /// SHA-256 fingerprints of signer certificates.
    pub signer_cert_sha256: Vec<String>,
    /// Whether the application is debuggable.
    pub debuggable: bool,
    /// Whether application backup is allowed.
    pub allow_backup: bool,
    /// Whether cleartext network traffic is permitted.
    pub cleartext: bool,
}

impl ApkMetadata {
    /// Returns a human-readable signature scheme summary.
    ///
    /// # Returns
    ///
    /// The joined scheme names, or `none detected`.
    #[must_use]
    pub fn signing_label(&self) -> String {
        if self.signature_schemes.is_empty() {
            return "none detected".to_string();
        }
        self.signature_schemes.join(", ")
    }
}

/// Parses an Android package or a standalone DEX image.
///
/// # Arguments
///
/// * `bytes` - Target file bytes.
///
/// # Returns
///
/// The recovered metadata, or `None` when the target is not Android content.
#[must_use]
pub fn parse_apk(bytes: &[u8]) -> Option<ApkMetadata> {
    if bytes.starts_with(&dex::DEX_MAGIC_PREFIX) {
        return raw_dex(bytes);
    }
    let entries = zip::parse_central(bytes);
    let manifest = zip::find_entry(&entries, MANIFEST_ENTRY)?;
    Some(assemble(bytes, &entries, manifest))
}

/// Assembles package metadata from archive contents.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `entries` - Archive directory entries.
/// * `manifest` - Manifest directory entry.
///
/// # Returns
///
/// The recovered metadata.
fn assemble(bytes: &[u8], entries: &[ZipEntry], manifest: &ZipEntry) -> ApkMetadata {
    let mut apk = base_metadata(bytes, entries);
    fill_manifest(&mut apk, bytes, manifest);
    apk.native_abis = native_abis(entries);
    fill_signing(&mut apk, bytes, entries);
    apk
}

/// Builds metadata for a standalone DEX file.
///
/// # Arguments
///
/// * `bytes` - DEX file bytes.
///
/// # Returns
///
/// The recovered metadata, or `None` when the header is invalid.
fn raw_dex(bytes: &[u8]) -> Option<ApkMetadata> {
    let dex = dex::parse_dex_header(bytes)?;
    Some(ApkMetadata { dex_count: 1, dexes: vec![dex], ..Default::default() })
}

/// Collects the package identity and DEX inventory.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `entries` - Archive directory entries.
///
/// # Returns
///
/// Metadata holding the DEX inventory.
fn base_metadata(bytes: &[u8], entries: &[ZipEntry]) -> ApkMetadata {
    let dexes = collect_dexes(bytes, entries);
    ApkMetadata { dex_count: dexes.len(), dexes, ..Default::default() }
}

/// Applies parsed manifest findings.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `bytes` - Whole target file.
/// * `manifest` - Manifest directory entry.
fn fill_manifest(apk: &mut ApkMetadata, bytes: &[u8], manifest: &ZipEntry) {
    let Some(data) = zip::entry_data(bytes, manifest) else {
        return;
    };
    if let Some(found) = axml::parse(&data) {
        apply_manifest(apk, &found);
    }
}

/// Copies parsed manifest findings into APK metadata.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `found` - Parsed manifest.
fn apply_manifest(apk: &mut ApkMetadata, found: &Manifest) {
    copy_identity(apk, found);
    copy_sdk(apk, found);
    apk.permissions.clone_from(&found.permissions);
    apk.components.clone_from(&found.components);
    apk.meta_data.clone_from(&found.meta_data);
}

/// Copies package identity fields.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `found` - Parsed manifest.
fn copy_identity(apk: &mut ApkMetadata, found: &Manifest) {
    apk.package_name.clone_from(&found.package_name);
    apk.label.clone_from(&found.label);
    apk.app_class.clone_from(&found.app_class);
    apk.version_name.clone_from(&found.version_name);
}

/// Copies version, SDK, and security flag fields.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `found` - Parsed manifest.
fn copy_sdk(apk: &mut ApkMetadata, found: &Manifest) {
    apk.version_code.clone_from(&found.version_code);
    apk.min_sdk.clone_from(&found.min_sdk);
    apk.target_sdk.clone_from(&found.target_sdk);
    apk.debuggable = found.debuggable;
    apk.allow_backup = found.allow_backup;
    apk.cleartext = found.cleartext;
}

/// Parses every DEX file of the archive.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `entries` - Archive directory entries.
///
/// # Returns
///
/// The parsed DEX files, ordered by their `classesN.dex` rank.
fn collect_dexes(bytes: &[u8], entries: &[ZipEntry]) -> Vec<DexMetadata> {
    let mut found: Vec<(u32, DexMetadata)> = entries
        .iter()
        .filter(|entry| dex_rank(&entry.name).is_some())
        .take(MAX_DEX)
        .filter_map(|entry| ranked_dex(bytes, entry))
        .collect();
    found.sort_by_key(|(rank, _)| *rank);
    found.into_iter().map(|(_, dex)| dex).collect()
}

/// Parses one ranked DEX entry.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `entry` - Archive directory entry.
///
/// # Returns
///
/// The rank and parsed metadata, or `None` when the entry is not a DEX file.
fn ranked_dex(bytes: &[u8], entry: &ZipEntry) -> Option<(u32, DexMetadata)> {
    let rank = dex_rank(&entry.name)?;
    let data = zip::entry_data(bytes, entry)?;
    let mut dex = dex::parse_dex_header(&data)?;
    dex.name.clone_from(&entry.name);
    Some((rank, dex))
}

/// Returns the class number encoded in a top-level DEX file name.
///
/// # Arguments
///
/// * `name` - Entry path.
///
/// # Returns
///
/// `1` for `classes.dex`, `N` for `classesN.dex`, or `None` for other entries.
fn dex_rank(name: &str) -> Option<u32> {
    let (stem, extension) = name.rsplit_once('.')?;
    let rest = stem.strip_prefix("classes")?;
    extension.eq_ignore_ascii_case("dex").then(|| dex_number(rest)).flatten()
}

/// Parses the class number of a DEX file stem.
///
/// # Arguments
///
/// * `rest` - Text following `classes`.
///
/// # Returns
///
/// `1` for an empty suffix, the parsed number, or `None` when not numeric.
fn dex_number(rest: &str) -> Option<u32> {
    let digits = rest.chars().all(|c| c.is_ascii_digit());
    let rank = rest.parse().ok().or_else(|| rest.is_empty().then_some(1));
    digits.then_some(rank).flatten()
}

/// Collects native library ABI directories.
///
/// # Arguments
///
/// * `entries` - Archive directory entries.
///
/// # Returns
///
/// The ABI directory names.
fn native_abis(entries: &[ZipEntry]) -> Vec<String> {
    let mut abis = Vec::new();
    for entry in entries {
        add_abi(&mut abis, &entry.name);
    }
    abis
}

/// Records the ABI directory of one library path.
///
/// # Arguments
///
/// * `abis` - Accumulated ABI names.
/// * `name` - Entry path.
fn add_abi(abis: &mut Vec<String>, name: &str) {
    let mut parts = name.split('/');
    let (Some("lib"), Some(abi)) = (parts.next(), parts.next()) else {
        return;
    };
    let room = abis.len() < MAX_ABIS && !abis.iter().any(|a| a == abi);
    if room {
        abis.push(abi.to_string());
    }
}

/// Fills signature schemes and signer certificate fingerprints.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `bytes` - Whole target file.
/// * `entries` - Archive directory entries.
fn fill_signing(apk: &mut ApkMetadata, bytes: &[u8], entries: &[ZipEntry]) {
    push_jar_scheme(apk, entries);
    for (id, value) in signing_pairs(bytes) {
        record_scheme(apk, id);
        apk.signer_cert_sha256.extend(cert_fingerprints(value));
    }
    dedupe_certs(&mut apk.signer_cert_sha256);
}

/// Records the JAR signature scheme when the archive carries one.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `entries` - Archive directory entries.
fn push_jar_scheme(apk: &mut ApkMetadata, entries: &[ZipEntry]) {
    if has_jar_signature(entries) {
        apk.signature_schemes.push("v1 (JAR)".to_string());
    }
}

/// Sorts and deduplicates certificate fingerprints.
///
/// # Arguments
///
/// * `certs` - Certificate fingerprints.
fn dedupe_certs(certs: &mut Vec<String>) {
    certs.sort();
    certs.dedup();
}

/// Records the scheme named by a signing-block identifier.
///
/// # Arguments
///
/// * `apk` - Output metadata.
/// * `id` - Signing-block pair identifier.
fn record_scheme(apk: &mut ApkMetadata, id: u32) {
    let scheme = match id {
        SIGNATURE_V2 => "v2",
        SIGNATURE_V3 => "v3",
        SIGNATURE_V31 => "v3.1",
        _ => return,
    };
    apk.signature_schemes.push(scheme.to_string());
}

/// Reports whether the archive carries a complete JAR signature.
///
/// # Arguments
///
/// * `entries` - Archive directory entries.
///
/// # Returns
///
/// `true` when both a manifest digest file and a signer block exist.
fn has_jar_signature(entries: &[ZipEntry]) -> bool {
    let names: Vec<&str> = entries.iter().filter_map(|entry| root_name(&entry.name)).collect();
    let block = names.iter().any(|name| is_signer_file(name));
    let digest = names.iter().any(|name| is_extension(name, &["SF"]));
    block && digest
}

/// Returns the name of a root-level `META-INF` entry.
///
/// # Arguments
///
/// * `name` - Entry path.
///
/// # Returns
///
/// The name after `META-INF/`, or `None` for other paths.
fn root_name(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("META-INF/")?;
    (!rest.contains('/')).then_some(rest)
}

/// Reports whether an entry name has a signature block extension.
///
/// # Arguments
///
/// * `name` - Entry name.
///
/// # Returns
///
/// `true` for `.RSA`, `.DSA`, or `.EC` files.
fn is_signer_file(name: &str) -> bool {
    is_extension(name, &["RSA", "DSA", "EC"])
}

/// Reports whether a file name has one of the wanted extensions.
///
/// # Arguments
///
/// * `name` - File name.
/// * `wanted` - Accepted extensions, without the dot.
///
/// # Returns
///
/// `true` when the extension matches case-insensitively.
fn is_extension(name: &str, wanted: &[&str]) -> bool {
    let extension = name.rsplit('.').next().unwrap_or("");
    wanted.iter().any(|ext| extension.eq_ignore_ascii_case(ext))
}

/// Reads the APK signing-block identifier and value pairs.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
///
/// # Returns
///
/// The identifier and value pairs, empty when no signing block is present.
fn signing_pairs(bytes: &[u8]) -> Vec<(u32, &[u8])> {
    let Some((start, end)) = signing_region(bytes) else {
        return Vec::new();
    };
    collect_pairs(bytes, start, end)
}

/// Locates the pair region of the APK signing block.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
///
/// # Returns
///
/// The pair start and end offsets, or `None` when the block is absent.
fn signing_region(bytes: &[u8]) -> Option<(usize, usize)> {
    let central = zip::central_directory(bytes)?;
    signing_span(bytes, central)
}

/// Locates the pair region from the central directory offset.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `central` - Central directory offset.
///
/// # Returns
///
/// The pair start and end offsets, or `None` when the block is absent.
fn signing_span(bytes: &[u8], central: usize) -> Option<(usize, usize)> {
    has_signing_magic(bytes, central)?.then_some(())?;
    let size_at = central.checked_sub(24)?;
    let size = block_size(bytes, size_at)?;
    let start = central.checked_sub(size.checked_add(8)?)?;
    let matched = read_u64_le(bytes, start)? == u64::try_from(size).ok()?;
    matched.then_some((start + 8, size_at))
}

/// Reports whether the signing-block magic precedes the central directory.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `central` - Central directory offset.
///
/// # Returns
///
/// `true` when the magic matches.
fn has_signing_magic(bytes: &[u8], central: usize) -> Option<bool> {
    let magic_at = central.checked_sub(16)?;
    Some(bytes.get(magic_at..central)? == SIGNING_BLOCK)
}

/// Reads a signing-block size field.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `at` - Offset of the size field.
///
/// # Returns
///
/// The block size, or `None` when out of bounds.
fn block_size(bytes: &[u8], at: usize) -> Option<usize> {
    usize::try_from(read_u64_le(bytes, at)?).ok()
}

/// Collects signing-block pairs up to the inspection cap.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `start` - Pair region start.
/// * `end` - Pair region end.
///
/// # Returns
///
/// The parsed pairs.
fn collect_pairs(bytes: &[u8], start: usize, end: usize) -> Vec<(u32, &[u8])> {
    let mut pairs = Vec::new();
    let mut at = start;
    while let Some((id, value, next)) = pair_at(bytes, at, end).filter(|_| pairs.len() < MAX_PAIRS)
    {
        pairs.push((id, value));
        at = next;
    }
    pairs
}

/// Parses one signing-block pair.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `at` - Pair offset.
/// * `end` - Pair region end.
///
/// # Returns
///
/// The identifier, value, and next offset, or `None` when malformed.
fn pair_at(bytes: &[u8], at: usize, end: usize) -> Option<(u32, &[u8], usize)> {
    let len = usize::try_from(read_u64_le(bytes, at)?).ok()?;
    let next = at.checked_add(8)?.checked_add(len)?;
    let start = at.checked_add(12)?;
    let value = bytes.get(start..next)?;
    let valid = len >= 4 && next <= end;
    valid.then(|| (read_u32_le(bytes, at + 8).unwrap_or(0), value, next))
}

/// Extracts signer certificate fingerprints from a signing-block value.
///
/// # Arguments
///
/// * `value` - v2 or v3 block value.
///
/// # Returns
///
/// The certificate SHA-256 fingerprints.
fn cert_fingerprints(value: &[u8]) -> Vec<String> {
    let mut at = 0;
    let Some(signers) = take_len(value, &mut at) else {
        return Vec::new();
    };
    signer_certs(signers)
}

/// Extracts the certificates of every signer in a sequence.
///
/// # Arguments
///
/// * `signers` - Length-prefixed signer sequence.
///
/// # Returns
///
/// The certificate SHA-256 fingerprints.
fn signer_certs(signers: &[u8]) -> Vec<String> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(signer) = take_len(signers, &mut at) {
        found.extend(cert_digests(signer));
    }
    found.truncate(MAX_CERTS);
    found
}
/// Extracts the certificates of one signer.
///
/// # Arguments
///
/// * `signer` - Length-prefixed signer structure.
///
/// # Returns
///
/// The certificate SHA-256 fingerprints.
fn cert_digests(signer: &[u8]) -> Vec<String> {
    let mut at = 0;
    let Some(signed_data) = take_len(signer, &mut at) else {
        return Vec::new();
    };
    certs_in(signed_data)
}

/// Extracts the certificate list of one signed-data structure.
///
/// # Arguments
///
/// * `signed` - Length-prefixed signed-data structure.
///
/// # Returns
///
/// The certificate SHA-256 fingerprints.
fn certs_in(signed: &[u8]) -> Vec<String> {
    let mut at = 0;
    if take_len(signed, &mut at).is_none() {
        return Vec::new();
    }
    let Some(block) = take_len(signed, &mut at) else {
        return Vec::new();
    };
    cert_list(block)
}

/// Fingerprints each length-prefixed certificate.
///
/// # Arguments
///
/// * `block` - Certificate sequence.
///
/// # Returns
///
/// The SHA-256 fingerprints.
fn cert_list(block: &[u8]) -> Vec<String> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(cert) = take_len(block, &mut at) {
        found.push(hash_cert(cert));
    }
    found.truncate(MAX_CERTS);
    found
}

/// Hashes one DER certificate.
///
/// # Arguments
///
/// * `cert` - Certificate bytes.
///
/// # Returns
///
/// The SHA-256 digest as lowercase hex.
fn hash_cert(cert: &[u8]) -> String {
    hashes::hex(&Sha256::digest(cert))
}

/// Reads one little-endian length-prefixed slice.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `at` - Cursor advanced past the slice.
///
/// # Returns
///
/// The slice, or `None` when truncated.
fn take_len<'a>(bytes: &'a [u8], at: &mut usize) -> Option<&'a [u8]> {
    let len = usize::try_from(read_u32_le(bytes, *at)?).ok()?;
    let start = at.checked_add(4)?;
    let end = start.checked_add(len)?;
    let value = bytes.get(start..end)?;
    *at = end;
    Some(value)
}

/// Reads a little-endian 32-bit word.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `offset` - Offset of the word.
///
/// # Returns
///
/// The word, or `None` when out of bounds.
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let b = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Reads a little-endian 64-bit word.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `offset` - Offset of the word.
///
/// # Returns
///
/// The word, or `None` when out of bounds.
fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let b = bytes.get(offset..offset + 8)?;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

/// Formats Android package metadata as a human-readable summary.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// Formatted summary string.
#[must_use]
pub fn format_apk_summary(apk: &ApkMetadata) -> String {
    let mut out = String::new();
    append_identity(&mut out, apk);
    append_counts(&mut out, apk);
    append_permissions(&mut out, apk);
    append_dex_totals(&mut out, apk);
    append_signing(&mut out, apk);
    out
}

/// Appends package identity lines.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `apk` - Extracted package metadata.
fn append_identity(out: &mut String, apk: &ApkMetadata) {
    let pkg = if apk.package_name.is_empty() {
        "unknown"
    } else {
        &apk.package_name
    };
    let _ = writeln!(out, "Package: {pkg}");
    append_version(out, apk);
}

/// Appends version and SDK lines when the manifest declared them.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `apk` - Extracted package metadata.
fn append_version(out: &mut String, apk: &ApkMetadata) {
    if !apk.version_name.is_empty() || !apk.version_code.is_empty() {
        let version = format!("{} ({})", apk.version_name, apk.version_code);
        let _ = writeln!(out, "Version: {version}");
    }
    if !apk.min_sdk.is_empty() || !apk.target_sdk.is_empty() {
        let sdk = format!("min {}, target {}", apk.min_sdk, apk.target_sdk);
        let _ = writeln!(out, "SDK: {sdk}");
    }
}

/// Appends inventory count lines.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `apk` - Extracted package metadata.
fn append_counts(out: &mut String, apk: &ApkMetadata) {
    let _ = writeln!(out, "DEX Files: {}", apk.dex_count);
    let _ = writeln!(out, "Components: {}", component_text(apk));
    let _ = writeln!(out, "Native ABIs: {}", apk.native_abis.len());
    let _ = writeln!(out, "Signature: {}", apk.signing_label());
}

/// Summarizes declared components and their exported count.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The component count and exported count.
fn component_text(apk: &ApkMetadata) -> String {
    let exported = apk.components.iter().filter(|c| c.exported == Some(true)).count();
    format!("{} ({exported} exported)", apk.components.len())
}

/// Appends a bounded permission list.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `apk` - Extracted package metadata.
fn append_permissions(out: &mut String, apk: &ApkMetadata) {
    if apk.permissions.is_empty() {
        return;
    }
    let shown = permission_sample(apk);
    let _ = writeln!(out, "Permissions ({}): {shown}", apk.permissions.len());
}

/// Builds a bounded permission sample.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The permission names, with a suffix when some are hidden.
fn permission_sample(apk: &ApkMetadata) -> String {
    const MAX: usize = 8;
    let shown: Vec<&str> = apk.permissions.iter().take(MAX).map(String::as_str).collect();
    let more = apk.permissions.len().saturating_sub(MAX);
    let suffix = hidden_suffix(more);
    format!("{}{suffix}", shown.join(", "))
}

/// Formats the hidden-permission suffix.
///
/// # Arguments
///
/// * `more` - Number of hidden permissions.
///
/// # Returns
///
/// A parenthesized suffix, or an empty string when nothing is hidden.
fn hidden_suffix(more: usize) -> String {
    if more == 0 {
        return String::new();
    }
    format!(" (+{more} more)")
}

/// Appends DEX class and method identifier totals.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `apk` - Extracted package metadata.
fn append_dex_totals(out: &mut String, apk: &ApkMetadata) {
    if apk.dexes.is_empty() {
        return;
    }
    let classes: usize = apk.dexes.iter().map(|d| d.class_count).sum();
    let methods: usize = apk.dexes.iter().map(|d| d.method_count).sum();
    let _ = writeln!(out, "Classes: {classes} | Method IDs: {methods}");
}

/// Appends the signer certificate fingerprints.
///
/// # Arguments
///
/// * `out` - Destination buffer.
/// * `apk` - Extracted package metadata.
fn append_signing(out: &mut String, apk: &ApkMetadata) {
    for cert in apk.signer_cert_sha256.iter().take(MAX_CERTS) {
        let _ = writeln!(out, "Signer certificate SHA-256: {cert}");
    }
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// Zip local file header signature.
    const LOCAL: &[u8; 4] = b"PK\x03\x04";

    /// Zip central directory signature.
    const CENTRAL: &[u8; 4] = b"PK\x01\x02";

    /// Zip end record signature.
    const EOCD: &[u8; 4] = b"PK\x05\x06";

    /// Builds a stored local file header.
    ///
    /// # Arguments
    ///
    /// * `name` - Entry path.
    /// * `data` - Entry payload.
    ///
    /// # Returns
    ///
    /// The encoded local header and payload.
    fn local(name: &str, data: &[u8]) -> Vec<u8> {
        let mut out = local_header(name, data.len());
        out.extend_from_slice(data);
        out
    }

    /// Builds a stored local file header without its payload.
    ///
    /// # Arguments
    ///
    /// * `name` - Entry path.
    /// * `len` - Payload size.
    ///
    /// # Returns
    ///
    /// The encoded local header.
    fn local_header(name: &str, len: usize) -> Vec<u8> {
        let size = u32::try_from(len).unwrap();
        let mut out = vec![0u8; 30];
        out[..4].copy_from_slice(LOCAL);
        out[18..22].copy_from_slice(&size.to_le_bytes());
        out[22..26].copy_from_slice(&size.to_le_bytes());
        out[26..28].copy_from_slice(&u16::try_from(name.len()).unwrap().to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out
    }

    /// Builds a central directory entry.
    ///
    /// # Arguments
    ///
    /// * `name` - Entry path.
    /// * `offset` - Local header offset.
    /// * `size` - Payload size.
    ///
    /// # Returns
    ///
    /// The encoded central header.
    fn central(name: &str, offset: u32, size: u32) -> Vec<u8> {
        let mut out = vec![0u8; 46];
        out[..4].copy_from_slice(CENTRAL);
        out[20..24].copy_from_slice(&size.to_le_bytes());
        out[24..28].copy_from_slice(&size.to_le_bytes());
        out[28..30].copy_from_slice(&u16::try_from(name.len()).unwrap().to_le_bytes());
        out[42..46].copy_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out
    }

    /// Builds a stored zip archive.
    ///
    /// # Arguments
    ///
    /// * `files` - Entry names and payloads.
    ///
    /// # Returns
    ///
    /// The archive bytes.
    fn archive(files: &[(&str, &[u8])]) -> Vec<u8> {
        let (mut out, directory) = split_body(files);
        let start = u32::try_from(out.len()).unwrap();
        let width = u32::try_from(directory.len()).unwrap();
        out.extend(directory);
        out.extend(end_record(start, width, files.len()));
        out
    }

    /// Splits an archive into its body and central directory.
    ///
    /// # Arguments
    ///
    /// * `files` - Entry names and payloads.
    ///
    /// # Returns
    ///
    /// The local body and the central directory.
    fn split_body(files: &[(&str, &[u8])]) -> (Vec<u8>, Vec<u8>) {
        let mut body = Vec::new();
        let mut directory = Vec::new();
        for (name, data) in files {
            push_entry(&mut body, &mut directory, name, data);
        }
        (body, directory)
    }

    /// Appends one local entry and its central header.
    ///
    /// # Arguments
    ///
    /// * `body` - Local body.
    /// * `directory` - Central directory.
    /// * `name` - Entry path.
    /// * `data` - Entry payload.
    fn push_entry(body: &mut Vec<u8>, directory: &mut Vec<u8>, name: &str, data: &[u8]) {
        let offset = u32::try_from(body.len()).unwrap();
        let size = u32::try_from(data.len()).unwrap();
        body.extend(local(name, data));
        directory.extend(central(name, offset, size));
    }

    /// Builds an end-of-central-directory record.
    ///
    /// # Arguments
    ///
    /// * `start` - Central directory offset.
    /// * `width` - Central directory size.
    /// * `count` - Entry count.
    ///
    /// # Returns
    ///
    /// The encoded record.
    fn end_record(start: u32, width: u32, count: usize) -> Vec<u8> {
        let count = u16::try_from(count).unwrap();
        let mut tail = count.to_le_bytes().to_vec();
        tail.extend_from_slice(&count.to_le_bytes());
        tail.extend_from_slice(&width.to_le_bytes());
        tail.extend_from_slice(&start.to_le_bytes());
        tail.extend_from_slice(&[0, 0]);
        [EOCD.as_slice(), &[0u8; 4], tail.as_slice()].concat()
    }

    /// Builds a minimal DEX header.
    ///
    /// # Returns
    ///
    /// The header bytes.
    fn dex_header() -> Vec<u8> {
        let mut data = vec![0u8; 112];
        data[..4].copy_from_slice(&dex::DEX_MAGIC_PREFIX);
        data[4..7].copy_from_slice(b"035");
        data[56..60].copy_from_slice(&7u32.to_le_bytes());
        data[88..92].copy_from_slice(&11u32.to_le_bytes());
        data[96..100].copy_from_slice(&3u32.to_le_bytes());
        data
    }

    /// Builds an archive carrying a manifest and one DEX file.
    ///
    /// # Returns
    ///
    /// The archive bytes.
    fn sample() -> Vec<u8> {
        let dex = dex_header();
        archive(&[(MANIFEST_ENTRY, b"axml"), ("classes.dex", &dex)])
    }

    /// Builds a length-prefixed byte sequence.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Sequence bytes.
    ///
    /// # Returns
    ///
    /// The encoded sequence.
    fn length_prefixed(bytes: &[u8]) -> Vec<u8> {
        let mut out = u32::try_from(bytes.len()).unwrap().to_le_bytes().to_vec();
        out.extend_from_slice(bytes);
        out
    }

    /// Builds v2 signed data with one certificate.
    ///
    /// # Arguments
    ///
    /// * `cert` - Certificate bytes.
    ///
    /// # Returns
    ///
    /// The encoded signed data.
    fn signed_data(cert: &[u8]) -> Vec<u8> {
        let certificates = length_prefixed(cert);
        let mut out = length_prefixed(&[]);
        out.extend(length_prefixed(&certificates));
        out.extend(length_prefixed(&[]));
        out
    }

    /// Wraps signed data in a v2 signer structure.
    ///
    /// # Arguments
    ///
    /// * `signed` - Signed data.
    ///
    /// # Returns
    ///
    /// The encoded signer.
    fn signer_value(signed: &[u8]) -> Vec<u8> {
        let mut out = length_prefixed(signed);
        out.extend(length_prefixed(&[]));
        out.extend(length_prefixed(&[]));
        out
    }

    /// Builds a v2 signing-block value with one signer and one certificate.
    ///
    /// # Arguments
    ///
    /// * `cert` - Certificate bytes.
    ///
    /// # Returns
    ///
    /// The encoded value.
    fn v2_value(cert: &[u8]) -> Vec<u8> {
        let signer = signer_value(&signed_data(cert));
        length_prefixed(&length_prefixed(&signer))
    }

    /// Builds one signing-block pair.
    ///
    /// # Arguments
    ///
    /// * `id` - Pair identifier.
    /// * `value` - Pair value.
    ///
    /// # Returns
    ///
    /// The encoded pair.
    fn signing_pair(id: u32, value: &[u8]) -> Vec<u8> {
        let len = u64::try_from(value.len() + 4).unwrap();
        let mut out = len.to_le_bytes().to_vec();
        out.extend(id.to_le_bytes());
        out.extend_from_slice(value);
        out
    }

    /// Wraps pairs in an APK signing block.
    ///
    /// # Arguments
    ///
    /// * `pairs` - Encoded pairs.
    ///
    /// # Returns
    ///
    /// The encoded block.
    fn signing_block(pairs: &[u8]) -> Vec<u8> {
        let size = u64::try_from(pairs.len() + 24).unwrap();
        let mut out = size.to_le_bytes().to_vec();
        out.extend_from_slice(pairs);
        out.extend(size.to_le_bytes());
        out.extend_from_slice(SIGNING_BLOCK);
        out
    }

    /// Builds a stored zip archive with a signing block before its directory.
    ///
    /// # Arguments
    ///
    /// * `files` - Entry names and payloads.
    /// * `block` - Encoded signing block.
    ///
    /// # Returns
    ///
    /// The archive bytes.
    fn signed_archive(files: &[(&str, &[u8])], block: &[u8]) -> Vec<u8> {
        let (mut out, directory) = split_body(files);
        out.extend_from_slice(block);
        let start = u32::try_from(out.len()).unwrap();
        let width = u32::try_from(directory.len()).unwrap();
        out.extend(directory);
        out.extend(end_record(start, width, files.len()));
        out
    }

    /// Verifies that DEX files are inventoried from the archive.
    #[test]
    fn test_apk_counts_dex_files() {
        let apk = parse_apk(&sample()).unwrap();
        assert_eq!(apk.dex_count, 1);
        assert_eq!(apk.dexes[0].version, "035");
        assert_eq!(apk.dexes[0].name, "classes.dex");
    }

    /// Verifies that DEX files are ordered by class number.
    #[test]
    fn test_apk_orders_dex_files() {
        let first = dex_header();
        let second = dex_header();
        let archive = archive(&[
            (MANIFEST_ENTRY, b"axml"),
            ("classes2.dex", &second),
            ("classes.dex", &first),
        ]);
        assert_dex_order(&archive);
    }

    /// Asserts the class-number ordering of a parsed archive.
    ///
    /// # Arguments
    ///
    /// * `archive` - Archive bytes.
    fn assert_dex_order(archive: &[u8]) {
        let apk = parse_apk(archive).unwrap();
        assert_eq!(apk.dexes[0].name, "classes.dex");
        assert_eq!(apk.dexes[1].name, "classes2.dex");
    }

    /// Verifies that nested DEX files are not counted as app code.
    #[test]
    fn test_apk_ignores_nested_dex() {
        let nested = archive(&[
            (MANIFEST_ENTRY, b"axml"),
            ("assets/sdk/classes.dex", b"dex\n035"),
        ]);
        let apk = parse_apk(&nested).unwrap();
        assert_eq!(apk.dex_count, 0);
    }

    /// Verifies that archives without a manifest are rejected.
    #[test]
    fn test_apk_requires_manifest() {
        assert!(parse_apk(&archive(&[("classes.dex", b"dex\n035")])).is_none());
    }

    /// Verifies native ABI directory recovery.
    #[test]
    fn test_apk_native_abis() {
        let entries = [
            ZipEntry { name: "lib/arm64-v8a/libcocos.so".into(), ..Default::default() },
            ZipEntry { name: "lib/armeabi-v7a/libcocos.so".into(), ..Default::default() },
            ZipEntry { name: "classes.dex".into(), ..Default::default() },
        ];
        assert_eq!(native_abis(&entries), vec!["arm64-v8a", "armeabi-v7a"]);
    }

    /// Verifies that a JAR signature requires both a digest and a signer block.
    #[test]
    fn test_apk_signature_scheme_v1() {
        let entries = [
            ZipEntry { name: "META-INF/CERT.SF".into(), ..Default::default() },
            ZipEntry { name: "META-INF/CERT.RSA".into(), ..Default::default() },
        ];
        let mut apk = ApkMetadata::default();
        fill_signing(&mut apk, b"", &entries);
        assert_eq!(apk.signature_schemes, vec!["v1 (JAR)"]);
    }

    /// Verifies that a digest file alone is not a signature.
    #[test]
    fn test_apk_signature_requires_block() {
        let entries = [ZipEntry { name: "META-INF/CERT.SF".into(), ..Default::default() }];
        let mut apk = ApkMetadata::default();
        fill_signing(&mut apk, b"", &entries);
        assert_eq!(apk.signature_schemes.len(), 0);
    }

    /// Verifies v2 scheme detection and certificate fingerprinting.
    #[test]
    fn test_apk_signature_v2_fingerprint() {
        let cert = b"certificate-der";
        let pair = signing_pair(SIGNATURE_V2, &v2_value(cert));
        let block = signing_block(&pair);
        let archive = signed_archive(&[(MANIFEST_ENTRY, b"axml")], &block);
        let apk = parse_apk(&archive).unwrap();
        let expected = hashes::hex(&Sha256::digest(cert));
        assert_eq!(apk.signature_schemes, vec!["v2"]);
        assert_eq!(apk.signer_cert_sha256, vec![expected]);
    }

    /// Verifies that signing-block magic inside entry payloads is ignored.
    #[test]
    fn test_apk_signature_magic_in_payload_ignored() {
        let mut payload = SIGNING_BLOCK.to_vec();
        payload.extend_from_slice(b"padding-bytes-after-the-magic");
        let archive = archive(&[(MANIFEST_ENTRY, b"axml"), ("assets/marker.bin", &payload)]);
        let apk = parse_apk(&archive).unwrap();
        assert_eq!(apk.signature_schemes.len(), 0);
        assert_eq!(apk.signer_cert_sha256.len(), 0);
    }

    /// Builds summary metadata for formatting tests.
    ///
    /// # Returns
    ///
    /// The package metadata.
    fn summary_metadata() -> ApkMetadata {
        let dexes = vec![DexMetadata { class_count: 4, method_count: 9, ..Default::default() }];
        ApkMetadata {
            package_name: "com.test".into(),
            version_name: "1.5".into(),
            signature_schemes: vec!["v2".into()],
            dexes,
            ..Default::default()
        }
    }

    /// Verifies summary formatting.
    #[test]
    fn test_apk_summary_formatting() {
        let text = format_apk_summary(&summary_metadata());
        assert!(text.contains("com.test") && text.contains("Classes: 4 | Method IDs: 9"));
        assert!(text.contains("Signature: v2"));
    }
}
