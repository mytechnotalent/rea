//! Android Package Findings
//!
//! **File:** `android.rs`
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

// Import dependencies from rea_engine
use rea_engine::{apk::ApkMetadata, axml::Component, detect::Format, Analysis, DexMetadata};

// Import dependencies from rea_report
use rea_report::{Block, Section, Table};

// Import crate::compose::text
use crate::compose::text;

/// Identity table columns.
const IDENTITY_HEADERS: [&str; 2] = ["Property", "Value"];

/// Permission table columns.
const PERMISSION_HEADERS: [&str; 1] = ["Permission"];

/// Component table columns.
const COMPONENT_HEADERS: [&str; 3] = ["Kind", "Component", "Exported"];

/// DEX inventory table columns.
const DEX_HEADERS: [&str; 4] = ["DEX file", "Classes", "Method IDs", "Strings"];

/// Maximum DEX rows listed.
const MAX_DEX: usize = 32;

/// Meta-data table columns.
const META_HEADERS: [&str; 2] = ["Meta-data key", "Value"];

/// Maximum permission rows listed.
const MAX_PERMISSIONS: usize = 120;

/// Maximum component rows listed.
const MAX_COMPONENTS: usize = 60;

/// Maximum meta-data rows listed.
const MAX_META: usize = 30;

/// Maximum ABI names listed inline.
const MAX_ABIS: usize = 6;

/// Explanation placed above the permission table.
const PERMISSION_NOTE: &str = "Observed: permissions are declared in the compiled manifest; they \
bound what the package can request at install time.";

/// Statement used when the manifest could not be decoded.
const NO_MANIFEST: &str = "Observed: no decodable AndroidManifest.xml was found, so package \
identity, permissions, and components are unavailable.";

/// Finding used for a debuggable build.
const DEBUGGABLE: &str = "Inferred: the manifest sets android:debuggable, so a debuggable build \
is shipped.";

/// Finding used when cleartext traffic is permitted.
const CLEARTEXT: &str = "Inferred: the manifest allows cleartext HTTP traffic, widening \
interception and downgrade attacks on untrusted networks.";

/// Finding used when application backup is enabled.
const BACKUP: &str = "Inferred: android:allowBackup is enabled, so application data can be \
extracted through platform backup.";

/// Finding used when every hardening flag is set safely.
const HARDENED: &str =
    "Observed: debugging, backup, and cleartext traffic are all disabled in the \
manifest.";

/// Builds the Android package sections.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The sections for Android packages, otherwise none.
pub fn sections(analysis: &Analysis) -> Vec<Section> {
    match analysis.apk.as_ref() {
        Some(apk) => package_sections(analysis, apk),
        None => Vec::new(),
    }
}

/// Builds every package section.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The package sections.
fn package_sections(analysis: &Analysis, apk: &ApkMetadata) -> Vec<Section> {
    let mut out = vec![identity(analysis, apk)];
    out.extend(dex_inventory(apk));
    out.extend(permissions(apk));
    out.extend(components(apk));
    out.extend(meta_data(apk));
    out.extend(hardening(apk));
    out
}

/// Builds the package identity section.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The identity section.
fn identity(analysis: &Analysis, apk: &ApkMetadata) -> Section {
    let section = Section::new(identity_title(analysis));
    if apk.package_name.is_empty() {
        return unnamed_identity(section);
    }
    let rows = identity_rows(apk);
    section.with(Block::Table(text::pairs(IDENTITY_HEADERS, rows)))
}

/// Names the identity section for the target kind.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The section title.
fn identity_title(analysis: &Analysis) -> &'static str {
    if analysis.format == Format::Dex {
        "Dalvik Executable"
    } else {
        "Android Package"
    }
}

/// Builds the identity section for an unnamed target.
///
/// # Arguments
///
/// * `section` - Section under construction.
///
/// # Returns
///
/// The section with the manifest limitation.
fn unnamed_identity(section: Section) -> Section {
    section.with(text::paragraph(NO_MANIFEST))
}

/// Builds the identity table rows.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The table rows.
fn identity_rows(apk: &ApkMetadata) -> Vec<(String, String)> {
    let mut rows = identity_core(apk);
    rows.extend(identity_build(apk));
    rows.extend(identity_code(apk));
    rows
}

/// Builds the package name and version rows.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The rows.
fn identity_core(apk: &ApkMetadata) -> Vec<(String, String)> {
    let version = format!("{} ({})", apk.version_name, apk.version_code);
    let rows = [
        pair("Package", &apk.package_name),
        pair("Version", &version),
    ];
    rows.to_vec()
}

/// Builds the SDK, class, and label rows.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The rows.
fn identity_build(apk: &ApkMetadata) -> Vec<(String, String)> {
    let sdk = format!("min {}, target {}", apk.min_sdk, apk.target_sdk);
    let rows = [
        pair("Label", &apk.label),
        pair("SDK range", &sdk),
        pair("Application class", &apk.app_class),
    ];
    rows.to_vec()
}

/// Builds the signature, DEX, and ABI rows.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The rows.
fn identity_code(apk: &ApkMetadata) -> Vec<(String, String)> {
    let mut rows = identity_signature(apk);
    rows.push(pair("Declared code", &dex_totals(apk)));
    rows.push(pair("Native ABIs", &abi_text(apk)));
    rows
}

/// Builds the signature rows.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The scheme and certificate fingerprint rows.
fn identity_signature(apk: &ApkMetadata) -> Vec<(String, String)> {
    let mut rows = vec![pair("Signature", &apk.signing_label())];
    let certs = apk.signer_cert_sha256.iter().map(|cert| {
        let label = "Signer certificate SHA-256".to_string();
        (label, cert.clone())
    });
    rows.extend(certs);
    rows
}

/// Describes the native ABI inventory.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The ABI list, or `none` when the split carries no libraries.
fn abi_text(apk: &ApkMetadata) -> String {
    if apk.native_abis.is_empty() {
        return "none".to_string();
    }
    text::listed(&apk.native_abis, MAX_ABIS)
}

/// Builds one table cell pair.
///
/// # Arguments
///
/// * `key` - Cell label.
/// * `value` - Cell value.
///
/// # Returns
///
/// The populated pair.
fn pair(key: &str, value: &str) -> (String, String) {
    let value = if value.is_empty() {
        "not declared"
    } else {
        value
    };
    (key.to_string(), value.to_string())
}

/// Summarizes declared DEX classes and methods.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The summary text.
fn dex_totals(apk: &ApkMetadata) -> String {
    let classes: usize = apk.dexes.iter().map(|d| d.class_count).sum();
    let methods: usize = apk.dexes.iter().map(|d| d.method_count).sum();
    let (classes, methods) = (
        text::grouped(text::to_u64(classes)),
        text::grouped(text::to_u64(methods)),
    );
    format!("{classes} classes, {methods} method IDs")
}

/// Builds the DEX inventory section.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The section, or `None` when no DEX file parsed.
fn dex_inventory(apk: &ApkMetadata) -> Option<Section> {
    if apk.dexes.is_empty() {
        return None;
    }
    let rows = apk.dexes.iter().map(dex_row).collect();
    let (table, omitted) = text::capped(&DEX_HEADERS, rows, MAX_DEX);
    let section = Section::new("DEX Inventory").with(Block::Table(table));
    Some(text::with_omission(section, omitted, "DEX file"))
}

/// Formats one DEX inventory row.
///
/// # Arguments
///
/// * `dex` - Parsed DEX metadata.
///
/// # Returns
///
/// The row cells.
fn dex_row(dex: &DexMetadata) -> Vec<String> {
    let mut row = vec![dex_name(dex).to_string()];
    row.extend(dex_cells(dex));
    row
}

/// Returns the DEX file name shown in the inventory.
///
/// # Arguments
///
/// * `dex` - Parsed DEX metadata.
///
/// # Returns
///
/// The entry name, or `DEX` for a standalone header.
fn dex_name(dex: &DexMetadata) -> &str {
    if dex.name.is_empty() {
        "DEX"
    } else {
        dex.name.as_str()
    }
}

/// Returns the DEX inventory count cells.
///
/// # Arguments
///
/// * `dex` - Parsed DEX metadata.
///
/// # Returns
///
/// The class, method identifier, and string counts.
fn dex_cells(dex: &DexMetadata) -> [String; 3] {
    let counts = [dex.class_count, dex.method_count, dex.string_count];
    counts.map(|count| text::grouped(text::to_u64(count)))
}

/// Builds the permission section.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The section, or `None` when no permissions are declared.
fn permissions(apk: &ApkMetadata) -> Option<Section> {
    if apk.permissions.is_empty() {
        return None;
    }
    let rows = apk.permissions.iter().map(|p| vec![p.clone()]).collect();
    let (table, omitted) = text::capped(&PERMISSION_HEADERS, rows, MAX_PERMISSIONS);
    let section = Section::new("Android Permissions").with(text::paragraph(PERMISSION_NOTE));
    Some(capped(section, table, omitted, "permission"))
}

/// Appends a capped table and its omission note.
///
/// # Arguments
///
/// * `section` - Section receiving the table.
/// * `table` - Capped table.
/// * `omitted` - Rows omitted by the cap.
/// * `noun` - Row noun used by the omission note.
///
/// # Returns
///
/// The completed section.
fn capped(section: Section, table: Table, omitted: usize, noun: &str) -> Section {
    text::with_omission(section.with(Block::Table(table)), omitted, noun)
}

/// Builds the component section.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The section, or `None` when no components are declared.
fn components(apk: &ApkMetadata) -> Option<Section> {
    if apk.components.is_empty() {
        return None;
    }
    let rows = apk.components.iter().map(component_row).collect();
    let (table, omitted) = text::capped(&COMPONENT_HEADERS, rows, MAX_COMPONENTS);
    let section = Section::new("Android Components").with(Block::Table(table));
    Some(text::with_omission(section, omitted, "component"))
}

/// Formats one component table row.
///
/// # Arguments
///
/// * `component` - Declared component.
///
/// # Returns
///
/// The row cells.
fn component_row(component: &Component) -> Vec<String> {
    let (kind, name) = (component.kind.clone(), component.name.clone());
    vec![kind, name, exported_text(component.exported).to_string()]
}

/// Describes a component's exported flag.
///
/// # Arguments
///
/// * `exported` - Declared exported flag.
///
/// # Returns
///
/// The cell text.
fn exported_text(exported: Option<bool>) -> &'static str {
    match exported {
        Some(true) => "yes",
        Some(false) => "no",
        None => "default",
    }
}

/// Builds the manifest meta-data section.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The section, or `None` when no meta-data is declared.
fn meta_data(apk: &ApkMetadata) -> Option<Section> {
    if apk.meta_data.is_empty() {
        return None;
    }
    let rows = apk.meta_data.iter().map(|(k, v)| vec![k.clone(), v.clone()]).collect();
    let (table, omitted) = text::capped(&META_HEADERS, rows, MAX_META);
    let section = Section::new("Android Manifest Meta-data");
    Some(capped(section, table, omitted, "meta-data entry"))
}

/// Builds the manifest hardening section.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The section, or `None` when the manifest was not decoded.
fn hardening(apk: &ApkMetadata) -> Option<Section> {
    if apk.package_name.is_empty() {
        return None;
    }
    let findings = hardening_findings(apk);
    Some(Section::new("Android Manifest Hardening").with(Block::Bullets(findings)))
}

/// Collects manifest hardening findings.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// One finding per unsafe flag, or one safe finding.
fn hardening_findings(apk: &ApkMetadata) -> Vec<String> {
    let pairs = [(apk.debuggable, DEBUGGABLE), (apk.cleartext, CLEARTEXT)];
    let mut found = enabled_texts(&pairs);
    if apk.allow_backup {
        found.push(BACKUP.to_string());
    }
    found_or_safe(found)
}

/// Returns the enabled flag texts.
///
/// # Arguments
///
/// * `pairs` - Flag state and text pairs.
///
/// # Returns
///
/// The enabled texts.
fn enabled_texts(pairs: &[(bool, &str)]) -> Vec<String> {
    let enabled = pairs.iter().filter(|(on, _)| *on);
    enabled.map(|(_, text)| (*text).to_string()).collect()
}

/// Returns the findings or the safe-manifest finding.
///
/// # Arguments
///
/// * `found` - Unsafe findings.
///
/// # Returns
///
/// The findings, or one safe finding.
fn found_or_safe(found: Vec<String>) -> Vec<String> {
    if found.is_empty() {
        vec![HARDENED.to_string()]
    } else {
        found
    }
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// Builds package metadata with one permission and one exported component.
    ///
    /// # Returns
    ///
    /// The metadata.
    fn apk() -> ApkMetadata {
        let mut apk = base();
        apk.min_sdk = "24".into();
        apk.target_sdk = "36".into();
        apk.permissions = vec!["android.permission.INTERNET".into()];
        apk.components = vec![activity()];
        apk.dexes = vec![dex()];
        apk
    }

    /// Builds the shared package identity.
    ///
    /// # Returns
    ///
    /// The metadata.
    fn base() -> ApkMetadata {
        ApkMetadata {
            package_name: "com.test".into(),
            version_name: "1.5".into(),
            version_code: "6".into(),
            ..Default::default()
        }
    }

    /// Builds one exported activity.
    ///
    /// # Returns
    ///
    /// The component.
    fn activity() -> Component {
        let kind = "activity".to_string();
        let name = "com.test.Main".to_string();
        Component { kind, name, exported: Some(true) }
    }

    /// Builds one DEX inventory entry.
    ///
    /// # Returns
    ///
    /// The DEX metadata.
    fn dex() -> rea_engine::DexMetadata {
        rea_engine::DexMetadata { class_count: 4, method_count: 9, ..Default::default() }
    }

    /// Builds an analysis carrying the package metadata.
    ///
    /// # Returns
    ///
    /// The analysis.
    fn analysis() -> Analysis {
        Analysis { apk: Some(apk()), ..Default::default() }
    }

    /// Verifies that an Android package produces identity and package sections.
    #[test]
    fn test_android_sections() {
        let found = sections(&analysis());
        assert!(found.iter().any(|s| s.heading == "Android Package"));
        assert!(found.iter().any(|s| s.heading == "Android Permissions"));
    }

    /// Verifies that plain data yields no Android sections.
    #[test]
    fn test_android_sections_absent() {
        assert_eq!(sections(&Analysis::default()).len(), 0);
    }

    /// Verifies that unsafe manifest flags are reported.
    #[test]
    fn test_android_hardening_flags() {
        let mut analysis = analysis();
        if let Some(found) = analysis.apk.as_mut() {
            found.cleartext = true;
        }
        let headings: Vec<String> = sections(&analysis).into_iter().map(|s| s.heading).collect();
        assert!(headings.iter().any(|h| h == "Android Manifest Hardening"));
    }
}
