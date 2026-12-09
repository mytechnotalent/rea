//! Machine-Readable JSON Report
//!
//! **File:** `json.rs`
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
use rea_engine::{
    apk::ApkMetadata,
    axml::Component,
    crypto,
    regions::{self, RegionKind},
    rules, vulns, Analysis, DexMetadata,
};

// Import dependencies from serde_json
use serde_json::{json, Map, Value};

/// Renders a machine-readable JSON report.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The pretty-printed JSON document.
#[must_use]
pub fn report(analysis: &Analysis, bytes: &[u8]) -> String {
    let mut map = Map::new();
    identity(&mut map, analysis);
    android(&mut map, analysis);
    structure(&mut map, analysis);
    findings(&mut map, analysis, bytes);
    coverage(&mut map, analysis, bytes);
    serde_json::to_string_pretty(&Value::Object(map)).unwrap_or_default()
}

/// Inserts one key-value pair into the report object.
///
/// # Arguments
///
/// * `map` - Report object.
/// * `key` - Field name.
/// * `value` - Field value.
fn put(map: &mut Map<String, Value>, key: &str, value: Value) {
    map.insert(key.to_string(), value);
}

/// Inserts a coverage object describing analysis completeness.
///
/// # Arguments
///
/// * `map` - Report object.
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
fn coverage(map: &mut Map<String, Value>, analysis: &Analysis, bytes: &[u8]) {
    put(map, "coverage", coverage_value(analysis, bytes));
}

/// Builds the coverage object.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The coverage value.
fn coverage_value(analysis: &Analysis, bytes: &[u8]) -> Value {
    json!({
        "functions": count_functions(analysis),
        "instructions": count_instructions(analysis),
        "strings": analysis.strings.len(),
        "truncated": truncated(analysis),
        "opaque_bytes": opaque_bytes(bytes),
    })
}

/// Counts recovered functions.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The function count.
fn count_functions(analysis: &Analysis) -> usize {
    analysis.disassembly.as_ref().map_or(0, |d| d.functions.len())
}

/// Counts recovered instructions.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The instruction count.
fn count_instructions(analysis: &Analysis) -> usize {
    analysis.disassembly.as_ref().map_or(0, |d| d.instructions)
}

/// Reports whether disassembly stopped early.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// `true` when truncated.
fn truncated(analysis: &Analysis) -> bool {
    analysis.disassembly.as_ref().is_some_and(|d| d.truncated)
}

/// Sums encrypted and compressed region bytes.
///
/// # Arguments
///
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The opaque byte count.
fn opaque_bytes(bytes: &[u8]) -> usize {
    let opaque = |kind: RegionKind| matches!(kind, RegionKind::Encrypted | RegionKind::Compressed);
    regions::segment(bytes).iter().filter(|r| opaque(r.kind)).map(|r| r.size).sum()
}

/// Inserts identity and fingerprint fields.
///
/// # Arguments
///
/// * `map` - Report object.
/// * `analysis` - Completed analysis.
fn identity(map: &mut Map<String, Value>, analysis: &Analysis) {
    put(map, "name", json!(analysis.name));
    put(map, "format", json!(analysis.format.label()));
    put(map, "size", json!(analysis.size));
    put(map, "entropy", json!(analysis.entropy));
    put(map, "sha256", json!(analysis.hashes.sha256));
}

/// Inserts Android package findings when the target is Android content.
///
/// # Arguments
///
/// * `map` - Report object.
/// * `analysis` - Completed analysis.
fn android(map: &mut Map<String, Value>, analysis: &Analysis) {
    if let Some(apk) = &analysis.apk {
        put(map, "apk", apk_value(apk));
    }
}

/// Builds the Android package object.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The nested package value.
fn apk_value(apk: &ApkMetadata) -> Value {
    let mut map = Map::new();
    apk_identity(&mut map, apk);
    apk_inventory(&mut map, apk);
    apk_security(&mut map, apk);
    Value::Object(map)
}

/// Inserts package identity fields.
///
/// # Arguments
///
/// * `map` - Package object.
/// * `apk` - Extracted package metadata.
fn apk_identity(map: &mut Map<String, Value>, apk: &ApkMetadata) {
    put(map, "package", json!(apk.package_name));
    put(map, "label", json!(apk.label));
    put(map, "version_name", json!(apk.version_name));
    put(map, "version_code", json!(apk.version_code));
    put(map, "min_sdk", json!(apk.min_sdk));
    put(map, "target_sdk", json!(apk.target_sdk));
    put(map, "application_class", json!(apk.app_class));
}

/// Inserts manifest inventory fields.
///
/// # Arguments
///
/// * `map` - Package object.
/// * `apk` - Extracted package metadata.
fn apk_inventory(map: &mut Map<String, Value>, apk: &ApkMetadata) {
    put(map, "permissions", json!(apk.permissions));
    put(map, "components", components(&apk.components));
    put(map, "meta_data", meta_data(&apk.meta_data));
    put(map, "dex", dex_value(apk));
    put(map, "native_abis", json!(apk.native_abis));
}

/// Inserts manifest security flags and signing findings.
///
/// # Arguments
///
/// * `map` - Package object.
/// * `apk` - Extracted package metadata.
fn apk_security(map: &mut Map<String, Value>, apk: &ApkMetadata) {
    put(map, "debuggable", json!(apk.debuggable));
    put(map, "allow_backup", json!(apk.allow_backup));
    put(map, "cleartext", json!(apk.cleartext));
    let signing = json!({
        "schemes": apk.signature_schemes,
        "certificate_sha256": apk.signer_cert_sha256,
    });
    put(map, "signing", signing);
}

/// Builds the component array.
///
/// # Arguments
///
/// * `items` - Declared components.
///
/// # Returns
///
/// The component array.
fn components(items: &[Component]) -> Value {
    Value::Array(items.iter().map(component_value).collect())
}

/// Builds one component object.
///
/// # Arguments
///
/// * `component` - Declared component.
///
/// # Returns
///
/// The component value.
fn component_value(component: &Component) -> Value {
    let exported = component.exported.map_or(Value::Null, Value::Bool);
    json!({
        "kind": component.kind,
        "name": component.name,
        "exported": exported,
    })
}

/// Builds the manifest meta-data array.
///
/// # Arguments
///
/// * `items` - Meta-data key and value pairs.
///
/// # Returns
///
/// The meta-data array.
fn meta_data(items: &[(String, String)]) -> Value {
    let entries = items.iter().map(|(name, value)| {
        json!({
            "name": name,
            "value": value,
        })
    });
    Value::Array(entries.collect())
}

/// Builds the DEX inventory object.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The DEX inventory value.
fn dex_value(apk: &ApkMetadata) -> Value {
    let files: Vec<Value> = apk.dexes.iter().map(dex_file).collect();
    json!({"count": apk.dex_count, "files": files})
}

/// Builds one DEX inventory object.
///
/// # Arguments
///
/// * `dex` - Parsed DEX metadata.
///
/// # Returns
///
/// The DEX file value.
fn dex_file(dex: &DexMetadata) -> Value {
    json!({
        "name": dex.name,
        "version": dex.version,
        "classes": dex.class_count,
        "method_ids": dex.method_count,
        "strings": dex.string_count,
    })
}

/// Inserts architecture, mitigation, import, and capability fields.
///
/// # Arguments
///
/// * `map` - Report object.
/// * `analysis` - Completed analysis.
fn structure(map: &mut Map<String, Value>, analysis: &Analysis) {
    let arch = analysis.binary.as_ref().map_or("unknown", |b| b.arch_name.as_str());
    put(map, "architecture", json!(arch));
    put(map, "mitigations", json!(mitigations(analysis)));
    put(map, "imports", json!(import_names(analysis)));
    put(map, "capabilities", json!(capabilities(analysis)));
}

/// Inserts rule, vulnerability, and crypto findings.
///
/// # Arguments
///
/// * `map` - Report object.
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
fn findings(map: &mut Map<String, Value>, analysis: &Analysis, bytes: &[u8]) {
    put(map, "rules", json!(rule_names(analysis, bytes)));
    put(map, "vulnerabilities", json!(vuln_cwes(analysis)));
    put(map, "crypto", json!(crypto_names(bytes)));
}

/// Lists enabled mitigation names.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The mitigation names.
fn mitigations(analysis: &Analysis) -> Vec<String> {
    analysis.binary.as_ref().map_or_else(Vec::new, |b| {
        b.protections.iter().filter(|p| p.enabled).map(|p| p.name.clone()).collect()
    })
}

/// Lists imported function names.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The import names.
fn import_names(analysis: &Analysis) -> Vec<String> {
    analysis.binary.as_ref().map_or_else(Vec::new, |b| {
        b.imports.iter().map(|i| i.name.clone()).collect()
    })
}

/// Lists import-based capability categories.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The capability categories.
fn capabilities(analysis: &Analysis) -> Vec<String> {
    analysis.capabilities.iter().map(|c| c.category.to_string()).collect()
}

/// Lists matched capability rule names.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The rule names.
fn rule_names(analysis: &Analysis, bytes: &[u8]) -> Vec<String> {
    rules::evaluate(analysis, bytes).iter().map(|m| m.name.clone()).collect()
}

/// Lists vulnerability CWE identifiers.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The CWE identifiers.
fn vuln_cwes(analysis: &Analysis) -> Vec<String> {
    vulns::audit(analysis).iter().map(|v| v.cwe.clone()).collect()
}

/// Lists detected cryptographic constant names.
///
/// # Arguments
///
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The constant names.
fn crypto_names(bytes: &[u8]) -> Vec<String> {
    crypto::detect(bytes).iter().map(|h| h.name.clone()).collect()
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// Verifies the report renders valid JSON with identity fields.
    #[test]
    fn test_report_has_name() {
        let analysis = rea_engine::analyze("blob.bin", b"plain data");
        let text = report(&analysis, b"plain data");
        assert!(text.contains("\"name\": \"blob.bin\""));
        assert!(text.contains("\"coverage\""));
    }

    /// Builds an Android package with one permission, component, and DEX file.
    ///
    /// # Returns
    ///
    /// The package metadata.
    fn apk_metadata() -> rea_engine::ApkMetadata {
        let mut apk = identity_metadata();
        apk.dex_count = 1;
        apk.dexes = vec![dex()];
        apk
    }

    /// Builds the identity portion of the package metadata.
    ///
    /// # Returns
    ///
    /// The package metadata.
    fn identity_metadata() -> rea_engine::ApkMetadata {
        rea_engine::ApkMetadata {
            package_name: "com.test".into(),
            permissions: vec!["android.permission.INTERNET".into()],
            components: vec![component()],
            signature_schemes: vec!["v2".into()],
            signer_cert_sha256: vec!["abc".into()],
            ..Default::default()
        }
    }

    /// Builds one exported activity.
    ///
    /// # Returns
    ///
    /// The component.
    fn component() -> rea_engine::ApkComponent {
        rea_engine::ApkComponent {
            kind: "activity".into(),
            name: "com.test.Main".into(),
            exported: Some(true),
        }
    }

    /// Builds one parsed DEX file.
    ///
    /// # Returns
    ///
    /// The DEX metadata.
    fn dex() -> rea_engine::DexMetadata {
        rea_engine::DexMetadata {
            name: "classes.dex".into(),
            class_count: 4,
            method_count: 9,
            string_count: 7,
            ..Default::default()
        }
    }

    /// Verifies Android package findings appear in the JSON report.
    #[test]
    fn test_report_apk_fields() {
        let mut analysis = rea_engine::analyze("app.apk", b"plain data");
        analysis.apk = Some(apk_metadata());
        let text = report(&analysis, b"plain data");
        assert!(text.contains("\"package\": \"com.test\""));
        assert!(text.contains("\"method_ids\": 9"));
        assert!(text.contains("\"schemes\""));
    }
}
