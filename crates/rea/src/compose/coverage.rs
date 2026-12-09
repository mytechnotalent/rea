//! Coverage and Limitations
//!
//! **File:** `coverage.rs`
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
    regions::{self, RegionKind},
    Analysis,
};

// Import dependencies from rea_report
use rea_report::Section;

// Import crate::compose::text
use crate::compose::text;

/// Note appended to the coverage section describing the evidence bundle.
const BUNDLE_NOTE: &str = "An audit-grade evidence bundle (`re-<name>.evidence.json`) lists every \
finding with a stable content-addressed ID and can be checked offline with `rea verify`.";

/// Limitation recorded for Android targets.
const DALVIK_NOTE: &str = "Dalvik bytecode is inventoried (classes, method IDs, strings) but not \
disassembled or decompiled";

/// Builds the coverage and limitations section.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The section.
pub fn sections(analysis: &Analysis, bytes: &[u8]) -> Vec<Section> {
    let note = coverage_note(analysis, bytes);
    vec![Section::new("Coverage & Limitations").with(text::paragraph(&note))]
}

/// Composes the coverage and limitations note.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The note text.
fn coverage_note(analysis: &Analysis, bytes: &[u8]) -> String {
    let mut items = Vec::new();
    push_truncation(&mut items, analysis);
    push_encrypted(&mut items, analysis, bytes);
    push_header(&mut items, analysis);
    push_android(&mut items, analysis);
    format!("{} {} {BUNDLE_NOTE}", analyzed(analysis), summarize(&items))
}

/// Describes what was analyzed.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The coverage summary.
fn analyzed(analysis: &Analysis) -> String {
    match &analysis.apk {
        Some(apk) => android_analyzed(analysis, apk),
        None => native_analyzed(analysis),
    }
}

/// Describes native coverage.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The coverage summary.
fn native_analyzed(analysis: &Analysis) -> String {
    let functions = analysis.disassembly.as_ref().map_or(0, |d| d.functions.len());
    let instructions = analysis.disassembly.as_ref().map_or(0, |d| d.instructions);
    let prologue = coverage_prologue(analysis);
    format!(
        "{prologue} {functions} functions and {instructions} instructions recovered across {} strings.",
        analysis.strings.len()
    )
}

/// Describes Android coverage.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The coverage summary.
fn android_analyzed(analysis: &Analysis, apk: &ApkMetadata) -> String {
    let recovered = android_recovered(apk);
    let prologue = coverage_prologue(analysis);
    format!(
        "{prologue} {recovered} across {} strings.",
        analysis.strings.len()
    )
}

/// Formats the coverage sentence prefix.
///
/// # Arguments
///
/// * `analysis` - Completed analysis.
///
/// # Returns
///
/// The name and format prefix.
fn coverage_prologue(analysis: &Analysis) -> String {
    let name = &analysis.name;
    let format = analysis.format.label();
    format!("Coverage: {name} parsed as {format};")
}

/// Summarizes the Android inventory coverage.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The DEX file and class totals.
fn android_recovered(apk: &ApkMetadata) -> String {
    let (classes, methods) = android_totals(apk);
    let dex = text::counted(apk.dex_count, "DEX file");
    format!("{dex} inventoried ({classes} classes, {methods} method IDs)")
}

/// Sums declared classes and method identifiers across DEX files.
///
/// # Arguments
///
/// * `apk` - Extracted package metadata.
///
/// # Returns
///
/// The grouped class and method identifier totals.
fn android_totals(apk: &ApkMetadata) -> (String, String) {
    let classes: usize = apk.dexes.iter().map(|d| d.class_count).sum();
    let methods: usize = apk.dexes.iter().map(|d| d.method_count).sum();
    let totals = (text::to_u64(classes), text::to_u64(methods));
    (text::grouped(totals.0), text::grouped(totals.1))
}

/// Records a partial-disassembly limitation.
///
/// # Arguments
///
/// * `items` - Accumulated limitations.
/// * `analysis` - Completed analysis.
fn push_truncation(items: &mut Vec<String>, analysis: &Analysis) {
    if analysis.disassembly.as_ref().is_some_and(|d| d.truncated) {
        items
            .push("disassembly stopped at a resource cap, so code coverage is partial".to_string());
    }
}

/// Records an encrypted-region limitation.
///
/// # Arguments
///
/// * `items` - Accumulated limitations.
/// * `analysis` - Completed analysis.
/// * `bytes` - Raw target bytes.
fn push_encrypted(items: &mut Vec<String>, analysis: &Analysis, bytes: &[u8]) {
    if analysis.apk.is_none() {
        items.extend(encrypted_note(encrypted_span(bytes)));
    }
}

/// Formats the encrypted-region limitation.
///
/// # Arguments
///
/// * `size` - Encrypted or compressed byte count.
///
/// # Returns
///
/// The limitation, or `None` when no opaque bytes exist.
fn encrypted_note(size: usize) -> Option<String> {
    (size > 0).then(|| {
        format!("{size} bytes of high-entropy (encrypted or compressed) regions were not decrypted")
    })
}

/// Records a missing-header limitation.
///
/// # Arguments
///
/// * `items` - Accumulated limitations.
/// * `analysis` - Completed analysis.
fn push_header(items: &mut Vec<String>, analysis: &Analysis) {
    if analysis.binary.is_none() && analysis.apk.is_none() {
        items.push(
            "no executable header was parsed, so imports and mitigations are unavailable"
                .to_string(),
        );
    }
}

/// Records the Android bytecode limitation.
///
/// # Arguments
///
/// * `items` - Accumulated limitations.
/// * `analysis` - Completed analysis.
fn push_android(items: &mut Vec<String>, analysis: &Analysis) {
    if analysis.apk.is_some() {
        items.push(DALVIK_NOTE.to_string());
    }
}

/// Summarizes the collected limitations.
///
/// # Arguments
///
/// * `items` - Accumulated limitations.
///
/// # Returns
///
/// The limitation summary.
fn summarize(items: &[String]) -> String {
    if items.is_empty() {
        return "Limitations: none detected; findings are complete for the surfaces above."
            .to_string();
    }
    format!("Limitations: {}.", items.join("; "))
}

/// Sums the sizes of encrypted and compressed regions.
///
/// # Arguments
///
/// * `bytes` - Raw target bytes.
///
/// # Returns
///
/// The total size in bytes.
fn encrypted_span(bytes: &[u8]) -> usize {
    let opaque = |kind: RegionKind| matches!(kind, RegionKind::Encrypted | RegionKind::Compressed);
    regions::segment(bytes).iter().filter(|r| opaque(r.kind)).map(|r| r.size).sum()
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// Verifies that plain data yields a coverage section.
    #[test]
    fn test_coverage_section_renders() {
        let analysis = rea_engine::analyze("blob.bin", b"plain data");
        assert_eq!(sections(&analysis, b"plain data").len(), 1);
    }

    /// Verifies that Android coverage names the Dalvik limitation.
    #[test]
    fn test_coverage_android_limitation() {
        let analysis = android_analysis();
        let note = coverage_note(&analysis, b"plain data");
        assert!(note.contains("Dalvik bytecode"));
        assert!(!note.contains("high-entropy"));
    }

    /// Builds an analysis carrying Android package metadata.
    ///
    /// # Returns
    ///
    /// The analysis.
    fn android_analysis() -> Analysis {
        let dex = rea_engine::DexMetadata { class_count: 4, method_count: 9, ..Default::default() };
        let apk = rea_engine::ApkMetadata { dex_count: 1, dexes: vec![dex], ..Default::default() };
        let mut analysis = rea_engine::analyze("app.apk", b"plain data");
        analysis.apk = Some(apk);
        analysis
    }
}
