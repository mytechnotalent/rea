//! Android DEX Bytecode Forensics
//!
//! **File:** `dex.rs`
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

/// Magic prefix for Android DEX files: `dex\n`.
pub const DEX_MAGIC_PREFIX: [u8; 4] = [0x64, 0x65, 0x78, 0x0a];

/// Smallest accepted DEX header.
const HEADER_MIN: usize = 112;

/// Offset of the string identifier count.
const STRING_COUNT: usize = 0x38;

/// Offset of the string identifier table.
const STRING_TABLE: usize = 0x3C;

/// Offset of the type identifier table.
const TYPE_TABLE: usize = 0x44;

/// Offset of the method identifier count.
const METHOD_COUNT: usize = 0x58;

/// Offset of the class definition count.
const CLASS_COUNT: usize = 0x60;

/// Offset of the class definition table.
const CLASS_TABLE: usize = 0x64;

/// Stride of one class definition.
const CLASS_STRIDE: usize = 32;

/// Stride of one table identifier.
const ID_STRIDE: usize = 4;

/// Largest number of class names retained.
const MAX_CLASSES: u32 = 200;

/// Recovered Android DEX bytecode metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DexMetadata {
    /// Archive entry name, empty for a standalone header.
    pub name: String,
    /// DEX version string, e.g. "035" or "039".
    pub version: String,
    /// Total declared classes count.
    pub class_count: usize,
    /// Total method identifiers (references) count.
    pub method_count: usize,
    /// Total string identifiers count.
    pub string_count: usize,
    /// Recovered class names list.
    pub classes: Vec<String>,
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

/// Initializes DEX header counts from bytes.
///
/// # Arguments
///
/// * `bytes` - DEX file bytes.
///
/// # Returns
///
/// Basic initialized DEX metadata structure.
fn init_dex_meta(bytes: &[u8]) -> DexMetadata {
    let version = String::from_utf8_lossy(&bytes[4..7]).to_string();
    let string_count = usize::try_from(read_u32_le(bytes, STRING_COUNT).unwrap_or(0)).unwrap_or(0);
    let method_count = usize::try_from(read_u32_le(bytes, METHOD_COUNT).unwrap_or(0)).unwrap_or(0);
    let class_count = usize::try_from(read_u32_le(bytes, CLASS_COUNT).unwrap_or(0)).unwrap_or(0);
    let name = String::new();
    DexMetadata { name, version, class_count, method_count, string_count, classes: Vec::new() }
}

/// Parses DEX file header information.
///
/// # Arguments
///
/// * `bytes` - DEX file bytes.
///
/// # Returns
///
/// Extracted DEX metadata if header is valid.
#[must_use]
pub fn parse_dex_header(bytes: &[u8]) -> Option<DexMetadata> {
    if bytes.len() < HEADER_MIN || bytes[..4] != DEX_MAGIC_PREFIX {
        return None;
    }
    let mut dex = init_dex_meta(bytes);
    dex.classes = class_names(bytes);
    Some(dex)
}

/// Recovers declared class names from the class definition table.
///
/// # Arguments
///
/// * `bytes` - DEX file buffer.
///
/// # Returns
///
/// The recovered class names.
fn class_names(bytes: &[u8]) -> Vec<String> {
    let count = read_u32_le(bytes, CLASS_COUNT).unwrap_or(0).min(MAX_CLASSES);
    (0..count).filter_map(|i| class_name(bytes, i)).collect()
}

/// Resolves one class definition to its dotted class name.
///
/// # Arguments
///
/// * `bytes` - DEX file buffer.
/// * `index` - Class definition index.
///
/// # Returns
///
/// The class name, or `None` when an index is out of range.
fn class_name(bytes: &[u8], index: u32) -> Option<String> {
    let def_off = table_entry(read_offset(bytes, CLASS_TABLE)?, index, CLASS_STRIDE)?;
    let string_index = type_string_index(bytes, read_u32_le(bytes, def_off)?)?;
    let table = read_offset(bytes, STRING_TABLE)?;
    let data = read_u32_le(bytes, table_entry(table, string_index, ID_STRIDE)?)?;
    Some(dotted(&uleb_string(bytes, usize::try_from(data).ok()?)?))
}

/// Resolves the descriptor string index of one type identifier.
///
/// # Arguments
///
/// * `bytes` - DEX file buffer.
/// * `type_index` - Type identifier index.
///
/// # Returns
///
/// The string index, or `None` when out of range.
fn type_string_index(bytes: &[u8], type_index: u32) -> Option<u32> {
    let table = read_offset(bytes, TYPE_TABLE)?;
    read_u32_le(bytes, table_entry(table, type_index, ID_STRIDE)?)
}

/// Reads a little-endian table offset from the header.
///
/// # Arguments
///
/// * `bytes` - DEX file buffer.
/// * `at` - Header field offset.
///
/// # Returns
///
/// The table offset, or `None` when out of bounds.
fn read_offset(bytes: &[u8], at: usize) -> Option<usize> {
    usize::try_from(read_u32_le(bytes, at)?).ok()
}

/// Computes the offset of one table entry.
///
/// # Arguments
///
/// * `table` - Table offset.
/// * `index` - Entry index.
/// * `stride` - Entry width in bytes.
///
/// # Returns
///
/// The entry offset, or `None` when the index is too large.
fn table_entry(table: usize, index: u32, stride: usize) -> Option<usize> {
    table.checked_add(usize::try_from(index).ok()?.checked_mul(stride)?)
}

/// Decodes a length-prefixed DEX string item.
///
/// # Arguments
///
/// * `bytes` - DEX file buffer.
/// * `offset` - Offset of the string item.
///
/// # Returns
///
/// The decoded string, or `None` when truncated.
fn uleb_string(bytes: &[u8], offset: usize) -> Option<String> {
    let mut pos = offset;
    while *bytes.get(pos)? & 0x80 != 0 {
        pos += 1;
    }
    let start = pos + 1;
    let len = bytes.get(start..)?.iter().position(|b| *b == 0)?;
    Some(String::from_utf8_lossy(&bytes[start..start + len]).to_string())
}

/// Converts a JVM type descriptor into a dotted class name.
///
/// # Arguments
///
/// * `descriptor` - Type descriptor, such as `Lcom/example/Foo;`.
///
/// # Returns
///
/// The dotted class name.
fn dotted(descriptor: &str) -> String {
    let trimmed = descriptor.trim_start_matches('L').trim_end_matches(';');
    trimmed.replace('/', ".")
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// Declared class descriptor used by the synthetic image.
    const DESCRIPTOR: &[u8] = b"Lcom/example/Foo;";

    /// Size of the synthetic image before the string item.
    const DATA_OFFSET: usize = 152;

    /// Header fields of the synthetic image.
    const FIELDS: [(usize, u32); 10] = [
        (STRING_COUNT, 1),
        (STRING_TABLE, 112),
        (0x40, 1),
        (TYPE_TABLE, 116),
        (METHOD_COUNT, 11),
        (CLASS_COUNT, 1),
        (CLASS_TABLE, 120),
        (112, 152),
        (116, 0),
        (120, 0),
    ];

    /// Writes a little-endian word.
    ///
    /// # Arguments
    ///
    /// * `data` - Image buffer.
    /// * `at` - Offset of the word.
    /// * `value` - Value to write.
    fn set(data: &mut [u8], at: usize, value: u32) {
        data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// Builds a DEX image with one class definition.
    ///
    /// # Returns
    ///
    /// The image bytes.
    fn sample_dex() -> Vec<u8> {
        let mut data = image();
        data.push(u8::try_from(DESCRIPTOR.len()).unwrap());
        data.extend_from_slice(DESCRIPTOR);
        data.push(0);
        data
    }

    /// Builds the table region of the synthetic image.
    ///
    /// # Returns
    ///
    /// The image bytes up to the string item.
    fn image() -> Vec<u8> {
        let mut data = vec![0u8; DATA_OFFSET];
        data[..4].copy_from_slice(&DEX_MAGIC_PREFIX);
        data[4..7].copy_from_slice(b"035");
        for (at, value) in FIELDS {
            set(&mut data, at, value);
        }
        data
    }

    /// Constructs mock DEX header bytes.
    ///
    /// # Returns
    ///
    /// The header bytes.
    fn make_test_dex() -> Vec<u8> {
        let mut data = vec![0u8; HEADER_MIN];
        data[..4].copy_from_slice(&DEX_MAGIC_PREFIX);
        data[4..7].copy_from_slice(b"035");
        set(&mut data, STRING_COUNT, 250);
        set(&mut data, METHOD_COUNT, 120);
        set(&mut data, CLASS_COUNT, 45);
        data
    }

    /// Verifies DEX header parsing.
    #[test]
    fn test_dex_header_parsing() {
        let dex = parse_dex_header(&make_test_dex()).expect("valid dex");
        assert_eq!(dex.version, "035");
        assert_eq!(dex.string_count, 250);
        assert_eq!(dex.method_count, 120);
        assert_eq!(dex.class_count, 45);
    }

    /// Verifies class definition table decoding.
    #[test]
    fn test_dex_class_table() {
        let dex = parse_dex_header(&sample_dex()).expect("valid dex");
        assert_eq!(dex.classes, vec!["com.example.Foo"]);
    }

    /// Verifies that truncated input is rejected.
    #[test]
    fn test_dex_rejects_truncated_header() {
        assert!(parse_dex_header(b"dex\n035").is_none());
    }
}
