//! ZIP Central Directory Access
//!
//! **File:** `zip.rs`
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

/// Zip local file header signature.
pub const LOCAL_MAGIC: &[u8; 4] = b"PK\x03\x04";

/// Zip central directory entry signature.
pub const CENTRAL_MAGIC: &[u8; 4] = b"PK\x01\x02";

/// Zip end-of-central-directory signature.
pub const EOCD_MAGIC: &[u8; 4] = b"PK\x05\x06";

/// Compression method code for stored entries.
const METHOD_STORED: u16 = 0;

/// Compression method code for deflate entries.
const METHOD_DEFLATE: u16 = 8;

/// Largest single entry expanded in memory.
const MAX_ENTRY: usize = 64 << 20;

/// A parsed zip central directory entry.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ZipEntry {
    /// Entry path.
    pub name: String,
    /// Compression method.
    pub method: u16,
    /// CRC-32 of the uncompressed data.
    pub crc: u32,
    /// Compressed size in bytes.
    pub comp_size: u32,
    /// Uncompressed size in bytes.
    pub uncomp_size: u32,
    /// Offset of the local file header.
    pub local_offset: u32,
}

/// Reports whether a buffer is a zip archive.
///
/// # Arguments
///
/// * `bytes` - Start of the target file.
///
/// # Returns
///
/// `true` when the local header magic matches.
#[must_use]
pub fn is_zip(bytes: &[u8]) -> bool {
    bytes.starts_with(LOCAL_MAGIC)
}

/// Reads a little-endian 16-bit word.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `offset` - Offset of the word.
///
/// # Returns
///
/// The word, or `None` when out of bounds.
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let b = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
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

/// Locates the end-of-central-directory record.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
///
/// # Returns
///
/// The record offset, or `None`.
fn find_eocd(bytes: &[u8]) -> Option<usize> {
    let start = bytes.len().saturating_sub(65_557);
    let tail = bytes.get(start..)?;
    Some(start + tail.windows(4).rposition(|w| w == EOCD_MAGIC)?)
}

/// Reads the name of a directory entry.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `pos` - Name offset.
/// * `len` - Name length.
///
/// # Returns
///
/// The decoded name.
fn entry_name(bytes: &[u8], pos: usize, len: usize) -> String {
    let raw = bytes.get(pos..pos + len).unwrap_or_default();
    String::from_utf8_lossy(raw).to_string()
}

/// Builds a directory entry from its central header.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `pos` - Central header offset.
/// * `name_len` - Name length.
///
/// # Returns
///
/// The parsed entry.
fn build_entry(bytes: &[u8], pos: usize, name_len: usize) -> ZipEntry {
    ZipEntry {
        name: entry_name(bytes, pos + 46, name_len),
        method: read_u16_le(bytes, pos + 10).unwrap_or(0),
        crc: read_u32_le(bytes, pos + 16).unwrap_or(0),
        comp_size: read_u32_le(bytes, pos + 20).unwrap_or(0),
        uncomp_size: read_u32_le(bytes, pos + 24).unwrap_or(0),
        local_offset: read_u32_le(bytes, pos + 42).unwrap_or(0),
    }
}

/// Reads one central directory entry.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `pos` - Entry offset.
///
/// # Returns
///
/// The entry and the next offset, or `None`.
fn read_entry(bytes: &[u8], pos: usize) -> Option<(ZipEntry, usize)> {
    if bytes.get(pos..pos + 4)? != CENTRAL_MAGIC {
        return None;
    }
    let name_len = usize::from(read_u16_le(bytes, pos + 28).unwrap_or(0));
    let extra_len = usize::from(read_u16_le(bytes, pos + 30).unwrap_or(0));
    let comment_len = usize::from(read_u16_le(bytes, pos + 32).unwrap_or(0));
    let entry = build_entry(bytes, pos, name_len);
    Some((entry, pos + 46 + name_len + extra_len + comment_len))
}

/// Collects central directory entries.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `start` - Central directory offset.
/// * `count` - Declared entry count.
///
/// # Returns
///
/// Every parsed entry.
fn collect_entries(bytes: &[u8], start: usize, count: usize) -> Vec<ZipEntry> {
    let mut entries = Vec::new();
    let mut pos = start;
    while entries.len() < count && step_entry(bytes, &mut pos, &mut entries) {}
    entries
}

/// Reads and stores one directory entry at a cursor.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `pos` - Cursor advanced past the entry.
/// * `entries` - Accumulated entries.
///
/// # Returns
///
/// `true` when an entry was read.
fn step_entry(bytes: &[u8], pos: &mut usize, entries: &mut Vec<ZipEntry>) -> bool {
    if let Some((entry, next)) = read_entry(bytes, *pos) {
        entries.push(entry);
        *pos = next;
        return true;
    }
    false
}

/// Parses the central directory of a zip archive.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
///
/// # Returns
///
/// Every entry in the archive, or an empty list.
#[must_use]
pub fn parse_central(bytes: &[u8]) -> Vec<ZipEntry> {
    let Some(eocd) = find_eocd(bytes) else {
        return Vec::new();
    };
    let count = usize::from(read_u16_le(bytes, eocd + 10).unwrap_or(0));
    let start = usize::try_from(read_u32_le(bytes, eocd + 16).unwrap_or(0)).unwrap_or(0);
    collect_entries(bytes, start, count)
}

/// Locates the central directory start.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
///
/// # Returns
///
/// The central directory offset, or `None` when the end record is absent.
#[must_use]
pub fn central_directory(bytes: &[u8]) -> Option<usize> {
    let eocd = find_eocd(bytes)?;
    usize::try_from(read_u32_le(bytes, eocd + 16)?).ok()
}

/// Finds one entry by exact path.
///
/// # Arguments
///
/// * `entries` - Archive entries.
/// * `name` - Entry path.
///
/// # Returns
///
/// The entry, or `None`.
#[must_use]
pub fn find_entry<'a>(entries: &'a [ZipEntry], name: &str) -> Option<&'a ZipEntry> {
    entries.iter().find(|e| e.name == name)
}

/// Resolves the offset of an entry's payload.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `entry` - Directory entry.
///
/// # Returns
///
/// The payload offset, or `None`.
fn data_offset(bytes: &[u8], entry: &ZipEntry) -> Option<usize> {
    let local = usize::try_from(entry.local_offset).ok()?;
    if bytes.get(local..local + 4)? != LOCAL_MAGIC {
        return None;
    }
    let name_len = usize::from(read_u16_le(bytes, local + 26)?);
    let extra_len = usize::from(read_u16_le(bytes, local + 28)?);
    local.checked_add(30)?.checked_add(name_len)?.checked_add(extra_len)
}

/// Expands a raw entry payload according to its method.
///
/// # Arguments
///
/// * `method` - Compression method code.
/// * `raw` - Compressed payload.
/// * `expected` - Declared uncompressed size.
///
/// # Returns
///
/// The expanded payload, or `None`.
fn unpack(method: u16, raw: &[u8], expected: usize) -> Option<Vec<u8>> {
    if expected > MAX_ENTRY {
        return None;
    }
    match method {
        METHOD_STORED => Some(raw.to_vec()),
        METHOD_DEFLATE => miniz_oxide::inflate::decompress_to_vec(raw).ok(),
        _ => None,
    }
}

/// Extracts the uncompressed payload of one entry.
///
/// # Arguments
///
/// * `bytes` - Whole target file.
/// * `entry` - Directory entry.
///
/// # Returns
///
/// The payload, or `None` when stored, encrypted, or out of bounds.
#[must_use]
pub fn entry_data(bytes: &[u8], entry: &ZipEntry) -> Option<Vec<u8>> {
    let start = data_offset(bytes, entry)?;
    let end = start.checked_add(usize::try_from(entry.comp_size).ok()?)?;
    let raw = bytes.get(start..end)?;
    unpack(entry.method, raw, usize::try_from(entry.uncomp_size).ok()?)
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// Encoded name shared by the test archive helpers.
    const NAME: &str = "AndroidManifest.xml";

    /// Encoded payload shared by the test archive helpers.
    const DATA: &[u8] = b"axml-bytes";

    /// Builds a stored local file header with its payload.
    ///
    /// # Returns
    ///
    /// The local header and payload bytes.
    fn local() -> Vec<u8> {
        let mut out = local_header();
        out.extend_from_slice(DATA);
        out
    }

    /// Builds the stored local file header without its payload.
    ///
    /// # Returns
    ///
    /// The local header bytes.
    fn local_header() -> Vec<u8> {
        let size = u32::try_from(DATA.len()).unwrap();
        let mut out = vec![0u8; 30];
        out[..4].copy_from_slice(LOCAL_MAGIC);
        out[18..22].copy_from_slice(&size.to_le_bytes());
        out[22..26].copy_from_slice(&size.to_le_bytes());
        out[26..28].copy_from_slice(&u16::try_from(NAME.len()).unwrap().to_le_bytes());
        out.extend_from_slice(NAME.as_bytes());
        out
    }

    /// Builds a central directory entry pointing at offset zero.
    ///
    /// # Arguments
    ///
    /// * `offset` - Local header offset.
    ///
    /// # Returns
    ///
    /// The central header bytes.
    fn central(offset: u32) -> Vec<u8> {
        let mut out = vec![0u8; 46];
        out[..4].copy_from_slice(CENTRAL_MAGIC);
        out[20..24].copy_from_slice(&u32::try_from(DATA.len()).unwrap().to_le_bytes());
        out[24..28].copy_from_slice(&u32::try_from(DATA.len()).unwrap().to_le_bytes());
        out[28..30].copy_from_slice(&u16::try_from(NAME.len()).unwrap().to_le_bytes());
        out[42..46].copy_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(NAME.as_bytes());
        out
    }

    /// Wraps a central directory in an end record.
    ///
    /// # Arguments
    ///
    /// * `body` - Local header bytes.
    /// * `central_dir` - Central directory bytes.
    ///
    /// # Returns
    ///
    /// The complete archive bytes.
    fn archive(body: &[u8], central_dir: &[u8]) -> Vec<u8> {
        let mut out = body.to_vec();
        let start = u32::try_from(out.len()).unwrap();
        let width = u32::try_from(central_dir.len()).unwrap();
        out.extend_from_slice(central_dir);
        out.extend(end_record(start, width));
        out
    }

    /// Builds a single-entry end-of-central-directory record.
    ///
    /// # Arguments
    ///
    /// * `start` - Central directory offset.
    /// * `width` - Central directory size.
    ///
    /// # Returns
    ///
    /// The encoded record.
    fn end_record(start: u32, width: u32) -> Vec<u8> {
        let mut out = EOCD_MAGIC.to_vec();
        out.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 0]);
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out
    }

    /// Builds a single-entry archive holding the shared payload.
    ///
    /// # Returns
    ///
    /// The archive bytes.
    fn sample() -> Vec<u8> {
        archive(&local(), &central(0))
    }

    /// Verifies central directory parsing.
    #[test]
    fn test_zip_reads_central_directory() {
        let entries = parse_central(&sample());
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, NAME);
        assert_eq!(entries[0].method, METHOD_STORED);
    }

    /// Verifies that a stored payload is returned verbatim.
    #[test]
    fn test_zip_reads_stored_payload() {
        let bytes = sample();
        let entry = &parse_central(&bytes)[0];
        assert_eq!(entry_data(&bytes, entry).as_deref(), Some(DATA));
    }

    /// Verifies entry lookup by path.
    #[test]
    fn test_zip_finds_entry_by_name() {
        let entries = parse_central(&sample());
        assert!(find_entry(&entries, NAME).is_some());
        assert!(find_entry(&entries, "classes.dex").is_none());
    }

    /// Verifies that non-archives yield no entries.
    #[test]
    fn test_zip_rejects_plain_data() {
        assert!(!is_zip(b"hello"));
        assert_eq!(parse_central(b"hello").len(), 0);
    }

    /// Verifies central directory offset recovery.
    #[test]
    fn test_zip_central_directory_offset() {
        let archive = sample();
        assert!(central_directory(&archive).is_some());
        assert!(central_directory(b"hello").is_none());
    }
}
