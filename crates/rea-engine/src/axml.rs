//! Android Binary XML Manifest Parsing
//!
//! **File:** `axml.rs`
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

/// Root binary XML chunk type.
const ROOT_TYPE: u16 = 0x0003;

/// String pool chunk type.
const POOL_CHUNK: u16 = 0x0001;

/// Start element chunk type.
const ELEMENT_START: u16 = 0x0102;

/// End element chunk type.
const ELEMENT_END: u16 = 0x0103;

/// Size of a binary XML node header.
const NODE_HEADER: usize = 16;

/// String pool flag marking UTF-8 encoded strings.
const UTF8_FLAG: u32 = 0x0100;

/// Typed value type for strings.
const TYPE_STRING: u8 = 0x03;

/// Typed value type for integers.
const TYPE_INT: u8 = 0x10;

/// Typed value type for booleans.
const TYPE_BOOL: u8 = 0x12;

/// Largest number of string pool entries materialized.
const MAX_STRINGS: usize = 1 << 16;

/// Largest number of attributes read from one element.
const MAX_ATTRIBUTES: usize = 256;

/// Encoded size of one attribute record.
const ATTRIBUTE_SIZE: usize = 20;

/// Largest accepted length of one decoded string, in bytes or code units.
const MAX_STRING: usize = 1 << 20;

/// Element name carrying manifest meta-data.
const META_ELEMENT: &str = "meta-data";

/// Largest number of permissions retained.
const MAX_PERMISSIONS: usize = 400;

/// Largest number of components retained.
const MAX_COMPONENTS: usize = 400;

/// Largest number of meta-data pairs retained.
const MAX_META: usize = 120;

/// Component element names.
const COMPONENTS: [&str; 5] = [
    "activity",
    "activity-alias",
    "service",
    "receiver",
    "provider",
];

/// One declared application component.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Component {
    /// Element kind: `activity`, `service`, `receiver`, or `provider`.
    pub kind: String,
    /// Fully qualified class name.
    pub name: String,
    /// Declared `android:exported` value, when present.
    pub exported: Option<bool>,
}

/// Manifest findings recovered from Android binary XML.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Manifest {
    /// Application package name.
    pub package_name: String,
    /// `versionName` attribute.
    pub version_name: String,
    /// `versionCode` attribute.
    pub version_code: String,
    /// Minimum supported API level.
    pub min_sdk: String,
    /// Target API level.
    pub target_sdk: String,
    /// Requested permissions.
    pub permissions: Vec<String>,
    /// Declared activities, services, receivers, and providers.
    pub components: Vec<Component>,
    /// Application class name.
    pub app_class: String,
    /// Application label.
    pub label: String,
    /// Meta-data keys and values.
    pub meta_data: Vec<(String, String)>,
    /// Whether the application is debuggable.
    pub debuggable: bool,
    /// Whether application backup is allowed.
    pub allow_backup: bool,
    /// Whether cleartext network traffic is permitted.
    pub cleartext: bool,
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

/// Decodes one length prefix of a string pool entry.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `at` - Offset of the prefix.
///
/// # Returns
///
/// The length and the offset after the prefix.
fn var_len(bytes: &[u8], at: usize) -> Option<(usize, usize)> {
    let first = *bytes.get(at)?;
    if first & 0x80 == 0 {
        return Some((usize::from(first), at + 1));
    }
    let second = *bytes.get(at + 1)?;
    let len = (usize::from(first & 0x7F) << 8) | usize::from(second);
    Some((len, at + 2))
}

/// Decodes a UTF-8 string pool entry.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `at` - Offset of the entry.
///
/// # Returns
///
/// The decoded string, or `None`.
fn utf8_string(bytes: &[u8], at: usize) -> Option<String> {
    let (_, pos) = var_len(bytes, at)?;
    let (len, start) = var_len(bytes, pos)?;
    if len > MAX_STRING {
        return None;
    }
    let end = start.checked_add(len)?;
    Some(String::from_utf8_lossy(bytes.get(start..end)?).to_string())
}

/// Decodes a UTF-16 string pool entry.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `at` - Offset of the entry.
///
/// # Returns
///
/// The decoded string, or `None`.
fn utf16_string(bytes: &[u8], at: usize) -> Option<String> {
    let (len, start) = utf16_len(bytes, at)?;
    if len > MAX_STRING {
        return None;
    }
    let raw = bytes.get(start..start.checked_add(len.checked_mul(2)?)?)?;
    let units: Vec<u16> =
        raw.windows(2).step_by(2).map(|w| u16::from_le_bytes([w[0], w[1]])).collect();
    Some(String::from_utf16_lossy(&units))
}

/// Decodes the length prefix of a UTF-16 string pool entry.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `at` - Offset of the prefix.
///
/// # Returns
///
/// The character count and the offset after the prefix.
fn utf16_len(bytes: &[u8], at: usize) -> Option<(usize, usize)> {
    let first = usize::from(read_u16_le(bytes, at)?);
    if first & 0x8000 == 0 {
        return Some((first, at + 2));
    }
    let low = usize::from(read_u16_le(bytes, at + 2)?);
    Some((((first & 0x7FFF) << 16) | low, at + 4))
}

/// Decodes one string pool entry.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `off` - String pool chunk offset.
/// * `header` - String pool header size.
/// * `data` - Offset of the string data region.
/// * `index` - String index.
/// * `utf8` - Whether entries are UTF-8 encoded.
///
/// # Returns
///
/// The decoded string, or `None`.
fn pool_string(
    bytes: &[u8],
    off: usize,
    header: usize,
    data: usize,
    index: usize,
    utf8: bool,
) -> Option<String> {
    let entry = off.checked_add(header)?.checked_add(index.checked_mul(4)?)?;
    let relative = usize::try_from(read_u32_le(bytes, entry)?).ok()?;
    let at = off.checked_add(data)?.checked_add(relative)?;
    if utf8 {
        utf8_string(bytes, at)
    } else {
        utf16_string(bytes, at)
    }
}

/// Decoded header fields of a string pool chunk.
struct PoolLayout {
    /// Declared chunk size.
    size: usize,
    /// Header size in bytes.
    header: usize,
    /// Declared string count.
    count: usize,
    /// Offset of the string data region.
    data: usize,
    /// Whether entries are UTF-8 encoded.
    utf8: bool,
}

/// Decodes a string pool chunk.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `off` - Chunk offset.
///
/// # Returns
///
/// The decoded strings and the chunk size.
fn read_pool(bytes: &[u8], off: usize) -> Option<(Vec<String>, usize)> {
    let layout = pool_layout(bytes, off)?;
    let strings = (0..layout.count)
        .map(|i| pool_string(bytes, off, layout.header, layout.data, i, layout.utf8))
        .collect::<Option<Vec<String>>>()?;
    Some((strings, layout.size))
}

/// Validates the header fields of a string pool chunk.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `off` - Chunk offset.
///
/// # Returns
///
/// The decoded layout, or `None` when a field is out of range.
fn pool_layout(bytes: &[u8], off: usize) -> Option<PoolLayout> {
    let size = usize::try_from(read_u32_le(bytes, off + 4)?).ok()?;
    let header = usize::from(read_u16_le(bytes, off + 2)?);
    let count = usize::try_from(read_u32_le(bytes, off + 8)?).ok()?;
    let data = usize::try_from(read_u32_le(bytes, off + 20)?).ok()?;
    let utf8 = read_u32_le(bytes, off + 16)? & UTF8_FLAG != 0;
    let valid = off.checked_add(size)? <= bytes.len() && header >= 28 && data <= size;
    (valid && count <= MAX_STRINGS).then_some(PoolLayout { size, header, count, data, utf8 })
}

/// Reads the type and size of a chunk.
///
/// # Arguments
///
/// * `bytes` - Source buffer.
/// * `off` - Chunk offset.
///
/// # Returns
///
/// The chunk type and declared size, or `None`.
fn chunk_head(bytes: &[u8], off: usize) -> Option<(u16, usize)> {
    let kind = read_u16_le(bytes, off)?;
    let size = usize::try_from(read_u32_le(bytes, off + 4)?).ok()?;
    (size >= 8).then_some((kind, size))
}

/// Locates the manifest string pool.
///
/// # Arguments
///
/// * `bytes` - Manifest buffer.
///
/// # Returns
///
/// The decoded strings and the offset after the pool chunk.
fn find_pool(bytes: &[u8]) -> Option<(Vec<String>, usize)> {
    let mut off = usize::from(read_u16_le(bytes, 2)?);
    let (strings, width) = find_pool_chunk(bytes, &mut off)?;
    Some((strings, off.checked_add(width)?))
}

/// Scans chunks until the string pool is found.
///
/// # Arguments
///
/// * `bytes` - Manifest buffer.
/// * `off` - Cursor over the chunks.
///
/// # Returns
///
/// The decoded strings and the pool chunk size.
fn find_pool_chunk(bytes: &[u8], off: &mut usize) -> Option<(Vec<String>, usize)> {
    while *off <= bytes.len().saturating_sub(8) {
        let (kind, size) = chunk_head(bytes, *off)?;
        if kind == POOL_CHUNK {
            return read_pool(bytes, *off);
        }
        *off = off.checked_add(size)?;
    }
    None
}

/// Parses an Android binary XML manifest.
///
/// # Arguments
///
/// * `bytes` - Manifest bytes.
///
/// # Returns
///
/// The recovered manifest, or `None` when the header is not binary XML.
#[must_use]
pub fn parse(bytes: &[u8]) -> Option<Manifest> {
    Reader::new(bytes)?.run()
}

/// Streaming binary XML reader.
struct Reader<'a> {
    /// Manifest buffer.
    bytes: &'a [u8],
    /// Decoded string pool.
    strings: Vec<String>,
    /// Accumulated findings.
    out: Manifest,
    /// Open element names.
    stack: Vec<String>,
    /// Index of the open meta-data pair.
    meta: Option<usize>,
    /// Offset of the next chunk.
    next: usize,
}

impl<'a> Reader<'a> {
    /// Builds a reader positioned after the string pool.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Manifest buffer.
    ///
    /// # Returns
    ///
    /// The reader, or `None` when the header is not binary XML.
    fn new(bytes: &'a [u8]) -> Option<Self> {
        if read_u16_le(bytes, 0)? != ROOT_TYPE {
            return None;
        }
        let (strings, next) = find_pool(bytes)?;
        let out = Manifest::default();
        Some(Self { bytes, strings, out, stack: Vec::new(), meta: None, next })
    }

    /// Walks every chunk and returns the findings.
    ///
    /// # Returns
    ///
    /// The recovered manifest, or `None` on a malformed chunk.
    fn run(mut self) -> Option<Manifest> {
        while self.next.saturating_add(8) <= self.bytes.len() {
            self.next = self.chunk(self.next)?;
        }
        Some(self.out)
    }

    /// Processes one chunk and returns the next offset.
    ///
    /// # Arguments
    ///
    /// * `off` - Chunk offset.
    ///
    /// # Returns
    ///
    /// The next chunk offset, or `None`.
    fn chunk(&mut self, off: usize) -> Option<usize> {
        let (kind, size) = chunk_head(self.bytes, off)?;
        self.dispatch(kind, off)?;
        off.checked_add(size)
    }

    /// Routes a chunk to its handler.
    ///
    /// # Arguments
    ///
    /// * `kind` - Chunk type.
    /// * `off` - Chunk offset.
    ///
    /// # Returns
    ///
    /// `None` when an element chunk is malformed.
    fn dispatch(&mut self, kind: u16, off: usize) -> Option<()> {
        match kind {
            ELEMENT_START => self.start(off),
            ELEMENT_END => {
                self.end();
                Some(())
            }
            _ => Some(()),
        }
    }

    /// Handles a start element chunk.
    ///
    /// # Arguments
    ///
    /// * `off` - Chunk offset.
    ///
    /// # Returns
    ///
    /// `None` when an attribute chunk is malformed.
    fn start(&mut self, off: usize) -> Option<()> {
        let name = self.string_from(read_u32_le(self.bytes, off + 20)?);
        self.stack.push(name);
        self.attributes(off)
    }

    /// Handles an end element chunk.
    fn end(&mut self) {
        let closed = self.stack.pop();
        if closed.as_deref() == Some(META_ELEMENT) {
            self.meta = None;
        }
    }

    /// Walks the attributes of the open element.
    ///
    /// # Arguments
    ///
    /// * `off` - Element chunk offset.
    ///
    /// # Returns
    ///
    /// `None` when an attribute is malformed.
    fn attributes(&mut self, off: usize) -> Option<()> {
        let start = usize::from(read_u16_le(self.bytes, off + 24)?);
        let width = usize::from(read_u16_le(self.bytes, off + 26)?);
        let count = usize::from(read_u16_le(self.bytes, off + 28)?);
        let base = Self::attribute_base(off, start, width, count)?;
        for index in 0..count {
            self.attribute(base.checked_add(index.checked_mul(width)?)?)?;
        }
        Some(())
    }

    /// Validates the attribute layout and resolves the first attribute offset.
    ///
    /// # Arguments
    ///
    /// * `off` - Element chunk offset.
    /// * `start` - Declared attribute start.
    /// * `width` - Declared attribute width.
    /// * `count` - Declared attribute count.
    ///
    /// # Returns
    ///
    /// The first attribute offset, or `None` when the layout is invalid.
    fn attribute_base(off: usize, start: usize, width: usize, count: usize) -> Option<usize> {
        if width < ATTRIBUTE_SIZE || count > MAX_ATTRIBUTES {
            return None;
        }
        off.checked_add(NODE_HEADER)?.checked_add(start)
    }

    /// Applies one attribute to the findings.
    ///
    /// # Arguments
    ///
    /// * `at` - Attribute offset.
    ///
    /// # Returns
    ///
    /// `None` when the attribute is truncated.
    fn attribute(&mut self, at: usize) -> Option<()> {
        let name = self.string_from(read_u32_le(self.bytes, at + 4)?);
        let dtype = *self.bytes.get(at + 15)?;
        let value = self.value(dtype, read_u32_le(self.bytes, at + 16)?);
        self.apply(&name, &value);
        Some(())
    }

    /// Decodes a typed attribute value.
    ///
    /// # Arguments
    ///
    /// * `dtype` - Typed value type.
    /// * `data` - Typed value data.
    ///
    /// # Returns
    ///
    /// The decoded value, empty when the type is not represented.
    fn value(&self, dtype: u8, data: u32) -> String {
        match dtype {
            TYPE_STRING => self.string_from(data),
            TYPE_BOOL => bool_text(data != 0).to_string(),
            TYPE_INT => data.to_string(),
            _ => String::new(),
        }
    }

    /// Resolves a string pool index.
    ///
    /// # Arguments
    ///
    /// * `index` - Pool index.
    ///
    /// # Returns
    ///
    /// The string, or an empty string.
    fn string_from(&self, index: u32) -> String {
        let found = usize::try_from(index).ok().and_then(|i| self.strings.get(i));
        found.cloned().unwrap_or_default()
    }

    /// Returns the innermost open element name.
    ///
    /// # Returns
    ///
    /// The element name, or an empty string at the root.
    fn element(&self) -> &str {
        self.stack.last().map_or("", String::as_str)
    }

    /// Applies an attribute to the current element.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn apply(&mut self, name: &str, value: &str) {
        if let Some(kind) = self.component_kind() {
            return self.component_attr(&kind, name, value);
        }
        self.apply_other(name, value);
    }

    /// Applies an attribute belonging to a non-component element.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn apply_other(&mut self, name: &str, value: &str) {
        match self.element() {
            "manifest" => self.manifest_attr(name, value),
            "uses-sdk" => self.sdk_attr(name, value),
            "uses-permission" | "uses-permission-sdk-23" => self.permission_attr(name, value),
            "application" => self.application_attr(name, value),
            META_ELEMENT => self.meta_attr(name, value),
            _ => {}
        }
    }

    /// Returns the component kind of the open element.
    ///
    /// # Returns
    ///
    /// The component kind, or `None` for other elements.
    fn component_kind(&self) -> Option<String> {
        let kind = self.element();
        COMPONENTS.contains(&kind).then(|| kind.to_string())
    }

    /// Applies a manifest element attribute.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn manifest_attr(&mut self, name: &str, value: &str) {
        match name {
            "package" => self.out.package_name = value.to_string(),
            "versionName" => self.out.version_name = value.to_string(),
            "versionCode" => self.out.version_code = value.to_string(),
            _ => {}
        }
    }

    /// Applies a `uses-sdk` attribute.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn sdk_attr(&mut self, name: &str, value: &str) {
        match name {
            "minSdkVersion" => self.out.min_sdk = value.to_string(),
            "targetSdkVersion" => self.out.target_sdk = value.to_string(),
            _ => {}
        }
    }

    /// Records a requested permission.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn permission_attr(&mut self, name: &str, value: &str) {
        let keep = name == "name" && !value.is_empty();
        let room = self.out.permissions.len() < MAX_PERMISSIONS;
        if keep && room && !self.out.permissions.iter().any(|p| p == value) {
            self.out.permissions.push(value.to_string());
        }
    }

    /// Applies an application element attribute.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn application_attr(&mut self, name: &str, value: &str) {
        let on = value == "true";
        match name {
            "name" | "label" => self.app_text(name, value),
            "debuggable" => self.out.debuggable = on,
            "allowBackup" => self.out.allow_backup = on,
            "usesCleartextTraffic" => self.out.cleartext = on,
            _ => {}
        }
    }

    /// Stores an application class or label attribute.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn app_text(&mut self, name: &str, value: &str) {
        if name == "name" {
            self.out.app_class = value.to_string();
        } else {
            self.out.label = value.to_string();
        }
    }

    /// Applies a component element attribute.
    ///
    /// # Arguments
    ///
    /// * `kind` - Component kind.
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn component_attr(&mut self, kind: &str, name: &str, value: &str) {
        if name == "name" && self.out.components.len() < MAX_COMPONENTS {
            let name = value.to_string();
            let component = Component { kind: kind.to_string(), name, exported: None };
            self.out.components.push(component);
        } else if name == "exported" {
            self.set_exported(value == "true");
        }
    }

    /// Records the exported flag of the newest component.
    ///
    /// # Arguments
    ///
    /// * `exported` - Whether the component is exported.
    fn set_exported(&mut self, exported: bool) {
        if let Some(last) = self.out.components.last_mut() {
            last.exported = Some(exported);
        }
    }

    /// Applies a meta-data attribute.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `value` - Decoded attribute value.
    fn meta_attr(&mut self, name: &str, value: &str) {
        if name == "name" && self.out.meta_data.len() < MAX_META {
            self.out.meta_data.push((value.to_string(), String::new()));
            self.meta = Some(self.out.meta_data.len().saturating_sub(1));
        } else if name == "value" {
            self.set_meta_value(value);
        }
    }

    /// Stores the value of the open meta-data pair.
    ///
    /// # Arguments
    ///
    /// * `value` - Decoded attribute value.
    fn set_meta_value(&mut self, value: &str) {
        let pair = self.meta.and_then(|i| self.out.meta_data.get_mut(i));
        if let Some(found) = pair {
            found.1 = value.to_string();
        }
    }
}

/// Formats a boolean attribute value.
///
/// # Arguments
///
/// * `on` - Boolean value.
///
/// # Returns
///
/// `true` or `false`.
fn bool_text(on: bool) -> &'static str {
    if on {
        "true"
    } else {
        "false"
    }
}

#[cfg(test)]
mod tests {
    // Import all parent module items
    use super::*;

    /// String pool entries used by the synthetic manifest.
    const NAMES: [&str; 18] = [
        "manifest",
        "package",
        "versionCode",
        "uses-sdk",
        "minSdkVersion",
        "uses-permission",
        "name",
        "application",
        "debuggable",
        "usesCleartextTraffic",
        "com.test.app",
        "android.permission.INTERNET",
        "com.test.App",
        "uses-permission-sdk-23",
        "activity-alias",
        "com.test.Alias",
        "android.permission.CAMERA",
        "exported",
    ];

    /// Returns the pool index of a literal.
    ///
    /// # Arguments
    ///
    /// * `text` - Pool literal.
    ///
    /// # Returns
    ///
    /// The pool index.
    fn index(text: &str) -> u32 {
        u32::try_from(NAMES.iter().position(|n| *n == text).unwrap()).unwrap()
    }

    /// Encodes one UTF-8 string pool entry.
    ///
    /// # Arguments
    ///
    /// * `text` - Entry text.
    ///
    /// # Returns
    ///
    /// The encoded entry.
    fn item(text: &str) -> Vec<u8> {
        let width = u8::try_from(text.len()).unwrap();
        let mut out = vec![width, width];
        out.extend_from_slice(text.as_bytes());
        out.push(0);
        out
    }

    /// Builds an activity-alias element.
    ///
    /// # Returns
    ///
    /// The encoded chunks.
    fn alias_element() -> Vec<u8> {
        let name = attr("name", TYPE_STRING, index("com.test.Alias"));
        let exported = attr("exported", TYPE_BOOL, 1);
        let mut out = element(ELEMENT_START, "activity-alias", &[name, exported]);
        out.extend(end("activity-alias"));
        out
    }

    /// Builds an API-23 scoped permission element.
    ///
    /// # Returns
    ///
    /// The encoded chunks.
    fn sdk23_element() -> Vec<u8> {
        let name = attr("name", TYPE_STRING, index("android.permission.CAMERA"));
        let mut out = element(ELEMENT_START, "uses-permission-sdk-23", &[name]);
        out.extend(end("uses-permission-sdk-23"));
        out
    }

    /// Encodes a chunk with a fixed header.
    ///
    /// # Arguments
    ///
    /// * `kind` - Chunk type.
    /// * `header` - Header size.
    /// * `body` - Chunk body.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn chunk(kind: u16, header: u16, body: &[u8]) -> Vec<u8> {
        let size = 8 + body.len();
        let mut out = Vec::new();
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(&u32::try_from(size).unwrap().to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    /// Encodes the string pool header.
    ///
    /// # Returns
    ///
    /// The encoded header fields.
    fn pool_header() -> Vec<u8> {
        let mut body = u32::try_from(NAMES.len()).unwrap().to_le_bytes().to_vec();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&UTF8_FLAG.to_le_bytes());
        body.extend_from_slice(&u32::try_from(28 + NAMES.len() * 4).unwrap().to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body
    }

    /// Encodes the string pool offset table.
    ///
    /// # Returns
    ///
    /// The encoded offsets.
    fn pool_offsets() -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0u32;
        for name in NAMES {
            out.extend_from_slice(&at.to_le_bytes());
            at += u32::try_from(item(name).len()).unwrap();
        }
        out
    }

    /// Encodes the string pool chunk.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn pool() -> Vec<u8> {
        let mut body = pool_header();
        body.extend_from_slice(&pool_offsets());
        body.extend(NAMES.iter().flat_map(|n| item(n)));
        chunk(POOL_CHUNK, 28, &body)
    }

    /// Encodes one attribute.
    ///
    /// # Arguments
    ///
    /// * `name` - Attribute name.
    /// * `dtype` - Typed value type.
    /// * `data` - Typed value data.
    ///
    /// # Returns
    ///
    /// The encoded attribute.
    fn attr(name: &str, dtype: u8, data: u32) -> Vec<u8> {
        let mut out = u32::MAX.to_le_bytes().to_vec();
        out.extend_from_slice(&index(name).to_le_bytes());
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(&[8, 0, 0, dtype]);
        out.extend_from_slice(&data.to_le_bytes());
        out
    }

    /// Encodes the fixed fields of an element chunk.
    ///
    /// # Arguments
    ///
    /// * `name` - Element name.
    /// * `count` - Attribute count.
    ///
    /// # Returns
    ///
    /// The encoded node header.
    fn node_header(name: &str, count: usize) -> Vec<u8> {
        let mut body = vec![0, 0, 0, 0];
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        body.extend_from_slice(&index(name).to_le_bytes());
        body.extend_from_slice(&[20, 0, 20, 0]);
        body.extend_from_slice(&u16::try_from(count).unwrap().to_le_bytes());
        body.extend_from_slice(&[0; 6]);
        body
    }

    /// Encodes an element chunk.
    ///
    /// # Arguments
    ///
    /// * `kind` - Chunk type.
    /// * `name` - Element name.
    /// * `attrs` - Encoded attributes.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn element(kind: u16, name: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut body = node_header(name, attrs.len());
        for attribute in attrs {
            body.extend_from_slice(attribute);
        }
        chunk(kind, 16, &body)
    }

    /// Encodes an end element chunk.
    ///
    /// # Arguments
    ///
    /// * `name` - Element name.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn end(name: &str) -> Vec<u8> {
        element(ELEMENT_END, name, &[])
    }

    /// Encodes the manifest element.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn manifest_element() -> Vec<u8> {
        let package = attr("package", TYPE_STRING, index("com.test.app"));
        let version = attr("versionCode", TYPE_INT, 6);
        element(ELEMENT_START, "manifest", &[package, version])
    }

    /// Encodes the SDK element.
    ///
    /// # Returns
    ///
    /// The encoded chunks.
    fn sdk_element() -> Vec<u8> {
        let min = attr("minSdkVersion", TYPE_INT, 24);
        let mut out = element(ELEMENT_START, "uses-sdk", &[min]);
        out.extend(end("uses-sdk"));
        out
    }

    /// Encodes the permission element.
    ///
    /// # Returns
    ///
    /// The encoded chunks.
    fn permission_element() -> Vec<u8> {
        let name = attr("name", TYPE_STRING, index("android.permission.INTERNET"));
        let mut out = element(ELEMENT_START, "uses-permission", &[name]);
        out.extend(end("uses-permission"));
        out
    }

    /// Encodes the application element.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn application_element() -> Vec<u8> {
        let class = attr("name", TYPE_STRING, index("com.test.App"));
        let debug = attr("debuggable", TYPE_BOOL, 1);
        let clear = attr("usesCleartextTraffic", TYPE_BOOL, 1);
        element(ELEMENT_START, "application", &[class, debug, clear])
    }

    /// Builds a manifest with a permission and an application element.
    ///
    /// # Returns
    ///
    /// The manifest bytes.
    fn sample() -> Vec<u8> {
        document(&sample_body(pool()))
    }

    /// Builds a manifest whose pool uses UTF-16 entries.
    ///
    /// # Returns
    ///
    /// The manifest bytes.
    fn sample_utf16() -> Vec<u8> {
        document(&sample_body(utf16_pool()))
    }

    /// Assembles the element chunks behind a string pool.
    ///
    /// # Arguments
    ///
    /// * `pool` - Encoded string pool chunk.
    ///
    /// # Returns
    ///
    /// The element chunk bytes.
    fn sample_body(pool: Vec<u8>) -> Vec<u8> {
        let mut body = pool;
        body.extend(manifest_element());
        body.extend(sdk_element());
        body.extend(permission_element());
        body.extend(application_element());
        body
    }

    /// Encodes one UTF-16 string pool entry.
    ///
    /// # Arguments
    ///
    /// * `text` - Entry text.
    ///
    /// # Returns
    ///
    /// The encoded entry.
    fn utf16_item(text: &str) -> Vec<u8> {
        let mut out = u16::try_from(text.len()).unwrap().to_le_bytes().to_vec();
        for unit in text.encode_utf16() {
            out.extend_from_slice(&unit.to_le_bytes());
        }
        out.extend_from_slice(&[0, 0]);
        out
    }

    /// Encodes the UTF-16 string pool header.
    ///
    /// # Returns
    ///
    /// The encoded header fields.
    fn utf16_header() -> Vec<u8> {
        let mut body = u32::try_from(NAMES.len()).unwrap().to_le_bytes().to_vec();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&u32::try_from(28 + NAMES.len() * 4).unwrap().to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body
    }

    /// Encodes the UTF-16 string pool offset table.
    ///
    /// # Returns
    ///
    /// The encoded offsets.
    fn utf16_offsets() -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0u32;
        for name in NAMES {
            out.extend_from_slice(&at.to_le_bytes());
            at += u32::try_from(utf16_item(name).len()).unwrap();
        }
        out
    }

    /// Encodes a UTF-16 string pool chunk.
    ///
    /// # Returns
    ///
    /// The encoded chunk.
    fn utf16_pool() -> Vec<u8> {
        let mut body = utf16_header();
        body.extend_from_slice(&utf16_offsets());
        body.extend(NAMES.iter().flat_map(|n| utf16_item(n)));
        chunk(POOL_CHUNK, 28, &body)
    }

    /// Wraps element chunks in the root document chunk.
    ///
    /// # Arguments
    ///
    /// * `body` - Element chunks.
    ///
    /// # Returns
    ///
    /// The manifest bytes.
    fn document(body: &[u8]) -> Vec<u8> {
        let mut out = chunk(ROOT_TYPE, 8, body);
        let size = u32::try_from(out.len()).unwrap();
        out[4..8].copy_from_slice(&size.to_le_bytes());
        out
    }

    /// Verifies package, version, and SDK recovery.
    #[test]
    fn test_manifest_identity() {
        let manifest = parse(&sample()).unwrap();
        assert_eq!(manifest.package_name, "com.test.app");
        assert_eq!(manifest.version_code, "6");
        assert_eq!(manifest.min_sdk, "24");
    }

    /// Verifies permission and application flag recovery.
    #[test]
    fn test_manifest_permissions_and_flags() {
        let manifest = parse(&sample()).unwrap();
        assert_eq!(manifest.permissions, vec!["android.permission.INTERNET"]);
        assert_eq!(manifest.app_class, "com.test.App");
        assert!(manifest.debuggable && manifest.cleartext);
    }

    /// Verifies that non-binary-XML input is rejected.
    #[test]
    fn test_manifest_rejects_plain_data() {
        assert!(parse(b"not a binary xml document").is_none());
    }

    /// Verifies UTF-16 string pool decoding.
    #[test]
    fn test_manifest_utf16_pool() {
        let manifest = parse(&sample_utf16()).unwrap();
        assert_eq!(manifest.package_name, "com.test.app");
        assert_eq!(manifest.min_sdk, "24");
        assert_eq!(manifest.permissions, vec!["android.permission.INTERNET"]);
    }

    /// Verifies activity-alias and API-23 scoped permission recovery.
    #[test]
    fn test_manifest_alias_and_sdk23_permission() {
        let mut body = sample_body(pool());
        body.extend(alias_element());
        body.extend(sdk23_element());
        let manifest = parse(&document(&body)).unwrap();
        assert!(manifest.components.iter().any(|c| c.kind == "activity-alias"));
        assert!(manifest.permissions.iter().any(|p| p == "android.permission.CAMERA"));
    }

    /// Verifies that a zero-length chunk is rejected instead of looping.
    #[test]
    fn test_manifest_rejects_zero_chunk() {
        let bad = [3, 0, 8, 0, 12, 0, 0, 0, 0, 0, 0, 0];
        assert!(parse(&bad).is_none());
    }
}
