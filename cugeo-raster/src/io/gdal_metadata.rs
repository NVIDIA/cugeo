// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::catalog::GuardedCatalog;
use super::MetadataValue;
use crate::tiff::writer_session::{
    charge_metadata, writer_text, writer_vec, GuardedString, WriterVec,
};
use crate::{Error, Result};

pub(crate) struct ParsedMetadata {
    pub catalog: GuardedCatalog,
    pub scales: WriterVec<MetadataValue<f64>>,
    pub offsets: WriterVec<MetadataValue<f64>>,
    pub unqualified_validity: bool,
}

impl ParsedMetadata {
    pub(crate) fn new(bands: usize) -> Result<Self> {
        let mut scales = writer_vec(bands)?;
        let mut offsets = writer_vec(bands)?;
        for _ in 0..bands {
            scales.push(MetadataValue::Absent)?;
            offsets.push(MetadataValue::Absent)?;
        }
        Ok(Self {
            catalog: GuardedCatalog::new(bands)?,
            scales,
            offsets,
            unqualified_validity: false,
        })
    }
}

pub(crate) const MAX_XML_DEPTH: usize = 128;
const MAX_XML_BYTES: usize = 64 * 1024 * 1024;
const MAX_XML_NODES: u32 = 1_000_000;
pub(crate) const MAX_XML_NAMESPACES: usize = 1024;
/// Attribute names one tag may carry, namespace declarations included.
///
/// roxmltree 0.21.1 compares each attribute (`resolve_attributes`) and each
/// namespace declaration (`process_attribute`) with the earlier ones on its
/// element, so an element of `k` attributes costs at most `k(k-1)/2` such
/// comparisons. An attribute occupies at least five source bytes (whitespace, a
/// name byte, `=` and two quotes), so a document of `n` bytes holds at most
/// `n/5` attributes and, bounded by `K` per element, costs at most `n(K-1)/10`
/// duplicate-check comparisons: 25.5 per byte at 256, linear in `n`. The
/// lookup that resolves each prefixed attribute's namespace scans the
/// declarations in scope, at most [`MAX_XML_NAMESPACES`] per prefixed attribute
/// when `preflight_xml` enforces that cap; it is separate from this bound.
pub(crate) const MAX_XML_ATTRIBUTES: usize = 256;
/// Upper bound on the bytes roxmltree 0.21.1 (pinned, `positions`) allocates
/// while parsing `text`, cumulative over growth and shrink reallocations, and
/// on the error message built from a failed parse. Every `<` opens at most one
/// node and one following text node, at most [`MAX_XML_NODES`]; every `=`
/// introduces at most one attribute; `declarations` bounds the namespace
/// declarations. Node, attribute and namespace vectors are charged at their
/// reserved, doubled and shrunk capacities. A string the parser owns (a text,
/// CDATA or attribute value holding `&`, CR, LF or tab; never longer than its
/// source span, since [`preflight_xml`] admits no entity declarations) is
/// charged its buffer growth (4 bytes per byte plus 32), its shared copy (1 per
/// byte plus a 24-byte header) and its CDATA string (16); text merged across
/// CDATA is charged its join and shared copy (2 per byte) and the segment
/// list; error names and the formatted error message are charged 6 per byte.
fn xml_workspace_bytes(text: &str, declarations: usize) -> usize {
    const NODE: usize = 72;
    const ATTRIBUTE: usize = 72;
    const PENDING_ATTRIBUTE: usize = 80;
    const NAMESPACE: usize = 40;
    const NAMESPACE_INDEX: usize = 2;
    const NODE_ID: usize = 4;
    const TEXT_SEGMENT: usize = 24;
    const PREFIX: usize = 16;
    const SHARED_HEADER: usize = 24;
    const OWNED_SEGMENT: usize = 32 + SHARED_HEADER + 16;
    const PER_BYTE: usize = 4 + 1 + 2 + 6;

    let bytes = text.as_bytes();
    let (mut tags, mut equals, mut normalized) = (0usize, 0usize, 0usize);
    for &byte in bytes {
        match byte {
            b'<' => tags += 1,
            b'=' => equals += 1,
            b'&' | b'\r' | b'\n' | b'\t' => normalized += 1,
            _ => {}
        }
    }
    let cdata = bytes.windows(3).filter(|window| *window == b"<![").count();
    let nodes = tags.saturating_mul(2).min(MAX_XML_NODES as usize);
    let grown = if nodes > tags { (2 * tags).max(4) } else { 0 };
    let namespaces = declarations + 1;
    let namespace_refs = namespaces.saturating_mul(namespaces);
    [
        NODE * (tags + grown + nodes),
        NODE_ID * (4 * nodes + 8),
        ATTRIBUTE * 2 * equals,
        PENDING_ATTRIBUTE * (16 + 4 * equals),
        NAMESPACE * (5 * namespaces + 8),
        NAMESPACE_INDEX * (4 * namespaces + 5 * namespace_refs + 16),
        PREFIX * 4 * (MAX_XML_DEPTH + 2),
        OWNED_SEGMENT * normalized.min(tags + equals + 1),
        SHARED_HEADER * cdata,
        TEXT_SEGMENT * (8 * cdata + 9),
        PER_BYTE * bytes.len(),
    ]
    .iter()
    .fold(0usize, |total, &part| total.saturating_add(part))
}

pub(crate) fn c_string(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len())]
}

/// Refusal from [`preflight_xml`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum XmlPreflight {
    /// A `<!` declaration outside comments and CDATA, such as a DTD.
    Declaration,
    /// More `xmlns` declarations than the caller admits.
    Namespaces,
    /// Element nesting deeper than [`MAX_XML_DEPTH`] levels.
    Depth,
    /// A tag with more than [`MAX_XML_ATTRIBUTES`] attribute names.
    Attributes,
}

/// Scans untrusted XML markup iteratively, in time linear in `text.len()` and
/// constant memory, before roxmltree's recursive tokenizer sees it. Admits
/// nesting up to [`MAX_XML_DEPTH`] elements, at most [`MAX_XML_ATTRIBUTES`]
/// attribute names per tag (the bound that keeps roxmltree's per-element
/// duplicate checks linear in `text.len()`; see there) and, when
/// `max_namespaces` is set, that many `xmlns` declarations. An attribute name
/// is a run of bytes outside quotes that follows whitespace and is not `=` or
/// `/`: roxmltree's tokenizer requires whitespace before every attribute name.
/// Returns the number of attribute names in tags whose prefix or local name is
/// `xmlns`, split at the first `:`: the test roxmltree 0.21.1
/// `process_attribute` applies before storing a namespace, so the count bounds
/// the declarations it stores. Text, attribute values, comments, CDATA and
/// processing instructions are not counted. Markup the scan cannot follow ends
/// it with `Ok`; the parser reports the malformation.
pub(crate) fn preflight_xml(
    text: &str,
    max_namespaces: Option<usize>,
) -> std::result::Result<usize, XmlPreflight> {
    let mut depth = 0usize;
    let mut namespace_declarations = 0usize;
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        rest = &rest[start..];
        let special = [("<!--", "-->"), ("<![CDATA[", "]]>"), ("<?", "?>")]
            .iter()
            .find(|(open, _)| rest.starts_with(open))
            .copied();
        if let Some((open, close)) = special {
            let Some(end) = rest[open.len()..].find(close) else {
                break;
            };
            rest = &rest[open.len() + end + close.len()..];
            continue;
        }
        if rest.starts_with("<!") {
            return Err(XmlPreflight::Declaration);
        }
        let mut quote = None;
        let mut end = None;
        let mut attributes = 0usize;
        for (index, byte) in rest.bytes().enumerate().skip(1) {
            if let Some(delimiter) = quote {
                if byte == delimiter {
                    quote = None;
                }
            } else if matches!(byte, b'\'' | b'"') {
                quote = Some(byte);
            } else if byte == b'>' {
                end = Some(index);
                break;
            } else if rest.as_bytes()[index - 1].is_ascii_whitespace()
                && !byte.is_ascii_whitespace()
                && !matches!(byte, b'=' | b'/')
            {
                attributes += 1;
                if attributes > MAX_XML_ATTRIBUTES {
                    return Err(XmlPreflight::Attributes);
                }
                if declares_namespace(&rest.as_bytes()[index..]) {
                    namespace_declarations += 1;
                    if max_namespaces.is_some_and(|limit| namespace_declarations > limit) {
                        return Err(XmlPreflight::Namespaces);
                    }
                }
            }
        }
        let Some(end) = end else {
            break;
        };
        if rest.starts_with("</") {
            depth = depth.saturating_sub(1);
        } else {
            if depth >= MAX_XML_DEPTH {
                return Err(XmlPreflight::Depth);
            }
            if rest.as_bytes()[end - 1] != b'/' {
                depth += 1;
            }
        }
        rest = &rest[end + 1..];
    }
    Ok(namespace_declarations)
}

/// Whether the attribute name starting `tail` has the prefix or local name
/// `xmlns`.
fn declares_namespace(tail: &[u8]) -> bool {
    let end = tail
        .iter()
        .position(|byte| byte.is_ascii_whitespace() || matches!(byte, b'=' | b'/' | b'>'))
        .unwrap_or(tail.len());
    let name = &tail[..end];
    match name.iter().position(|&byte| byte == b':') {
        Some(colon) => &name[..colon] == b"xmlns" || &name[colon + 1..] == b"xmlns",
        None => name == b"xmlns",
    }
}

/// Returns the namespace declaration count of [`preflight_xml`].
fn check_xml_resources(text: &str) -> Result<usize> {
    if text.len() > MAX_XML_BYTES {
        return Err(Error::Unsupported(
            "XML metadata byte resource limit exceeded".into(),
        ));
    }
    preflight_xml(text, Some(MAX_XML_NAMESPACES)).map_err(|refusal| match refusal {
        XmlPreflight::Declaration => {
            Error::Io("XML metadata declarations and entities are not admitted".into())
        }
        XmlPreflight::Namespaces => {
            Error::Unsupported("XML metadata namespace declaration resource limit exceeded".into())
        }
        XmlPreflight::Depth => {
            Error::Unsupported("XML metadata nesting resource limit exceeded".into())
        }
        XmlPreflight::Attributes => Error::InvalidArgument(format!(
            "XML metadata element has more than {MAX_XML_ATTRIBUTES} attributes"
        )),
    })
}

/// Parses untrusted metadata XML after [`check_xml_resources`]. Inside a
/// source metadata admission it first charges [`xml_workspace_bytes`];
/// exhaustion is `ResourceLimit`, before any parser allocation.
pub(crate) fn document(text: &str) -> Result<roxmltree::Document<'_>> {
    // roxmltree's tokenizer recurses before a document exists to inspect.
    let declarations = check_xml_resources(text)?;
    charge_metadata(xml_workspace_bytes(text, declarations))?;
    roxmltree::Document::parse_with_options(
        text,
        roxmltree::ParsingOptions {
            nodes_limit: MAX_XML_NODES,
            ..Default::default()
        },
    )
    .map_err(|error| match error {
        roxmltree::Error::NodesLimitReached
        | roxmltree::Error::AttributesLimitReached
        | roxmltree::Error::NamespacesLimitReached => {
            Error::Unsupported("XML metadata parser resource limit exceeded".into())
        }
        _ => Error::Io(format!("malformed embedded metadata XML: {error}")),
    })
}

pub(crate) fn parse_tiff_metadata(text: &str, bands: usize) -> Result<ParsedMetadata> {
    let doc = document(text)?;
    if !doc.root_element().has_tag_name("GDALMetadata") {
        return Err(Error::Io(
            "GDAL_METADATA must contain one GDALMetadata document".into(),
        ));
    }
    let mut parsed = ParsedMetadata::new(bands)?;
    for item in doc
        .root_element()
        .children()
        .filter(|node| node.is_element())
    {
        if !item.has_tag_name("Item") {
            return Err(Error::Unsupported(
                "GDAL_METADATA child element is unsupported".into(),
            ));
        }
        let name = item
            .attribute("name")
            .ok_or_else(|| Error::Io("GDAL_METADATA Item has no name".into()))?;
        let domain = item.attribute("domain").unwrap_or("");
        let sample = item.attribute("sample");
        let band = sample
            .and_then(|sample| sample.parse::<usize>().ok())
            .filter(|&band| band < bands);
        let mut role = writer_text(item.attribute("role").unwrap_or(""))?;
        role.make_ascii_lowercase();
        if role.as_str() == "colorinterp" {
            parsed.unqualified_validity = true;
            continue;
        }
        if item.children().any(|child| child.is_element()) {
            if matches!(
                role.as_str(),
                "scale" | "offset" | "description" | "unittype"
            ) {
                return Err(Error::Io(
                    "GDAL_METADATA role contains an element instead of text".into(),
                ));
            }
            parsed.catalog.unsupported(band, domain)?;
            continue;
        }
        // GTiff applies CPLES_XML unescaping after the XML parser's text decoding.
        let text = item
            .children()
            .find(|node| node.is_text())
            .map(|node| serialized_text(node, false))
            .transpose()?
            .flatten()
            .unwrap_or(writer_text("")?);
        let value = unescape(&text)?;
        if sample.is_some() && band.is_none() {
            match role.as_str() {
                "scale" => parsed.scales.fill(MetadataValue::Unsupported),
                "offset" => parsed.offsets.fill(MetadataValue::Unsupported),
                "description" => {
                    for band in 0..bands {
                        parsed
                            .catalog
                            .band_text(band, false, MetadataValue::Unsupported)?;
                    }
                }
                "unittype" => {
                    for band in 0..bands {
                        parsed
                            .catalog
                            .band_text(band, true, MetadataValue::Unsupported)?;
                    }
                }
                _ => parsed
                    .catalog
                    .set_discovery(super::MetadataAvailability::Unsupported),
            }
            continue;
        }
        match role.as_str() {
            "scale" | "offset" => {
                let destination = if role.as_str() == "scale" {
                    &mut parsed.scales
                } else {
                    &mut parsed.offsets
                };
                let Some(band) = band else {
                    destination.fill(MetadataValue::Unsupported);
                    continue;
                };
                if !matches!(destination[band], MetadataValue::Absent) {
                    return Err(Error::Io(format!(
                        "duplicate GDAL_METADATA {role} for sample {band}"
                    )));
                }
                let number = value
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| Error::Io(format!("GDAL_METADATA {role} is not numeric")))?;
                if !number.is_finite() {
                    return Err(Error::Io(format!("GDAL_METADATA {role} is not finite")));
                }
                destination[band] = MetadataValue::Present(number);
            }
            "description" | "unittype" => {
                let Some(band) = band else {
                    parsed.catalog.unsupported(None, domain)?;
                    continue;
                };
                parsed.catalog.band_text(
                    band,
                    role.as_str() == "unittype",
                    if value.is_empty() {
                        MetadataValue::Absent
                    } else {
                        MetadataValue::Present(value)
                    },
                )?;
            }
            _ if domain
                .get(..4)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("xml:")) =>
            {
                if !value.is_empty() {
                    parsed.catalog.replace_xml(band, domain, value)?;
                }
            }
            _ => parsed.catalog.set(band, domain, name, &value)?,
        }
    }
    Ok(parsed)
}

fn unescape(text: &str) -> Result<GuardedString> {
    let mut result = writer_text("")?;
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        result.push_str(&rest[..start])?;
        rest = &rest[start..];
        let decoded = [
            ("&amp;", '&'),
            ("&lt;", '<'),
            ("&gt;", '>'),
            ("&quot;", '"'),
            ("&apos;", '\''),
        ]
        .iter()
        .find(|(entity, _)| rest.starts_with(entity))
        .copied();
        if let Some((entity, value)) = decoded {
            result.push(value)?;
            rest = &rest[entity.len()..];
        } else if rest.starts_with("&#") {
            if let Some(end) = rest.find(';') {
                let number = &rest[2..end];
                let value = if let Some(hex) = number.strip_prefix('x') {
                    u32::from_str_radix(hex, 16)
                } else {
                    number.parse::<u32>()
                };
                if let Some(value) = value
                    .ok()
                    .and_then(char::from_u32)
                    .filter(|&value| value != '\0')
                {
                    result.push(value)?;
                    rest = &rest[end + 1..];
                    continue;
                }
            }
            return Err(Error::Io(
                "invalid character reference in GDAL metadata".into(),
            ));
        } else {
            result.push('&')?;
            rest = &rest[1..];
        }
    }
    result.push_str(rest)?;
    if result.contains('\0') {
        return Err(Error::Io("embedded NUL in GDAL metadata".into()));
    }
    Ok(result)
}

pub(crate) fn parse_multi_domain(
    doc: &roxmltree::Document<'_>,
    text: &str,
    catalog: &mut GuardedCatalog,
) -> Result<()> {
    if !doc.root_element().has_tag_name("GDALMultiDomainMetadata") {
        return Err(Error::Io(
            "JP2 metadata must contain GDALMultiDomainMetadata".into(),
        ));
    }
    catalog.ensure_domain(None, "", super::MetadataDomainKind::KeyValue, false)?;
    for domain in doc
        .root_element()
        .children()
        .filter(|node| node.is_element())
    {
        let name = domain.attribute("domain").unwrap_or("");
        if !domain.has_tag_name("Metadata") {
            catalog.set_discovery(super::MetadataAvailability::Unsupported);
            continue;
        }
        catalog.ensure_domain(
            None,
            name,
            super::MetadataDomainKind::KeyValue,
            !name.is_empty(),
        )?;
        if domain.attribute("format") == Some("xml") {
            let value = domain.children().find(|node| node.is_element());
            if let Some(node) = value {
                let serialized = serialize_xml(node, text)?;
                catalog.xml(name, &serialized)?;
            } else {
                catalog.xml(name, "")?;
            }
            continue;
        }
        for item in domain.children().filter(|node| node.is_element()) {
            if !item.has_tag_name("MDI") || item.children().any(|node| node.is_element()) {
                catalog.unsupported(None, name)?;
                continue;
            }
            let key = item
                .attribute("key")
                .ok_or_else(|| Error::Io("JP2 MDI key is missing".into()))?;
            let value = item
                .children()
                .find(|node| node.is_text())
                .map(|node| serialized_text(node, false))
                .transpose()?
                .flatten()
                .unwrap_or(writer_text("")?);
            catalog.set(None, name, key, &value)?;
        }
    }
    Ok(())
}

fn xml_name<'a>(node: roxmltree::Node<'_, '_>, source: &'a str) -> Result<&'a str> {
    source[node.range()]
        .strip_prefix('<')
        .and_then(|value| {
            value
                .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
                .next()
        })
        .ok_or_else(|| Error::Io("XML metadata element is malformed".into()))
}

fn append_xml(output: &mut GuardedString, text: &str) -> Result<()> {
    if output.len().saturating_add(text.len()) > MAX_XML_BYTES {
        return Err(Error::Unsupported(
            "XML metadata serialization resource limit exceeded".into(),
        ));
    }
    output.push_str(text)
}

fn indent_xml(output: &mut GuardedString, depth: usize) -> Result<()> {
    for _ in 0..depth {
        append_xml(output, "  ")?;
    }
    Ok(())
}

/// One source piece of the character data that roxmltree merges into a text node.
pub(crate) enum TextPiece<'input> {
    /// Character data as written in the source, references not decoded.
    Data(&'input str),
    /// The content of a CDATA section.
    Cdata(&'input str),
}

/// Yields the source pieces of text `node` in document order, from its start
/// to the next sibling or the parent's end tag. Adjacent pieces are never both
/// `Data`. Fails with `Error::Io` on an unterminated CDATA section.
pub(crate) fn text_pieces<'input>(
    node: roxmltree::Node<'_, 'input>,
) -> impl Iterator<Item = Result<TextPiece<'input>>> {
    let source = node.document().input_text();
    // The text node's range covers only the first merged token.
    let end = node
        .next_sibling()
        .map(|next| next.range().start)
        .unwrap_or_else(|| {
            let parent = node.parent().unwrap().range();
            parent.start + source[parent].rfind("</").unwrap()
        });
    let mut rest = &source[node.range().start..end];
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        if let Some(content) = rest.strip_prefix("<![CDATA[") {
            let Some(end) = content.find("]]>") else {
                rest = "";
                return Some(Err(Error::Io("XML metadata CDATA is malformed".into())));
            };
            rest = &content[end + 3..];
            return Some(Ok(TextPiece::Cdata(&content[..end])));
        }
        let (text, tail) = rest.split_at(rest.find("<![CDATA[").unwrap_or(rest.len()));
        rest = tail;
        Some(Ok(TextPiece::Data(text)))
    })
}

fn serialized_text(
    node: roxmltree::Node<'_, '_>,
    trim_leading: bool,
) -> Result<Option<GuardedString>> {
    let mut output = writer_text("")?;
    let mut present = false;
    for piece in text_pieces(node) {
        match piece? {
            TextPiece::Cdata(text) => {
                append_xml(&mut output, text)?;
                present = true;
            }
            TextPiece::Data(text) => {
                let text = if trim_leading {
                    text.trim_start_matches(|c: char| c.is_ascii_whitespace())
                } else {
                    text
                };
                if !text.is_empty() {
                    append_xml(&mut output, &unescape(text)?)?;
                    present = true;
                }
            }
        }
    }
    Ok(present.then_some(output))
}

fn serialize_pi(node: roxmltree::Node<'_, '_>, output: &mut GuardedString) -> Result<()> {
    let pi = node.pi().unwrap();
    append_xml(output, "<?")?;
    append_xml(output, pi.target)?;
    let mut rest = pi.value.unwrap_or("");
    while !rest.is_empty() {
        rest = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
        if rest.is_empty() {
            break;
        }
        let name_end = rest
            .find(|c: char| c.is_ascii_whitespace() || c == '=')
            .unwrap_or(rest.len());
        let name = &rest[..name_end];
        let after = rest[name_end..].trim_start_matches(|c: char| c.is_ascii_whitespace());
        if let Some(value) = after.strip_prefix('=') {
            let value = value.trim_start_matches(|c: char| c.is_ascii_whitespace());
            let (value, suffix) = if value.starts_with(['\'', '"']) {
                let delimiter = value.as_bytes()[0] as char;
                let end = value[1..].find(delimiter).ok_or_else(|| {
                    Error::Unsupported("XML processing instruction attribute is unsupported".into())
                })? + 1;
                (&value[1..end], &value[end + 1..])
            } else {
                let end = value
                    .find(|c: char| c.is_ascii_whitespace())
                    .unwrap_or(value.len());
                (&value[..end], &value[end..])
            };
            append_xml(output, " ")?;
            append_xml(output, name)?;
            append_xml(output, "=\"")?;
            append_xml(output, &escape_xml(&unescape(value)?, true, false)?)?;
            append_xml(output, "\"")?;
            rest = suffix;
        } else {
            append_xml(output, " ")?;
            append_xml(output, &escape_xml(&unescape(name)?, false, false)?)?;
            rest = after;
        }
    }
    append_xml(output, "?>\n")
}

fn attribute_value(source: &str) -> Result<GuardedString> {
    let start = source
        .find(['\'', '"'])
        .ok_or_else(|| Error::Io("XML metadata attribute is malformed".into()))?;
    let delimiter = source.as_bytes()[start] as char;
    let value = &source[start + 1..];
    let end = value
        .find(delimiter)
        .ok_or_else(|| Error::Io("XML metadata attribute is malformed".into()))?;
    unescape(&value[..end])
}

fn serialize_xml(node: roxmltree::Node<'_, '_>, source: &str) -> Result<GuardedString> {
    enum Event<'a, 'input> {
        Node(roxmltree::Node<'a, 'input>, usize),
        Close(roxmltree::Node<'a, 'input>, usize, bool),
        Newline,
    }
    let mut output = writer_text("")?;
    let mut pending = writer_vec(1)?;
    pending.push(Event::Node(node, 0))?;
    while let Some(event) = pending.pop() {
        let (node, depth) = match event {
            Event::Newline => {
                append_xml(&mut output, "\n")?;
                continue;
            }
            Event::Close(node, depth, indent) => {
                if indent {
                    indent_xml(&mut output, depth)?;
                }
                append_xml(&mut output, "</")?;
                append_xml(&mut output, xml_name(node, source)?)?;
                append_xml(&mut output, ">\n")?;
                continue;
            }
            Event::Node(node, depth) => (node, depth),
        };
        if node.is_element() {
            indent_xml(&mut output, depth)?;
            append_xml(&mut output, "<")?;
            append_xml(&mut output, xml_name(node, source)?)?;
            let mut attributes = writer_vec(node.attributes().len())?;
            for attribute in node.attributes() {
                attributes.push((
                    attribute.range().start,
                    attributes.len(),
                    writer_text(&source[attribute.range_qname()])?,
                    attribute_value(&source[attribute.range()])?,
                ))?;
            }
            for namespace in node.namespaces() {
                let mut key = writer_text("xmlns")?;
                if let Some(prefix) = namespace.name() {
                    key.push(':')?;
                    key.push_str(prefix)?;
                }
                if let Some(position) = declaration_position(&source[node.range()], &key) {
                    attributes.push((
                        node.range().start + position,
                        attributes.len(),
                        key,
                        attribute_value(&source[node.range()][position..])?,
                    ))?;
                }
            }
            attributes.sort_unstable_by_key(|attribute| (attribute.0, attribute.1));
            for (_, _, key, value) in attributes {
                append_xml(&mut output, " ")?;
                append_xml(&mut output, &key)?;
                append_xml(&mut output, "=\"")?;
                append_xml(&mut output, &escape_xml(&value, true, false)?)?;
                append_xml(&mut output, "\"")?;
            }
            let mut children = writer_vec(0)?;
            for child in node.children() {
                if !child.is_text() || serialized_text(child, true)?.is_some() {
                    children.push(child)?;
                }
            }
            if children.is_empty() {
                append_xml(&mut output, " />\n")?;
            } else {
                append_xml(&mut output, ">")?;
                let first_structural = children.iter().position(|child| !child.is_text());
                pending.push(Event::Close(node, depth, first_structural.is_some()))?;
                for (index, child) in children.iter().enumerate().rev() {
                    pending.push(Event::Node(*child, depth + 1))?;
                    if Some(index) == first_structural {
                        pending.push(Event::Newline)?;
                    }
                }
            }
        } else if node.is_comment() {
            indent_xml(&mut output, depth)?;
            append_xml(&mut output, &source[node.range()])?;
            append_xml(&mut output, "\n")?;
        } else if node.is_pi() {
            indent_xml(&mut output, depth)?;
            serialize_pi(node, &mut output)?;
        } else if node.is_text() {
            if let Some(text) = serialized_text(node, true)? {
                append_xml(&mut output, &escape_xml(&text, false, false)?)?;
            }
        }
    }
    Ok(output)
}

// CPL XML rendering retains whitespace; storage uses references to preserve it through XML parsers.
pub(crate) fn escape_xml(
    text: &str,
    attribute: bool,
    character_references: bool,
) -> Result<GuardedString> {
    let mut result = writer_text("")?;
    for value in text.chars() {
        match value {
            '\r' if character_references => result.push_str("&#13;")?,
            '\n' if character_references && attribute => result.push_str("&#10;")?,
            '\t' if character_references && attribute => result.push_str("&#9;")?,
            '&' => result.push_str("&amp;")?,
            '<' => result.push_str("&lt;")?,
            '>' => result.push_str("&gt;")?,
            '"' if attribute => result.push_str("&quot;")?,
            value => result.push(value)?,
        }
    }
    Ok(result)
}

fn declaration_position(open: &str, key: &str) -> Option<usize> {
    let mut quote = None;
    for (index, byte) in open.bytes().enumerate() {
        if let Some(delimiter) = quote {
            if byte == delimiter {
                quote = None;
            }
        } else if matches!(byte, b'\'' | b'"') {
            quote = Some(byte);
        } else if byte == b'>' {
            break;
        } else if index > 0
            && open.as_bytes()[index - 1].is_ascii_whitespace()
            && open[index..].starts_with(key)
            && open
                .as_bytes()
                .get(index + key.len())
                .is_some_and(|byte| *byte == b'=' || byte.is_ascii_whitespace())
        {
            return Some(index);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_counts_xmlns_prefix_or_local_names_only_in_tags() {
        let declared = concat!(
            r#"<a xmlns="u" xmlns:p='v' b="xmlns:q='w'"><c xmlns ="x" p:xmlns=''/>"#,
            r#"<d xmlns:nxmlns0='y' axmlns='z' xmlnsa='z' a:xmlnsb='z'/></a>"#,
        );
        assert_eq!(preflight_xml(declared, None), Ok(5));
        let lookalikes = concat!(
            r#"<a b=" xmlns xmlns:p='u'"> xmlns xmlns:q='v'"#,
            "<!-- xmlns:r='w' --><![CDATA[ xmlns:s='x']]><?p xmlns:t='y'?></a>",
        );
        assert_eq!(preflight_xml(lookalikes, None), Ok(0));
    }

    fn tag_with(attributes: usize, separator: &str) -> String {
        let names: String = (0..attributes)
            .map(|index| format!(" n{index}{separator}'v'"))
            .collect::<Vec<String>>()
            .concat();
        format!("<a{names}/>")
    }

    #[test]
    fn preflight_bounds_attribute_names_per_tag() {
        for separator in ["=", " = ", "  ="] {
            let at_bound = tag_with(MAX_XML_ATTRIBUTES, separator);
            assert_eq!(preflight_xml(&at_bound, None), Ok(0), "{separator:?}");
            assert!(document(&at_bound).is_ok(), "{separator:?}");
            let over = tag_with(MAX_XML_ATTRIBUTES + 1, separator);
            assert_eq!(
                preflight_xml(&over, None),
                Err(XmlPreflight::Attributes),
                "{separator:?}"
            );
            assert!(
                matches!(document(&over), Err(Error::InvalidArgument(_))),
                "{separator:?}"
            );
        }
        let namespaces: String = (0..MAX_XML_ATTRIBUTES)
            .map(|index| format!(" xmlns:n{index}='u{index}'"))
            .collect::<Vec<String>>()
            .concat();
        assert_eq!(
            preflight_xml(&format!("<a{namespaces}/>"), None),
            Ok(MAX_XML_ATTRIBUTES)
        );
        assert_eq!(
            preflight_xml(&format!("<a{namespaces} b='v'/>"), None),
            Err(XmlPreflight::Attributes)
        );
    }

    #[test]
    fn preflight_counts_each_tag_and_only_unquoted_names() {
        let tags = format!("<r>{}</r>", tag_with(MAX_XML_ATTRIBUTES, "=").repeat(3));
        assert_eq!(preflight_xml(&tags, None), Ok(0));
        let quoted = format!(
            "<a b='{}' c=\"{}\" d='v' />",
            " x y".repeat(MAX_XML_ATTRIBUTES),
            " x='y'".repeat(MAX_XML_ATTRIBUTES)
        );
        assert_eq!(preflight_xml(&quoted, None), Ok(0));
        let text = format!(
            "<a>{}</a><!-- {} -->",
            " x=y".repeat(1000),
            " x=y".repeat(1000)
        );
        assert_eq!(preflight_xml(&text, None), Ok(0));
    }

    #[test]
    fn preflight_refuses_an_attribute_flood_without_parsing_it() {
        let flood = tag_with(499_000, "=");
        assert_eq!(preflight_xml(&flood, None), Err(XmlPreflight::Attributes));
        assert!(matches!(document(&flood), Err(Error::InvalidArgument(_))));
    }

    #[test]
    fn embedded_metadata_nesting_is_admitted_to_the_depth_limit() {
        for leaf in ["<a></a>", "<a/>"] {
            let nested = |depth: usize| {
                format!(
                    "{}{leaf}{}",
                    "<a>".repeat(depth - 1),
                    "</a>".repeat(depth - 1)
                )
            };
            assert!(document(&nested(MAX_XML_DEPTH)).is_ok(), "{leaf}");
            assert!(
                matches!(
                    document(&nested(MAX_XML_DEPTH + 1)),
                    Err(Error::Unsupported(_))
                ),
                "{leaf}"
            );
        }
    }
}
