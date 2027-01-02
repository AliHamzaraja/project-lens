"""Bounded, local text extraction. No Markdown rendering or external resources."""
from io import BytesIO
from pathlib import Path
import re
from xml.parsers import expat
import zipfile
import zlib

from fastapi import HTTPException

MIME = {".txt": "text/plain", ".md": "text/markdown", ".markdown": "text/markdown",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
WORD = {"http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "http://purl.oclc.org/ooxml/wordprocessingml/main"}


def suffix(name):
    return Path(name).suffix.lower()


def word_text(raw):
    # Read only the body XML. Never unpack the archive or follow relationships.
    try:
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            names = archive.namelist()
            if (len(names) > 2048 or names.count("word/document.xml") != 1
                    or "[Content_Types].xml" not in names
                    or any(n.lower().endswith("vbaproject.bin") for n in names)):
                raise ValueError
            info = archive.getinfo("word/document.xml")
            if info.file_size > 8_000_000:
                raise HTTPException(413, "Word document body exceeds 8 MB.")
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError
            xml = archive.read(info)
        parts, stack = [], []
        parser = expat.ParserCreate(namespace_separator=" ")

        def reject(*args):
            raise ValueError

        def start(name, attrs):
            ns, _, tag = name.rpartition(" ")
            tag = tag if ns in WORD else ""
            if not stack and tag != "document":
                raise ValueError
            if len(stack) >= 128:
                raise ValueError
            stack.append(tag)
            if tag in ("tab", "br", "cr"):
                parts.append(" ")

        def end(name):
            tag = stack.pop()
            if tag == "p":
                parts.append("\n")
            elif tag == "tc":
                if parts and parts[-1] == "\n":
                    parts.pop()
                parts.append("\t")
            elif tag == "tr":
                parts.append("\n")

        def text(value):
            if stack and stack[-1] == "t" and "body" in stack and "del" not in stack:
                parts.append(value)

        parser.StartDoctypeDeclHandler = parser.ExternalEntityRefHandler = reject
        parser.StartElementHandler, parser.EndElementHandler = start, end
        parser.CharacterDataHandler = text
        parser.Parse(xml, True)
        return "".join(parts)
    except (zipfile.BadZipFile, RuntimeError, ValueError, KeyError, expat.ExpatError,
            LookupError, zlib.error, EOFError, OSError) as exc:
        raise HTTPException(422, "Choose a readable, unencrypted .docx document without macros.") from exc


def sections(raw, name):
    if suffix(name) == ".docx":
        text = word_text(raw)
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeError as exc:
            raise HTTPException(422, "Save text or Markdown as UTF-8.") from exc
        if re.search(r"[\x00-\x08\x0b\x0e-\x1f]", text) or raw.startswith((b"%PDF-", b"PK\x03\x04")):
            raise HTTPException(422, "Choose a plain UTF-8 text or Markdown file.")
    if len(text) > 400_000:
        raise HTTPException(413, "Choose a document with at most 400,000 characters.")
    groups, lines, size = [], [], 0
    markdown = suffix(name) in (".md", ".markdown")
    for line in text.splitlines():
        line = line.strip()
        while line:
            if lines and (size + len(line) > 4000 or (markdown and re.match(r"^#{1,2}\s+", line))):
                groups.append(lines)
                lines, size = [], 0
            stop = len(line)
            if stop > 4000:
                stop = line.rfind(" ", 0, 4001)
                if stop <= 0:
                    stop = 4000
            lines.append(line[:stop])
            size += stop + 1
            line = line[stop:].lstrip()
    if lines:
        groups.append(lines)
    if not groups:
        raise HTTPException(422, "No readable text in this document.")
    if len(groups) > 500:
        raise HTTPException(413, "Too many sections. Split this document into smaller files.")
    return groups
