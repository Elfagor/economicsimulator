"""Convert paper/manuscript_paper1.tex into a clean, valid Microsoft Word (.docx) file
with native Word equations (OMML <m:oMath> / <m:oMathPara>) for ALL inline and display math,
resolved cross-references/citations, formatted tables, and schema-compliant embedded PNG figures.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Tuple
from xml.sax.saxutils import escape
import zipfile
from PIL import Image


# ---------------------------------------------------------------------------
# Brace-aware LaTeX helpers
# ---------------------------------------------------------------------------

def _read_braced(s: str, start: int) -> Tuple[str, int]:
    if start >= len(s) or s[start] != "{":
        return "", start
    depth = 0
    i = start
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1 : i], i + 1
        i += 1
    return s[start + 1 :], len(s)


def _replace_cmd_1arg(s: str, cmd: str, fmt) -> str:
    out: List[str] = []
    i = 0
    token = "\\" + cmd
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        after_cmd = idx + len(token)
        if after_cmd < len(s) and s[after_cmd].isalpha():
            out.append(s[i:after_cmd])
            i = after_cmd
            continue
        j = after_cmd
        while j < len(s) and s[j] in " \t":
            j += 1
        if j < len(s) and s[j] == "{":
            out.append(s[i:idx])
            inner, next_i = _read_braced(s, j)
            out.append(fmt(inner))
            i = next_i
        else:
            out.append(s[i:after_cmd])
            i = after_cmd
    return "".join(out)


def _replace_cmd_2arg(s: str, cmd: str, fmt) -> str:
    out: List[str] = []
    i = 0
    token = "\\" + cmd
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        after_cmd = idx + len(token)
        if after_cmd < len(s) and s[after_cmd].isalpha():
            out.append(s[i:after_cmd])
            i = after_cmd
            continue
        j = after_cmd
        while j < len(s) and s[j] in " \t":
            j += 1
        if j < len(s) and s[j] == "{":
            arg1, j1 = _read_braced(s, j)
            while j1 < len(s) and s[j1] in " \t":
                j1 += 1
            if j1 < len(s) and s[j1] == "{":
                arg2, j2 = _read_braced(s, j1)
                out.append(s[i:idx])
                out.append(fmt(arg1, arg2))
                i = j2
                continue
        out.append(s[i:after_cmd])
        i = after_cmd
    return "".join(out)


# ---------------------------------------------------------------------------
# LaTeX Math -> Native Word OMML (<m:oMath>) Recursive Compiler
# ---------------------------------------------------------------------------

_MATH_SYMBOLS: Dict[str, str] = {
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "neq": "≠", "approx": "≈", "sim": "~",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "infty": "∞",
    "Delta": "Δ", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "varepsilon": "ε", "epsilon": "ε", "mu": "μ", "rho": "ρ", "sigma": "σ",
    "sum": "∑", "prod": "∏", "in": "∈", "notin": "∉", "cup": "∪", "cap": "∩",
    "quad": "  ", "qquad": "    ",
    "dots": "…", "ldots": "…", "cdots": "⋯",
    "max": "max", "min": "min", "log": "log", "exp": "exp",
    "mathbb{I}": "𝕀", "mathbb{R}": "ℝ", "mathcal{K}": "𝒦",
    "{": "{", "}": "}", "%": "%", "_": "_", ",": " ", ";": " ", " ": " ", "!": "",
}


def _m_run(text: str, plain: bool = False) -> str:
    if not text:
        return ""
    rpr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (
        f'<m:r>{rpr}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
        f'<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'
    )


def _parse_math_atom(s: str, i: int) -> Tuple[str, int]:
    """Parse one math atom (braced group, command, or single char) -> OMML XML."""
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    if i >= len(s):
        return "", i

    ch = s[i]
    if ch == "{":
        inner, nxt = _read_braced(s, i)
        return _latex_math_to_omml_inner(inner), nxt

    if ch == "\\":
        # Check single-char escaped symbols
        if i + 1 < len(s) and not s[i + 1].isalpha():
            sym = s[i + 1]
            if sym in ("(", "[", "|", ".", ")", "]"):
                return _m_run(sym if sym != "." else ""), i + 2
            return _m_run(_MATH_SYMBOLS.get(sym, sym)), i + 2

        # Read command name
        j = i + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        cmd = s[i + 1 : j]

        if cmd in ("left", "right", "big", "Big", "bigg", "Bigg"):
            # Skip sizing command and emit the following delimiter as a regular run
            while j < len(s) and s[j] in " \t":
                j += 1
            if j < len(s):
                if s[j] == "\\":
                    if j + 1 < len(s) and s[j + 1] in ("{", "}", "|"):
                        return _m_run(s[j + 1]), j + 2
                    return _m_run(""), j + 2
                dch = s[j]
                return _m_run("" if dch == "." else dch), j + 1
            return "", j

        if cmd in ("frac", "tfrac", "dfrac"):
            while j < len(s) and s[j] in " \t":
                j += 1
            num_s, j1 = _read_braced(s, j)
            while j1 < len(s) and s[j1] in " \t":
                j1 += 1
            den_s, j2 = _read_braced(s, j1)
            num_omml = _latex_math_to_omml_inner(num_s)
            den_omml = _latex_math_to_omml_inner(den_s)
            return f"<m:f><m:num>{num_omml}</m:num><m:den>{den_omml}</m:den></m:f>", j2

        if cmd in ("text", "mathrm", "textbf", "textit", "texttt", "mathbf"):
            while j < len(s) and s[j] in " \t":
                j += 1
            inner, j1 = _read_braced(s, j)
            inner_clean = inner.replace("\\_", "_").replace("\\%", "%").replace("\\ ", " ")
            return _m_run(inner_clean, plain=True), j1

        if cmd in ("mathbb", "mathcal"):
            while j < len(s) and s[j] in " \t":
                j += 1
            inner, j1 = _read_braced(s, j)
            key = f"{cmd}{{{inner}}}"
            return _m_run(_MATH_SYMBOLS.get(key, inner)), j1

        if cmd in ("bar", "overline"):
            while j < len(s) and s[j] in " \t":
                j += 1
            inner, j1 = _read_braced(s, j)
            return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{_latex_math_to_omml_inner(inner)}</m:e></m:bar>', j1

        if cmd == "underline":
            while j < len(s) and s[j] in " \t":
                j += 1
            inner, j1 = _read_braced(s, j)
            return f'<m:bar><m:barPr><m:pos m:val="bot"/></m:barPr><m:e>{_latex_math_to_omml_inner(inner)}</m:e></m:bar>', j1

        if cmd == "sqrt":
            while j < len(s) and s[j] in " \t":
                j += 1
            inner, j1 = _read_braced(s, j)
            return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{_latex_math_to_omml_inner(inner)}</m:e></m:rad>', j1

        if cmd in ("max", "min", "log", "exp"):
            return _m_run(cmd, plain=True), j

        return _m_run(_MATH_SYMBOLS.get(cmd, cmd)), j

    # Regular character
    return _m_run(ch), i + 1


def _latex_math_to_omml_inner(s: str) -> str:
    s = s.replace("\\\\", " ").replace("&", " ")
    parts: List[str] = []
    i = 0
    while i < len(s):
        if s[i] in " \t\n\r":
            i += 1
            continue
        base_omml, i = _parse_math_atom(s, i)
        sub_omml = None
        sup_omml = None
        # Check for _ and ^ in either order
        for _ in range(2):
            while i < len(s) and s[i] in " \t\n\r":
                i += 1
            if i < len(s) and s[i] == "_" and sub_omml is None:
                sub_omml, i = _parse_math_atom(s, i + 1)
            elif i < len(s) and s[i] == "^" and sup_omml is None:
                sup_omml, i = _parse_math_atom(s, i + 1)

        if sub_omml is not None and sup_omml is not None:
            parts.append(f"<m:sSubSup><m:e>{base_omml}</m:e><m:sub>{sub_omml}</m:sub><m:sup>{sup_omml}</m:sup></m:sSubSup>")
        elif sub_omml is not None:
            parts.append(f"<m:sSub><m:e>{base_omml}</m:e><m:sub>{sub_omml}</m:sub></m:sSub>")
        elif sup_omml is not None:
            parts.append(f"<m:sSup><m:e>{base_omml}</m:e><m:sup>{sup_omml}</m:sup></m:sSup>")
        else:
            parts.append(base_omml)
    return "".join(parts)


def latex_math_to_omml(math_tex: str, display: bool = False) -> str:
    inner = _latex_math_to_omml_inner(math_tex.strip())
    omath = f"<m:oMath>{inner}</m:oMath>"
    if display:
        return f"<m:oMathPara>{omath}</m:oMathPara>"
    return omath


# ---------------------------------------------------------------------------
# Mixed Text + Inline Math -> Word Paragraph Runs
# ---------------------------------------------------------------------------

def _preprocess_non_math(
    text: str,
    cite_map: Dict[str, str] | None = None,
    ref_map: Dict[str, str] | None = None,
) -> str:
    s = text.replace("\r\n", "\n")
    s = re.sub(r"\\allowbreak\s*", "", s)
    s = s.replace("~", " ")
    s = s.replace("\\%", "%").replace("\\_", "_").replace("\\&", "&").replace("\\#", "#")
    s = s.replace("---", "—").replace("--", "–")
    s = s.replace("``", '"').replace("''", '"').replace("`", "'")
    s = s.replace('\\"{a}', "ä").replace("\\'{o}", "ó").replace('\\"{o}', "ö")
    s = re.sub(r"\\thanks\{.*?\}", "", s, flags=re.S)

    for _ in range(3):
        s = _replace_cmd_2arg(s, "texorpdfstring", lambda a, b: a)

    def _fmt_cite(keys: str, parens: bool) -> str:
        parts = [(cite_map or {}).get(k.strip(), k.strip()) for k in keys.split(",") if k.strip()]
        joined = "; ".join(parts)
        return f"({joined})" if parens else joined

    s = _replace_cmd_1arg(s, "citep", lambda k: _fmt_cite(k, True))
    s = _replace_cmd_1arg(s, "citealp", lambda k: _fmt_cite(k, False))
    s = _replace_cmd_1arg(s, "cite", lambda k: _fmt_cite(k, True))
    s = _replace_cmd_1arg(s, "ref", lambda k: (ref_map or {}).get(k.strip(), k.strip()))
    s = _replace_cmd_1arg(s, "label", lambda k: "")
    return s


def _clean_plain_segment(seg: str) -> str:
    s = seg
    for _ in range(5):
        for cmd in ("textbf", "emph", "textit", "texttt", "text", "mathrm"):
            s = _replace_cmd_1arg(s, cmd, lambda a: a)
    s = s.replace("\\$", "$").replace("\\ ", " ").replace("\\,", " ")
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s)


def _split_inline_math(s: str) -> List[Tuple[bool, str]]:
    """Split text into [(is_math, segment), ...] respecting \\$ escapes."""
    out: List[Tuple[bool, str]] = []
    i = 0
    buf: List[str] = []
    in_math = False
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        if s[i] == "$":
            if buf:
                out.append((in_math, "".join(buf)))
                buf = []
            in_math = not in_math
            i += 1
            continue
        buf.append(s[i])
        i += 1
    if buf:
        out.append((in_math, "".join(buf)))
    return out


def _build_mixed_runs(
    raw_text: str,
    cite_map: Dict[str, str] | None = None,
    ref_map: Dict[str, str] | None = None,
    bold: bool = False,
    italic: bool = False,
    sz: str | None = None,
) -> str:
    pre = _preprocess_non_math(raw_text, cite_map, ref_map)
    segments = _split_inline_math(pre)
    xml_parts: List[str] = []
    rpr_items: List[str] = []
    if bold:
        rpr_items.append("<w:b/>")
    if italic:
        rpr_items.append("<w:i/>")
    if sz:
        rpr_items.append(f'<w:sz w:val="{sz}"/>')
    rpr_xml = f"<w:rPr>{''.join(rpr_items)}</w:rPr>" if rpr_items else ""

    for is_math, seg in segments:
        if is_math:
            xml_parts.append(latex_math_to_omml(seg, display=False))
        else:
            txt = _clean_plain_segment(seg)
            if txt:
                xml_parts.append(f'<w:r>{rpr_xml}<w:t xml:space="preserve">{escape(txt)}</w:t></w:r>')
    return "".join(xml_parts)


# ---------------------------------------------------------------------------
# DOCX Builder
# ---------------------------------------------------------------------------

class DocxBuilder:
    def __init__(self) -> None:
        self.body_parts: List[str] = []
        self.media: List[Tuple[str, Path]] = []

    def add_paragraph_raw(
        self,
        raw_text: str,
        cite_map: Dict[str, str] | None = None,
        ref_map: Dict[str, str] | None = None,
        style: str | None = None,
        bold: bool = False,
        italic: bool = False,
        align: str | None = None,
        space_after: int = 120,
    ) -> None:
        ppr = []
        if style:
            ppr.append(f'<w:pStyle w:val="{style}"/>')
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        ppr.append(f'<w:spacing w:after="{space_after}"/>')
        ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>"
        runs = _build_mixed_runs(raw_text, cite_map, ref_map, bold=bold, italic=italic)
        if runs:
            self.body_parts.append(f"<w:p>{ppr_xml}{runs}</w:p>")

    def add_display_equation(self, math_tex: str) -> None:
        omml = latex_math_to_omml(math_tex, display=True)
        self.body_parts.append(f'<w:p><w:pPr><w:spacing w:after="120"/></w:pPr>{omml}</w:p>')

    def add_table(self, rows: List[List[str]], cite_map: Dict[str, str], ref_map: Dict[str, str]) -> None:
        if not rows:
            return
        ncols = max(len(r) for r in rows)
        tr_xml = []
        for idx, row in enumerate(rows):
            cells = row + [""] * (ncols - len(row))
            tc_xml = []
            for c in cells:
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="EAEAEA"/>' if idx == 0 else ""
                runs = _build_mixed_runs(c, cite_map, ref_map, bold=(idx == 0), sz="18")
                tc_xml.append(
                    f'<w:tc><w:tcPr>{shd}<w:tcMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
                    f'<w:left w:w="90" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tcMar></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>{runs}</w:p></w:tc>'
                )
            tr_xml.append(f"<w:tr>{''.join(tc_xml)}</w:tr>")
        borders = (
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="999999"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="999999"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
        self.body_parts.append(f'<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/>{borders}</w:tblPr>{"".join(tr_xml)}</w:tbl>')
        self.body_parts.append('<w:p><w:pPr><w:spacing w:after="80"/></w:pPr></w:p>')

    def add_image(self, img_path: Path, caption_raw: str, cite_map: Dict[str, str], ref_map: Dict[str, str]) -> None:
        if not img_path.exists():
            self.add_paragraph_raw(f"[Missing image: {img_path}]", italic=True)
            return
        idx = len(self.media) + 1
        rid = f"rIdImg{idx}"
        ext = img_path.suffix.lstrip(".").lower() or "png"
        media_name = f"image{idx}.{ext}"
        self.media.append((media_name, img_path))

        with Image.open(img_path) as im:
            w_px, h_px = im.size
        max_emu = 5760000
        cx = max_emu
        cy = int(max_emu * (h_px / max(1, w_px)))

        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="60"/></w:pPr>'
            f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{idx}" name="Picture {idx}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic>'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{idx}" name="{media_name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        self.body_parts.append(drawing)
        self.add_paragraph_raw(caption_raw, cite_map, ref_map, italic=True, align="center", space_after=140)

    def save(self, out_path: Path) -> None:
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '</Types>'
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        doc_rels_items = [
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        ]
        for idx, (mname, _) in enumerate(self.media, start=1):
            doc_rels_items.append(
                f'<Relationship Id="rIdImg{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{mname}"/>'
            )
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(doc_rels_items)}</Relationships>'
        )
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
            '<w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/>'
            '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
            '<w:pPr><w:spacing w:before="240" w:after="100"/></w:pPr><w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="1F4E79"/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/>'
            '<w:pPr><w:spacing w:before="180" w:after="80"/></w:pPr><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="2E75B6"/></w:rPr></w:style>'
            '</w:styles>'
        )
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
            'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
            f'<w:body>{"".join(self.body_parts)}'
            '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
            '</w:body></w:document>'
        )

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("word/_rels/document.xml.rels", doc_rels)
            zf.writestr("word/styles.xml", styles_xml)
            zf.writestr("word/document.xml", document_xml)
            for mname, mpath in self.media:
                zf.write(mpath, f"word/media/{mname}")


def _build_cite_and_ref_maps(body: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    cite_map: Dict[str, str] = {}
    for m in re.finditer(r"\\bibitem\[([^\]]*)\]\{([^}]*)\}", body):
        label, key = m.group(1).strip(), m.group(2).strip()
        lbl = label.replace(" and ", " & ")
        lbl = re.sub(r"\((\d{4})\)", r", \1", lbl)
        cite_map[key] = lbl

    ref_map: Dict[str, str] = {}
    sec_i = tbl_i = fig_i = 0
    for m in re.finditer(r"\\(section|begin\{table\}|begin\{figure\})(.*?)\\label\{([^}]*)\}", body, flags=re.S):
        kind, lbl = m.group(1), m.group(3).strip()
        if kind == "section":
            sec_i += 1
            ref_map[lbl] = str(sec_i)
        elif kind == "begin{table}":
            tbl_i += 1
            ref_map[lbl] = str(tbl_i)
        elif kind == "begin{figure}":
            fig_i += 1
            ref_map[lbl] = str(fig_i)
    return cite_map, ref_map


def _parse_tabular(block: str) -> List[List[str]]:
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, flags=re.S)
    if not m:
        return []
    body = m.group(1)
    body = re.sub(r"\\toprule|\\midrule|\\bottomrule", "", body)
    rows: List[List[str]] = []
    for raw_row in body.split("\\\\"):
        raw_row = raw_row.strip()
        if not raw_row:
            continue
        cols = [c.strip() for c in raw_row.split("&")]
        rows.append(cols)
    return rows


def _extract_command_block(s: str, start_idx: int, cmd: str) -> Tuple[str, int]:
    j = start_idx + len("\\" + cmd)
    while j < len(s) and s[j] in " \t":
        j += 1
    return _read_braced(s, j)


def convert_tex_to_docx(tex_path: Path, out_path: Path) -> None:
    tex = tex_path.read_text(encoding="utf-8")
    doc = DocxBuilder()

    title_idx = tex.find("\\title{")
    if title_idx != -1:
        title_inner, _ = _extract_command_block(tex, title_idx, "title")
        doc.add_paragraph_raw(title_inner, style="Title", align="center", space_after=100)
    doc.add_paragraph_raw('Silvano Mignanti — I.T.E. "Guido Baccelli", Civitavecchia, Italy', italic=True, align="center", space_after=180)

    body = tex.split("\\begin{document}", 1)[1].split("\\end{document}", 1)[0]
    body = re.sub(r"^%.*$", "", body, flags=re.M)
    cite_map, ref_map = _build_cite_and_ref_maps(body)

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.S)
    if m_abs:
        doc.add_paragraph_raw("Abstract", style="Heading2")
        doc.add_paragraph_raw(m_abs.group(1), cite_map, ref_map)

    rest = body.split("\\end{abstract}", 1)[1] if "\\end{abstract}" in body else body
    rest = rest.replace("\\begingroup", "").replace("\\endgroup", "").replace("\\sloppy", "")
    rest = re.sub(r"\\par(?![a-zA-Z])", "\n\n", rest)

    env_pat = re.compile(
        r"(\\section\s*\{|\\subsection\s*\{|\\paragraph\s*\{|"
        r"\\begin\{table\}.*?\\end\{table\}|"
        r"\\begin\{figure\}.*?\\end\{figure\}|"
        r"\\begin\{algorithm\}.*?\\end\{algorithm\}|"
        r"\\begin\{equation\}.*?\\end\{equation\}|"
        r"\\begin\{multline\}.*?\\end\{multline\}|"
        r"\\begin\{itemize\}.*?\\end\{itemize\}|"
        r"\\begin\{enumerate\}.*?\\end\{enumerate\}|"
        r"\\begin\{thebibliography\}.*?\\end\{thebibliography\})",
        flags=re.S,
    )

    pos = 0
    sec_num = sub_num = tbl_num = fig_num = 0

    while pos < len(rest):
        m = env_pat.search(rest, pos)
        end_plain = m.start() if m else len(rest)
        plain = rest[pos:end_plain].strip()
        if plain:
            for para in re.split(r"\n\s*\n", plain):
                if para.strip():
                    doc.add_paragraph_raw(para.strip(), cite_map, ref_map)
        if not m:
            break

        tok = m.group(0)
        if tok.startswith("\\section"):
            sec_num += 1
            sub_num = 0
            inner, pos = _extract_command_block(rest, m.start(), "section")
            doc.add_paragraph_raw(f"{sec_num}. {inner}", cite_map, ref_map, style="Heading1")
        elif tok.startswith("\\subsection"):
            sub_num += 1
            inner, pos = _extract_command_block(rest, m.start(), "subsection")
            doc.add_paragraph_raw(f"{sec_num}.{sub_num} {inner}", cite_map, ref_map, style="Heading2")
        elif tok.startswith("\\paragraph"):
            inner, pos = _extract_command_block(rest, m.start(), "paragraph")
            doc.add_paragraph_raw(inner, cite_map, ref_map, bold=True, space_after=60)
        else:
            pos = m.end()
            if tok.startswith("\\begin{table}"):
                tbl_num += 1
                cap_idx = tok.find("\\caption{")
                cap = ""
                if cap_idx != -1:
                    cap, _ = _extract_command_block(tok, cap_idx, "caption")
                doc.add_paragraph_raw(f"Table {tbl_num}: {cap}", cite_map, ref_map, bold=True, space_after=60)
                doc.add_table(_parse_tabular(tok), cite_map, ref_map)
            elif tok.startswith("\\begin{figure}"):
                fig_num += 1
                img_m = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", tok)
                cap_idx = tok.find("\\caption{")
                cap = ""
                if cap_idx != -1:
                    cap, _ = _extract_command_block(tok, cap_idx, "caption")
                if img_m:
                    img_path = (tex_path.parent / img_m.group(1)).resolve()
                    doc.add_image(img_path, f"Figure {fig_num}: {cap}", cite_map, ref_map)
            elif tok.startswith("\\begin{algorithm}"):
                cap_idx = tok.find("\\caption{")
                cap = "Algorithm 1"
                if cap_idx != -1:
                    cap, _ = _extract_command_block(tok, cap_idx, "caption")
                doc.add_paragraph_raw(f"Algorithm 1: {cap}", cite_map, ref_map, bold=True, space_after=60)
                alg_m = re.search(r"\\begin\{algorithmic\}.*?\n(.*?)\\end\{algorithmic\}", tok, flags=re.S)
                if alg_m:
                    for line in alg_m.group(1).splitlines():
                        ln = line.strip()
                        if ln:
                            ln = re.sub(r"\\(For|EndFor|If|EndIf|State)\b", lambda mm: mm.group(1).upper() + " " if mm.group(1) in ("For", "If") else "", ln)
                            doc.add_paragraph_raw(f"    {ln.strip()}", cite_map, ref_map, space_after=40)
            elif tok.startswith("\\begin{equation}") or tok.startswith("\\begin{multline}"):
                inner = re.sub(r"\\begin\{(?:equation|multline)\}|\\end\{(?:equation|multline)\}", "", tok)
                doc.add_display_equation(inner)
            elif tok.startswith("\\begin{itemize}") or tok.startswith("\\begin{enumerate}"):
                is_enum = tok.startswith("\\begin{enumerate}")
                items = re.split(r"\\item\s+", tok)[1:]
                for idx_it, it in enumerate(items, start=1):
                    it_raw = re.sub(r"\\end\{(?:itemize|enumerate)\}", "", it).strip()
                    prefix = f"{idx_it}. " if is_enum else "• "
                    doc.add_paragraph_raw(f"{prefix}{it_raw}", cite_map, ref_map, space_after=60)
            elif tok.startswith("\\begin{thebibliography}"):
                doc.add_paragraph_raw("References", style="Heading1")
                refs = re.split(r"\\bibitem\[[^\]]*\]\{([^}]*)\}", tok)[1:]
                for k in range(0, len(refs), 2):
                    val = re.sub(r"\\end\{thebibliography\}", "", refs[k + 1]).strip()
                    doc.add_paragraph_raw(val, cite_map, ref_map, space_after=80)

    doc.save(out_path)
    print(f"Generated {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    convert_tex_to_docx(Path("paper/manuscript_paper1.tex"), Path("paper/manuscript_paper1.docx"))
