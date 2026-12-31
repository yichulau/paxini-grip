#!/usr/bin/env python3
"""Parser-based design-contract linter for Paxini Grip worker quick-start sheets.

Enforces `design-contract.json` (`schemas/frontend-design-contract.schema.json`) using
Python stdlib `html.parser` DOM construction and a deterministic CSS tokenizer/parser
(never naive regex scanning over raw HTML/CSS text).

Checks:
  1. Validates `design-contract.json` against `schemas/frontend-design-contract.schema.json`
     and pins the required worker-sheet set (`docs/quick_start/*.html`,
     `packaging/macos/quick_start/*.html`) against both `frontend_path_patterns` and
     the baseline's `files_scanned` list so sheets cannot be silently dropped.
  2. `undeclared-color` & `unparseable-color` (fail-closed): Every CSS/inline-style/SVG
     colour (including all 148 CSS Color 4 named colours, gradients, `box-shadow`,
     `text-shadow`, `stop-color`, `flood-color`, `lighting-color`, and modern/unknown
     colour functions such as `oklch()`) must parse cleanly and match `tokens.colors`.
  3. `low-contrast-text` & `indeterminate-contrast`: WCAG 2.1 AA text contrast
     (>= 4.5:1 normal, >= 3.0:1 large) for CSS `color`/`fill`/`stroke` rules and SVG
     `<text>` elements evaluated against DOM-inherited backgrounds and SVG backdrop
     geometry (fails closed when background cannot be determined).
  4. `inline-style`: Flags `style="..."` attributes violating `owns_internal_spacing: true`.
  5. `undeclared-font-size` & `min-font-size`: Checks both `font-size` and `font`
     shorthand (`font: 6px sans-serif`, `font: bold 7pt/1.2 Arial`, etc.) against
     `tokens.typography` and the 8pt (10.67px) / 8-unit SVG readability floor.
  6. `undeclared-spacing` & `negative-margin`: Checks `padding*`/`margin*`/`gap`.
  7. `undeclared-radius`: Checks `border-radius` against `tokens.radii`.
  8. `forbidden-overflow-hidden`: Flags `overflow: hidden` that can clip print text.
  9. `external-stylesheet`: Fails closed if a sheet links `<link rel="stylesheet">`
     or uses CSS `@import` for unlinted external stylesheets.
 10. `missing-component-slot`: Verifies canonical sheet component anatomy.
 11. Strict baseline parity: fails closed on any new violation, any increased count,
     OR any stale baseline entry (`baseline_count > current_count`, including resolved
     debt or inflated counts) so the baseline must always shrink as debt is fixed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import fnmatch
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import validate_artifacts  # noqa: E402

MM_TO_PX = 96.0 / 25.4
PT_TO_PX = 96.0 / 72.0
IN_TO_PX = 96.0
CM_TO_PX = 96.0 / 2.54
REM_TO_PX = 16.0

MIN_CSS_FONT_SIZE_PX = 8.0 * PT_TO_PX  # 8pt = 10.67px print legibility floor
MIN_SVG_FONT_SIZE_UNITS = 8.0
PX_TOLERANCE = 0.2

# Pinned worker-sheet globs that MUST remain covered by contract patterns & baseline
PINNED_SHEET_GLOBS: Tuple[str, ...] = (
    "docs/quick_start/*.html",
    "packaging/macos/quick_start/*.html",
)

CSS_COLOR_KEYWORDS_IGNORE = frozenset(
    {
        "none",
        "transparent",
        "currentcolor",
        "inherit",
        "initial",
        "unset",
        "revert",
        "revert-layer",
        "auto",
    }
)

# Full W3C CSS Color Module Level 4 named colours (148 standard names)
CSS_NAMED_COLORS: Dict[str, str] = {
    "aliceblue": "#f0f8ff",
    "antiquewhite": "#faebd7",
    "aqua": "#00ffff",
    "aquamarine": "#7fffd4",
    "azure": "#f0ffff",
    "beige": "#f5f5dc",
    "bisque": "#ffe4c4",
    "black": "#000000",
    "blanchedalmond": "#ffebcd",
    "blue": "#0000ff",
    "blueviolet": "#8a2be2",
    "brown": "#a52a2a",
    "burlywood": "#deb887",
    "cadetblue": "#5f9ea0",
    "chartreuse": "#7fff00",
    "chocolate": "#d2691e",
    "coral": "#ff7f50",
    "cornflowerblue": "#6495ed",
    "cornsilk": "#fff8dc",
    "crimson": "#dc143c",
    "cyan": "#00ffff",
    "darkblue": "#00008b",
    "darkcyan": "#008b8b",
    "darkgoldenrod": "#b8860b",
    "darkgray": "#a9a9a9",
    "darkgreen": "#006400",
    "darkgrey": "#a9a9a9",
    "darkkhaki": "#bdb76b",
    "darkmagenta": "#8b008b",
    "darkolivegreen": "#556b2f",
    "darkorange": "#ff8c00",
    "darkorchid": "#9932cc",
    "darkred": "#8b0000",
    "darksalmon": "#e9967a",
    "darkseagreen": "#8fbc8f",
    "darkslateblue": "#483d8b",
    "darkslategray": "#2f4f4f",
    "darkslategrey": "#2f4f4f",
    "darkturquoise": "#00ced1",
    "darkviolet": "#9400d3",
    "deeppink": "#ff1493",
    "deepskyblue": "#00bfff",
    "dimgray": "#696969",
    "dimgrey": "#696969",
    "dodgerblue": "#1e90ff",
    "firebrick": "#b22222",
    "floralwhite": "#fffaf0",
    "forestgreen": "#228b22",
    "fuchsia": "#ff00ff",
    "gainsboro": "#dcdcdc",
    "ghostwhite": "#f8f8ff",
    "gold": "#ffd700",
    "goldenrod": "#daa520",
    "gray": "#808080",
    "green": "#008000",
    "greenyellow": "#adff2f",
    "grey": "#808080",
    "honeydew": "#f0fff0",
    "hotpink": "#ff69b4",
    "indianred": "#cd5c5c",
    "indigo": "#4b0082",
    "ivory": "#fffff0",
    "khaki": "#f0e68c",
    "lavender": "#e6e6fa",
    "lavenderblush": "#fff0f5",
    "lawngreen": "#7cfc00",
    "lemonchiffon": "#fffacd",
    "lightblue": "#add8e6",
    "lightcoral": "#f08080",
    "lightcyan": "#e0ffff",
    "lightgoldenrodyellow": "#fafad2",
    "lightgray": "#d3d3d3",
    "lightgreen": "#90ee90",
    "lightgrey": "#d3d3d3",
    "lightpink": "#ffb6c1",
    "lightsalmon": "#ffa07a",
    "lightseagreen": "#20b2aa",
    "lightskyblue": "#87cefa",
    "lightslategray": "#778899",
    "lightslategrey": "#778899",
    "lightsteelblue": "#b0c4de",
    "lightyellow": "#ffffe0",
    "lime": "#00ff00",
    "limegreen": "#32cd32",
    "linen": "#faf0e6",
    "magenta": "#ff00ff",
    "maroon": "#800000",
    "mediumaquamarine": "#66cdaa",
    "mediumblue": "#0000cd",
    "mediumorchid": "#ba55d3",
    "mediumpurple": "#9370db",
    "mediumseagreen": "#3cb371",
    "mediumslateblue": "#7b68ee",
    "mediumspringgreen": "#00fa9a",
    "mediumturquoise": "#48d1cc",
    "mediumvioletred": "#c71585",
    "midnightblue": "#191970",
    "mintcream": "#f5fffa",
    "mistyrose": "#ffe4e1",
    "moccasin": "#ffe4b5",
    "navajowhite": "#ffdead",
    "navy": "#000080",
    "oldlace": "#fdf5e6",
    "olive": "#808000",
    "olivedrab": "#6b8e23",
    "orange": "#ffa500",
    "orangered": "#ff4500",
    "orchid": "#da70d6",
    "palegoldenrod": "#eee8aa",
    "palegreen": "#98fb98",
    "paleturquoise": "#afeeee",
    "palevioletred": "#db7093",
    "papayawhip": "#ffefd5",
    "peachpuff": "#ffdab9",
    "peru": "#cd853f",
    "pink": "#ffc0cb",
    "plum": "#dda0dd",
    "powderblue": "#b0e0e6",
    "purple": "#800080",
    "rebeccapurple": "#663399",
    "red": "#ff0000",
    "rosybrown": "#bc8f8f",
    "royalblue": "#4169e1",
    "saddlebrown": "#8b4513",
    "salmon": "#fa8072",
    "sandybrown": "#f4a460",
    "seagreen": "#2e8b57",
    "seashell": "#fff5ee",
    "sienna": "#a0522d",
    "silver": "#c0c0c0",
    "skyblue": "#87ceeb",
    "slateblue": "#6a5acd",
    "slategray": "#708090",
    "slategrey": "#708090",
    "snow": "#fffafa",
    "springgreen": "#00ff7f",
    "steelblue": "#4682b4",
    "tan": "#d2b48c",
    "teal": "#008080",
    "thistle": "#d8bfd8",
    "tomato": "#ff6347",
    "turquoise": "#40e0d0",
    "violet": "#ee82ee",
    "wheat": "#f5deb3",
    "white": "#ffffff",
    "whitesmoke": "#f5f5f5",
    "yellow": "#ffff00",
    "yellowgreen": "#9acd32",
}

PURE_COLOR_PROPERTIES = frozenset(
    {
        "color",
        "background-color",
        "border-color",
        "border-top-color",
        "border-right-color",
        "border-bottom-color",
        "border-left-color",
        "outline-color",
        "fill",
        "stroke",
        "text-decoration-color",
        "stop-color",
        "flood-color",
        "lighting-color",
        "caret-color",
        "accent-color",
        "column-rule-color",
    }
)

SHORTHAND_COLOR_PROPERTIES = frozenset(
    {
        "background",
        "background-image",
        "border",
        "border-top",
        "border-right",
        "border-bottom",
        "border-left",
        "outline",
        "box-shadow",
        "text-shadow",
        "text-decoration",
        "column-rule",
    }
)

SVG_COLOR_ATTRS = ("fill", "stroke", "color", "stop-color", "flood-color", "lighting-color")

NON_COLOR_SHORTHAND_KEYWORDS: Dict[str, frozenset[str]] = {
    "border": frozenset(
        {"none", "hidden", "dotted", "dashed", "solid", "double", "groove", "ridge", "inset", "outset", "thin", "medium", "thick"}
    ),
    "outline": frozenset(
        {"none", "auto", "dotted", "dashed", "solid", "double", "groove", "ridge", "inset", "outset", "thin", "medium", "thick"}
    ),
    "shadow": frozenset({"inset", "none"}),
    "background": frozenset(
        {
            "none",
            "auto",
            "repeat",
            "repeat-x",
            "repeat-y",
            "no-repeat",
            "space",
            "round",
            "scroll",
            "fixed",
            "local",
            "top",
            "bottom",
            "left",
            "right",
            "center",
            "cover",
            "contain",
            "border-box",
            "padding-box",
            "content-box",
            "text",
            "/",
        }
    ),
    "text-decoration": frozenset(
        {"none", "underline", "overline", "line-through", "blink", "solid", "double", "dotted", "dashed", "wavy", "from-font"}
    ),
}

GRADIENT_FUNCTIONS = frozenset(
    {
        "linear-gradient",
        "repeating-linear-gradient",
        "radial-gradient",
        "repeating-radial-gradient",
        "conic-gradient",
        "repeating-conic-gradient",
    }
)

GRADIENT_NON_COLOR_KEYWORDS = frozenset(
    {
        "to",
        "top",
        "bottom",
        "left",
        "right",
        "center",
        "circle",
        "ellipse",
        "at",
        "from",
        "in",
        "srgb",
        "srgb-linear",
        "lab",
        "oklab",
        "lch",
        "oklch",
        "hsl",
        "hwb",
        "shorter",
        "longer",
        "increasing",
        "decreasing",
        "hue",
        "closest-side",
        "closest-corner",
        "farthest-side",
        "farthest-corner",
    }
)

SPACING_PROPERTIES = frozenset(
    {
        "padding",
        "padding-top",
        "padding-right",
        "padding-bottom",
        "padding-left",
        "margin",
        "margin-top",
        "margin-right",
        "margin-bottom",
        "margin-left",
        "gap",
        "row-gap",
        "column-gap",
    }
)

MARGIN_PROPERTIES = frozenset(
    {"margin", "margin-top", "margin-right", "margin-bottom", "margin-left"}
)

SVG_NON_TEXT_SHAPES = frozenset(
    {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "stop", "svg"}
)

FONT_STYLE_OR_VARIANT_KEYWORDS = frozenset(
    {
        "normal",
        "italic",
        "oblique",
        "small-caps",
        "bold",
        "bolder",
        "lighter",
        "ultra-condensed",
        "extra-condensed",
        "condensed",
        "semi-condensed",
        "semi-expanded",
        "expanded",
        "extra-expanded",
        "ultra-expanded",
    }
)

FONT_SYSTEM_KEYWORDS = frozenset(
    {"caption", "icon", "menu", "message-box", "small-caption", "status-bar", "inherit", "initial", "unset"}
)

FONT_SIZE_KEYWORDS = frozenset(
    {"xx-small", "x-small", "small", "medium", "large", "x-large", "xx-large", "xxx-large", "smaller", "larger"}
)

VOID_HTML_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_LEN_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))(px|pt|mm|cm|in|rem|em|%|vw|vh|vmin|vmax|ch|ex|q)$", re.IGNORECASE)
_ANGLE_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(deg|rad|grad|turn)$", re.IGNORECASE)
_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")
_TRANSLATE_RE = re.compile(r"translate\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)")
_SCALE_RE = re.compile(r"scale\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)")
_SIMPLE_SEL_RE = re.compile(r"^(?:([a-zA-Z*][a-zA-Z0-9_-]*))?((?:[#.][a-zA-Z0-9_-]+)*)$")


@dataclass
class CSSDeclaration:
    prop: str
    value: str
    tokens: List[str]
    line: int = 0


@dataclass
class CSSRule:
    selectors: List[str]
    declarations: List[CSSDeclaration]
    at_rule: Optional[str] = None
    line: int = 0
    is_import: bool = False


@dataclass
class DOMNode:
    tag: str
    attrs: Dict[str, str]
    line: int
    parent: Optional["DOMNode"] = None
    children: List["DOMNode"] = field(default_factory=list)
    text_parts: List[str] = field(default_factory=list)
    text_start_line: Optional[int] = None

    @property
    def classes(self) -> List[str]:
        raw = self.attrs.get("class", "")
        return [c for c in raw.split() if c]

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    def selector_label(self) -> str:
        label = self.tag
        if self.attrs.get("id"):
            label += f"#{self.attrs['id']}"
        elif self.classes:
            label += "." + ".".join(self.classes)
        return label


@dataclass(frozen=True)
class Violation:
    file: str
    rule: str
    selector: str
    detail: str
    line: int = 0

    def fingerprint(self) -> Tuple[str, str, str, str]:
        return (self.file, self.rule, self.selector, self.detail)


class _DOMBuilder(HTMLParser):
    """Real HTML/SVG DOM parser preserving source line numbers and ignoring comments."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = DOMNode(tag="#document", attrs={}, line=1)
        self._stack: List[DOMNode] = [self.root]

    def _push(self, tag: str, attrs: List[Tuple[str, Optional[str]]], self_closing: bool) -> None:
        line, _ = self.getpos()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        node = DOMNode(tag=tag.lower(), attrs=attr_map, line=line, parent=self._stack[-1])
        self._stack[-1].children.append(node)
        if not self_closing and node.tag not in VOID_HTML_TAGS:
            self._stack.append(node)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self._push(tag, attrs, self_closing=False)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self._push(tag, attrs, self_closing=True)

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        for idx in range(len(self._stack) - 1, 0, -1):
            if self._stack[idx].tag == low:
                del self._stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        if self._stack:
            cur = self._stack[-1]
            if cur.text_start_line is None:
                cur.text_start_line = self.getpos()[0]
            cur.text_parts.append(data)


def parse_html_dom(source: str) -> DOMNode:
    parser = _DOMBuilder()
    parser.feed(source)
    parser.close()
    return parser.root


# ---------------------------------------------------------------------------
# Deterministic CSS Tokenizer & Parser (stdlib only, line-accurate)
# ---------------------------------------------------------------------------

def _strip_css_comments(css: str) -> str:
    """Remove /* ... */ comments while preserving newlines and respecting quoted CSS strings."""
    out: List[str] = []
    i = 0
    n = len(css)
    quote: Optional[str] = None
    while i < n:
        ch = css[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(css[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and css[i + 1] == "*":
            i += 2
            while i + 1 < n and not (css[i] == "*" and css[i + 1] == "/"):
                if css[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2 if i + 1 < n else 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_with_offsets(text: str, delimiter: str) -> List[Tuple[str, int]]:
    """Split text by delimiter outside quotes/parens/brackets, returning `(chunk, start_offset)`."""
    parts: List[Tuple[str, int]] = []
    buf: List[str] = []
    chunk_start = 0
    depth_paren = 0
    depth_bracket = 0
    quote: Optional[str] = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth_paren += 1
            buf.append(ch)
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
            buf.append(ch)
        elif ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
            buf.append(ch)
        elif ch == delimiter and depth_paren == 0 and depth_bracket == 0:
            parts.append(("".join(buf), chunk_start))
            buf = []
            chunk_start = i + 1
        else:
            buf.append(ch)
        i += 1
    if buf:
        parts.append(("".join(buf), chunk_start))
    return parts


def _split_top_level(text: str, delimiter: str) -> List[str]:
    return [chunk for chunk, _ in _split_top_level_with_offsets(text, delimiter)]


def _tokenize_css_value(value: str) -> List[str]:
    """Split a CSS declaration value into whitespace-separated tokens, keeping functions/strings intact."""
    tokens: List[str] = []
    buf: List[str] = []
    depth = 0
    quote: Optional[str] = None
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(value[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch.isspace() and depth == 0:
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        tokens.append("".join(buf))
    return tokens


def parse_css_declarations(block: str, base_line: int = 1) -> List[CSSDeclaration]:
    cleaned = _strip_css_comments(block)
    decls: List[CSSDeclaration] = []
    for raw, offset in _split_top_level_with_offsets(cleaned, ";"):
        leading_ws = len(raw) - len(raw.lstrip())
        chunk = raw.strip()
        if not chunk:
            continue
        colon = chunk.find(":")
        if colon <= 0:
            continue
        prop = chunk[:colon].strip().lower()
        val = chunk[colon + 1 :].strip()
        if val.lower().endswith("!important"):
            val = val[:-10].strip()
        if not prop or not val:
            continue
        decl_line = base_line + cleaned[: offset + leading_ws].count("\n")
        decls.append(
            CSSDeclaration(prop=prop, value=val, tokens=_tokenize_css_value(val), line=decl_line)
        )
    return decls


def parse_css_stylesheet(
    css: str,
    *,
    at_rule: Optional[str] = None,
    base_line: int = 1,
) -> List[CSSRule]:
    """Parse a CSS stylesheet into line-accurate CSSRule objects (supports nested @media/@supports & @import)."""
    cleaned = _strip_css_comments(css)
    rules: List[CSSRule] = []
    i = 0
    n = len(cleaned)
    while i < n:
        while i < n and cleaned[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        rule_line = base_line + cleaned[:start].count("\n")
        quote: Optional[str] = None
        depth_paren = 0
        while i < n:
            ch = cleaned[i]
            if quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren = max(0, depth_paren - 1)
            elif ch in ("{", ";") and depth_paren == 0:
                break
            i += 1
        prelude = " ".join(cleaned[start:i].split())
        if i >= n:
            break
        if cleaned[i] == ";":
            i += 1
            if prelude.lower().startswith("@import"):
                rules.append(
                    CSSRule(
                        selectors=[prelude],
                        declarations=[],
                        at_rule="@import",
                        line=rule_line,
                        is_import=True,
                    )
                )
            continue
        # Match balanced '{ ... }'
        i += 1
        body_start = i
        body_base_line = base_line + cleaned[:body_start].count("\n")
        brace_depth = 1
        quote = None
        while i < n and brace_depth > 0:
            ch = cleaned[i]
            if quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    break
            i += 1
        body = cleaned[body_start:i]
        i += 1  # consume closing '}'
        if not prelude:
            continue
        if prelude.startswith("@"):
            lower_p = prelude.lower()
            if lower_p.startswith(("@media", "@supports", "@layer")):
                rules.extend(parse_css_stylesheet(body, at_rule=prelude, base_line=body_base_line))
            else:
                rules.append(
                    CSSRule(
                        selectors=[prelude],
                        declarations=parse_css_declarations(body, base_line=body_base_line),
                        at_rule=prelude,
                        line=rule_line,
                    )
                )
        else:
            selectors = [" ".join(s.split()) for s in _split_top_level(prelude, ",") if s.strip()]
            rules.append(
                CSSRule(
                    selectors=selectors,
                    declarations=parse_css_declarations(body, base_line=body_base_line),
                    at_rule=at_rule,
                    line=rule_line,
                )
            )
    return rules


# ---------------------------------------------------------------------------
# Color Parsing (Fail-Closed) & WCAG 2.1 Contrast Utilities
# ---------------------------------------------------------------------------

def _clamp_byte(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _hsl_to_rgb(h_deg: float, s: float, l: float) -> Tuple[int, int, int]:
    h = (h_deg % 360.0) / 360.0
    c = (1.0 - abs(2.0 * l - 1.0)) * s
    x = c * (1.0 - abs((h * 6.0) % 2.0 - 1.0))
    m = l - c / 2.0
    sector = int(h * 6.0) % 6
    if sector == 0:
        r1, g1, b1 = c, x, 0.0
    elif sector == 1:
        r1, g1, b1 = x, c, 0.0
    elif sector == 2:
        r1, g1, b1 = 0.0, c, x
    elif sector == 3:
        r1, g1, b1 = 0.0, x, c
    elif sector == 4:
        r1, g1, b1 = x, 0.0, c
    else:
        r1, g1, b1 = c, 0.0, x
    return (_clamp_byte((r1 + m) * 255), _clamp_byte((g1 + m) * 255), _clamp_byte((b1 + m) * 255))


def normalize_color(token: str) -> Optional[str]:
    """Parse a CSS/SVG color token to canonical lowercase `#rrggbb` (or None if not parseable)."""
    t = token.strip().lower()
    if not t or t in CSS_COLOR_KEYWORDS_IGNORE:
        return None

    m_hex = _HEX_RE.match(t)
    if m_hex:
        digits = m_hex.group(1)
        if len(digits) == 3:
            return "#" + "".join(ch * 2 for ch in digits)
        if len(digits) == 4:
            return "#" + "".join(ch * 2 for ch in digits[:3])
        if len(digits) in (6, 8):
            return "#" + digits[:6]

    if t in CSS_NAMED_COLORS:
        return CSS_NAMED_COLORS[t]

    if (t.startswith("rgb(") or t.startswith("rgba(")) and t.endswith(")"):
        inner = t[t.find("(") + 1 : -1].replace("/", " ")
        parts = [p for p in re.split(r"[\s,]+", inner.strip()) if p]
        if len(parts) in (3, 4):
            try:
                rgb: List[int] = []
                for p in parts[:3]:
                    if p.endswith("%"):
                        rgb.append(_clamp_byte(float(p[:-1]) * 2.55))
                    else:
                        rgb.append(_clamp_byte(float(p)))
                if len(parts) == 4:
                    alpha_str = parts[3]
                    _ = float(alpha_str[:-1]) if alpha_str.endswith("%") else float(alpha_str)
                return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            except ValueError:
                return None

    if (t.startswith("hsl(") or t.startswith("hsla(")) and t.endswith(")"):
        inner = t[t.find("(") + 1 : -1].replace("/", " ")
        parts = [p for p in re.split(r"[\s,]+", inner.strip()) if p]
        if len(parts) in (3, 4):
            try:
                h_str = parts[0]
                for unit in ("deg", "grad", "rad", "turn"):
                    if h_str.endswith(unit):
                        raw_h = float(h_str[: -len(unit)])
                        if unit == "turn":
                            h = raw_h * 360.0
                        elif unit == "grad":
                            h = raw_h * 0.9
                        elif unit == "rad":
                            h = raw_h * 57.29577951308232
                        else:
                            h = raw_h
                        break
                else:
                    h = float(h_str)
                if not (parts[1].endswith("%") and parts[2].endswith("%")):
                    return None
                s = float(parts[1][:-1]) / 100.0
                l = float(parts[2][:-1]) / 100.0
                if len(parts) == 4:
                    alpha_str = parts[3]
                    _ = float(alpha_str[:-1]) if alpha_str.endswith("%") else float(alpha_str)
                r, g, b = _hsl_to_rgb(h, s, l)
                return f"#{r:02x}{g:02x}{b:02x}"
            except ValueError:
                return None

    return None


def _is_numeric_or_length_or_angle(token: str) -> bool:
    t = token.strip().lower()
    if t == "0":
        return True
    return bool(_LEN_RE.match(t) or _ANGLE_RE.match(t) or _NUM_RE.match(t))


def _extract_gradient_colors(func_token: str) -> Tuple[List[str], List[str]]:
    """Parse colour stops inside a CSS gradient function, returning `(parsed_colors, unparseable)`."""
    parsed: List[str] = []
    unparseable: List[str] = []
    lpar = func_token.find("(")
    if lpar < 0 or not func_token.endswith(")"):
        return ([], [func_token])
    inner = func_token[lpar + 1 : -1].strip()
    if not inner:
        return ([], [func_token])
    for arg in _split_top_level(inner, ","):
        for subtok in _tokenize_css_value(arg.strip()):
            low = subtok.strip().lower()
            if not low or low in CSS_COLOR_KEYWORDS_IGNORE or low in GRADIENT_NON_COLOR_KEYWORDS:
                continue
            if _is_numeric_or_length_or_angle(low):
                continue
            col = normalize_color(subtok)
            if col is not None:
                parsed.append(col)
            else:
                unparseable.append(subtok)
    if not parsed and not unparseable:
        unparseable.append(func_token)
    return (parsed, unparseable)


def _shorthand_keyword_set(prop: str) -> frozenset[str]:
    if prop.startswith("border") or prop == "column-rule":
        return NON_COLOR_SHORTHAND_KEYWORDS["border"]
    if prop == "outline":
        return NON_COLOR_SHORTHAND_KEYWORDS["outline"]
    if prop in ("box-shadow", "text-shadow"):
        return NON_COLOR_SHORTHAND_KEYWORDS["shadow"]
    if prop in ("background", "background-image"):
        return NON_COLOR_SHORTHAND_KEYWORDS["background"]
    if prop == "text-decoration":
        return NON_COLOR_SHORTHAND_KEYWORDS["text-decoration"]
    return frozenset()


def inspect_declaration_colors(decl: CSSDeclaration) -> Tuple[List[str], List[str], bool]:
    """Extract colours from a CSS declaration fail-closed.

    Returns `(parsed_hex_colors, unparseable_tokens, has_gradient_or_image)`.
    """
    prop = decl.prop
    if prop not in PURE_COLOR_PROPERTIES and prop not in SHORTHAND_COLOR_PROPERTIES:
        return ([], [], False)

    parsed: List[str] = []
    unparseable: List[str] = []
    has_non_solid_bg = False

    if prop in PURE_COLOR_PROPERTIES:
        # Handle comma-separated or multi-value pure color properties (e.g. border-color: #111 #fff)
        for segment in _split_top_level(decl.value, ","):
            for tok in _tokenize_css_value(segment.strip()):
                low = tok.strip().lower()
                if not low or low in CSS_COLOR_KEYWORDS_IGNORE:
                    continue
                col = normalize_color(tok)
                if col is not None:
                    parsed.append(col)
                else:
                    unparseable.append(tok)
        return (parsed, unparseable, False)

    # Shorthand color properties (background, border*, outline, box-shadow, text-shadow, etc.)
    allowed_kw = _shorthand_keyword_set(prop)
    for layer in _split_top_level(decl.value, ","):
        for tok in _tokenize_css_value(layer.strip()):
            low = tok.strip().lower()
            if not low or low in CSS_COLOR_KEYWORDS_IGNORE or low in allowed_kw:
                continue
            if _is_numeric_or_length_or_angle(low):
                continue
            # Support `10px/20px` background position/size slash notation
            if "/" in low and not low.startswith(("rgb", "hsl", "oklch", "oklab", "lab", "lch", "hwb", "color")):
                slash_parts = [p for p in low.split("/") if p]
                if slash_parts and all(_is_numeric_or_length_or_angle(p) or p in allowed_kw for p in slash_parts):
                    continue
            lpar = low.find("(")
            if lpar > 0 and low.endswith(")"):
                fn_name = low[:lpar]
                if fn_name in GRADIENT_FUNCTIONS:
                    has_non_solid_bg = True
                    g_parsed, g_unparseable = _extract_gradient_colors(tok)
                    parsed.extend(g_parsed)
                    unparseable.extend(g_unparseable)
                    continue
                if fn_name == "url" and prop in ("background", "background-image"):
                    has_non_solid_bg = True
                    unparseable.append(tok)
                    continue
            col = normalize_color(tok)
            if col is not None:
                parsed.append(col)
            else:
                unparseable.append(tok)
    return (parsed, unparseable, has_non_solid_bg)


def _relative_luminance(hex_color: str) -> float:
    r = int(hex_color[1:3], 16) / 255.0
    g = int(hex_color[3:5], 16) / 255.0
    b = int(hex_color[5:7], 16) / 255.0

    def _chan(u: float) -> float:
        return u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4

    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def parse_length_px(token: str) -> Optional[Tuple[float, str]]:
    """Return `(px_value, normalized_css_token)` for a CSS length, or None if not a length."""
    t = token.strip().lower()
    if t == "0":
        return (0.0, "0")
    m = _LEN_RE.match(t)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "px":
        return (val, t)
    if unit == "pt":
        return (val * PT_TO_PX, t)
    if unit == "mm":
        return (val * MM_TO_PX, t)
    if unit == "cm":
        return (val * CM_TO_PX, t)
    if unit == "in":
        return (val * IN_TO_PX, t)
    if unit in ("rem", "em"):
        return (val * REM_TO_PX, t)
    return None


def _is_large_text(font_size_px: float, font_weight: int) -> bool:
    """WCAG 2.1 large text: >= 18pt (24px) regular, or >= 14pt (18.67px) bold (>= 700)."""
    if font_size_px >= 24.0 - 1e-6:
        return True
    if font_weight >= 700 and font_size_px >= (14.0 * PT_TO_PX) - 1e-6:
        return True
    return False


def _parse_font_weight(raw: Optional[str]) -> int:
    if not raw:
        return 400
    s = raw.strip().lower()
    if s == "bold":
        return 700
    if s == "normal":
        return 400
    try:
        return int(float(s))
    except ValueError:
        return 400


def _parse_font_shorthand(tokens: Sequence[str]) -> Tuple[Optional[Tuple[float, str]], Optional[int], Optional[str]]:
    """Parse CSS `font` shorthand tokens into `((px, css_tok), weight_or_None, keyword_size_or_None)`."""
    if not tokens:
        return (None, None, None)
    if len(tokens) == 1 and tokens[0].strip().lower() in FONT_SYSTEM_KEYWORDS:
        return (None, None, None)
    weight: Optional[int] = None
    for tok in tokens:
        raw = tok.strip()
        low = raw.lower()
        size_part = low.split("/", 1)[0]
        parsed = parse_length_px(size_part)
        if parsed is not None:
            return (parsed, weight, None)
        if size_part in FONT_SIZE_KEYWORDS:
            return (None, weight, size_part)
        if low in ("bold", "bolder"):
            weight = 700
        elif _NUM_RE.match(low):
            try:
                num = int(float(low))
                if 100 <= num <= 1000:
                    weight = num
            except ValueError:
                pass
        elif low in FONT_STYLE_OR_VARIANT_KEYWORDS:
            continue
        else:
            break
    return (None, weight, None)


# ---------------------------------------------------------------------------
# Lightweight CSS Selector Matcher (for DOM-inherited backgrounds & styles)
# ---------------------------------------------------------------------------

def _matches_simple_selector(node: DOMNode, simple: str) -> bool:
    if node.tag == "#document":
        return False
    # Strip pseudo-classes/elements (e.g., :hover, ::before) for static structure matching
    base = simple.split(":", 1)[0]
    if not base:
        return False
    m = _SIMPLE_SEL_RE.match(base)
    if not m:
        return False
    tag_part, rest = m.group(1), m.group(2)
    if tag_part and tag_part != "*" and node.tag != tag_part.lower():
        return False
    if rest:
        for seg in re.findall(r"[#.][a-zA-Z0-9_-]+", rest):
            if seg.startswith("#"):
                if node.attrs.get("id") != seg[1:]:
                    return False
            elif seg.startswith("."):
                if seg[1:] not in node.classes:
                    return False
    return True


def _parse_selector_chain(selector: str) -> Optional[List[Tuple[Optional[str], str]]]:
    """Parse selector into list of `(combinator_before, simple_selector)` pairs, or None if unsupported."""
    # Normalize spaces around combinators `>`, `+`, `~`
    norm = re.sub(r"\s*([>+~])\s*", r" \1 ", selector.strip())
    parts = norm.split()
    if not parts:
        return None
    chain: List[Tuple[Optional[str], str]] = []
    comb: Optional[str] = None
    for part in parts:
        if part in (">", "+", "~"):
            comb = part
        else:
            if comb is None and chain:
                comb = " "
            chain.append((comb, part))
            comb = None
    return chain


def _prev_element_sibling(node: DOMNode) -> Optional[DOMNode]:
    if node.parent is None:
        return None
    siblings = node.parent.children
    for idx, sib in enumerate(siblings):
        if sib is node:
            return siblings[idx - 1] if idx > 0 else None
    return None


def selector_matches_node(node: DOMNode, selector: str) -> bool:
    """Return True if a CSS selector matches the given DOMNode."""
    if selector.startswith("@"):
        return False
    chain = _parse_selector_chain(selector)
    if not chain:
        return False

    def _match_at(cur: DOMNode, idx: int) -> bool:
        comb, simple = chain[idx]
        if not _matches_simple_selector(cur, simple):
            return False
        if idx == 0:
            return True
        if comb == ">":
            return cur.parent is not None and _match_at(cur.parent, idx - 1)
        if comb == "+":
            prev = _prev_element_sibling(cur)
            return prev is not None and _match_at(prev, idx - 1)
        if comb == "~":
            prev = _prev_element_sibling(cur)
            while prev is not None:
                if _match_at(prev, idx - 1):
                    return True
                prev = _prev_element_sibling(prev)
            return False
        # Descendant combinator " "
        anc = cur.parent
        while anc is not None and anc.tag != "#document":
            if _match_at(anc, idx - 1):
                return True
            anc = anc.parent
        return False

    return _match_at(node, len(chain) - 1)


def _selector_targets_non_text_svg_shape_only(selector: str) -> bool:
    chain = _parse_selector_chain(selector)
    if not chain:
        return False
    last_simple = chain[-1][1].split(":", 1)[0]
    m = _SIMPLE_SEL_RE.match(last_simple)
    if not m:
        return False
    tag_part = (m.group(1) or "").lower()
    return tag_part in SVG_NON_TEXT_SHAPES


# ---------------------------------------------------------------------------
# Contract Token Index
# ---------------------------------------------------------------------------

@dataclass
class ContractTokens:
    colors: set[str]
    spacing_css: set[str]
    spacing_px: List[float]
    font_sizes_px: List[float]
    radii: set[str]
    baseline_file: str


def load_contract_tokens(contract: Dict[str, Any]) -> ContractTokens:
    tokens = contract["tokens"]
    colors: set[str] = set()
    for entry in tokens["colors"].values():
        norm = normalize_color(entry["value"])
        if norm:
            colors.add(norm)

    spacing_css: set[str] = set()
    spacing_px: List[float] = []
    for entry in tokens["spacing"].values():
        spacing_css.add(entry["css_value"].strip().lower())
        spacing_px.append(float(entry["value_px"]))

    font_sizes_px = [float(entry["font_size_px"]) for entry in tokens["typography"].values()]

    radii: set[str] = set()
    for raw_r in tokens.get("radii", {}).values():
        radii.add(str(raw_r).strip().lower())

    baseline_file = str(contract["lint_policy"]["baseline_file"])
    return ContractTokens(
        colors=colors,
        spacing_css=spacing_css,
        spacing_px=spacing_px,
        font_sizes_px=font_sizes_px,
        radii=radii,
        baseline_file=baseline_file,
    )


def _matches_px_scale(val_px: float, scale: Sequence[float]) -> bool:
    return any(abs(val_px - target) <= PX_TOLERANCE for target in scale)


# ---------------------------------------------------------------------------
# Sheet Linter (HTML DOM + CSS + SVG Geometry Contrast)
# ---------------------------------------------------------------------------

def _iter_dom(node: DOMNode) -> Iterable[DOMNode]:
    yield node
    for child in node.children:
        yield from _iter_dom(child)


def _compute_node_styles(
    all_nodes: Sequence[DOMNode],
    stylesheet_rules: Sequence[CSSRule],
) -> Dict[int, Dict[str, Any]]:
    """Compute resolved background/color/fill/font-size/font-weight per DOM node from CSS + inline styles."""
    styles: Dict[int, Dict[str, Any]] = {}
    for node in all_nodes:
        st: Dict[str, Any] = {
            "background": None,
            "background_indeterminate": False,
            "color": None,
            "fill": None,
            "font_size_px": None,
            "font_weight": None,
        }
        for rule in stylesheet_rules:
            if rule.at_rule is not None and rule.at_rule.lower().startswith("@page"):
                continue
            if any(selector_matches_node(node, sel) for sel in rule.selectors):
                _apply_decls_to_style_map(st, rule.declarations)
        if "style" in node.attrs and node.attrs["style"].strip():
            _apply_decls_to_style_map(st, parse_css_declarations(node.attrs["style"], base_line=node.line))
        styles[id(node)] = st
    return styles


def _apply_decls_to_style_map(st: Dict[str, Any], decls: Sequence[CSSDeclaration]) -> None:
    for decl in decls:
        if decl.prop in ("background", "background-color", "background-image"):
            cols, unparseable, non_solid = inspect_declaration_colors(decl)
            if non_solid or unparseable:
                st["background"] = None
                st["background_indeterminate"] = True
            elif cols:
                st["background"] = cols[0]
                st["background_indeterminate"] = False
        elif decl.prop == "color":
            cols, _, _ = inspect_declaration_colors(decl)
            if cols:
                st["color"] = cols[0]
        elif decl.prop == "fill":
            cols, _, _ = inspect_declaration_colors(decl)
            if cols:
                st["fill"] = cols[0]
        elif decl.prop == "font-size" and decl.tokens:
            parsed = parse_length_px(decl.tokens[0])
            if parsed is not None:
                st["font_size_px"] = parsed[0]
        elif decl.prop == "font":
            parsed, weight, _ = _parse_font_shorthand(decl.tokens)
            if parsed is not None:
                st["font_size_px"] = parsed[0]
            if weight is not None:
                st["font_weight"] = weight
        elif decl.prop == "font-weight":
            st["font_weight"] = _parse_font_weight(decl.value)


def _resolve_inherited_background(
    node: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
) -> Tuple[Optional[str], bool]:
    """Walk up DOM ancestors to find the effective solid background colour.

    Returns `(bg_hex_or_None, is_indeterminate)`.
    """
    cur: Optional[DOMNode] = node
    while cur is not None and cur.tag != "#document":
        st = node_styles.get(id(cur))
        if st:
            if st["background_indeterminate"]:
                return (None, True)
            if st["background"] is not None:
                return (st["background"], False)
        cur = cur.parent
    return (None, True)


def _resolve_inherited_font(
    node: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
) -> Tuple[float, int]:
    size_px: Optional[float] = None
    weight: Optional[int] = None
    cur: Optional[DOMNode] = node
    while cur is not None and cur.tag != "#document":
        st = node_styles.get(id(cur))
        if st:
            if size_px is None and st["font_size_px"] is not None:
                size_px = st["font_size_px"]
            if weight is None and st["font_weight"] is not None:
                weight = st["font_weight"]
        cur = cur.parent
    return (size_px if size_px is not None else 10.0 * PT_TO_PX, weight if weight is not None else 400)


def _lint_declarations(
    *,
    rel_file: str,
    selector: str,
    decls: Sequence[CSSDeclaration],
    tokens: ContractTokens,
    default_line: int,
    matched_nodes: Sequence[DOMNode],
    node_styles: Dict[int, Dict[str, Any]],
    is_inline: bool,
    violations: List[Violation],
) -> None:
    fg_entries: List[Tuple[str, str, int]] = []  # (prop, hex, line)
    bg_color: Optional[str] = None
    bg_indeterminate = False
    font_size_px: Optional[float] = None
    font_weight: Optional[int] = None

    for decl in decls:
        dline = decl.line or default_line

        # 1. Fail-closed color token compliance
        if decl.prop in PURE_COLOR_PROPERTIES or decl.prop in SHORTHAND_COLOR_PROPERTIES:
            cols, unparseable, non_solid = inspect_declaration_colors(decl)
            for bad_tok in unparseable:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unparseable-color",
                        selector=selector,
                        detail=f"{decl.prop}: {bad_tok}",
                        line=dline,
                    )
                )
            for color_hex in cols:
                if color_hex not in tokens.colors:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-color",
                            selector=selector,
                            detail=f"{decl.prop}: {color_hex}",
                            line=dline,
                        )
                    )
            if decl.prop == "color" and cols:
                fg_entries.append(("color", cols[0], dline))
            elif decl.prop in ("fill", "stroke") and cols and not _selector_targets_non_text_svg_shape_only(selector):
                fg_entries.append((decl.prop, cols[0], dline))
            elif decl.prop in ("background", "background-color", "background-image"):
                if non_solid or unparseable:
                    bg_color = None
                    bg_indeterminate = True
                elif cols:
                    bg_color = cols[0]
                    bg_indeterminate = False

        # 2. Font size & shorthand + minimum readability floor
        if decl.prop == "font-size" and decl.tokens:
            raw_tok = decl.tokens[0].strip().lower()
            if raw_tok not in ("inherit", "initial", "unset"):
                parsed = parse_length_px(raw_tok)
                if parsed is not None:
                    px, css_tok = parsed
                    font_size_px = px
                    if not _matches_px_scale(px, tokens.font_sizes_px):
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="undeclared-font-size",
                                selector=selector,
                                detail=f"font-size: {css_tok} ({px:.2f}px)",
                                line=dline,
                            )
                        )
                    if px < MIN_CSS_FONT_SIZE_PX - 1e-6:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=selector,
                                detail=f"font-size: {css_tok} ({px:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px / 8pt)",
                                line=dline,
                            )
                        )
                else:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-font-size",
                            selector=selector,
                            detail=f"font-size: {raw_tok}",
                            line=dline,
                        )
                    )
        elif decl.prop == "font":
            parsed, sh_weight, kw_size = _parse_font_shorthand(decl.tokens)
            if sh_weight is not None:
                font_weight = sh_weight
            if parsed is not None:
                px, css_tok = parsed
                font_size_px = px
                if not _matches_px_scale(px, tokens.font_sizes_px):
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-font-size",
                            selector=selector,
                            detail=f"font: {css_tok} ({px:.2f}px)",
                            line=dline,
                        )
                    )
                if px < MIN_CSS_FONT_SIZE_PX - 1e-6:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="min-font-size",
                            selector=selector,
                            detail=f"font: {css_tok} ({px:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px / 8pt)",
                            line=dline,
                        )
                    )
            elif kw_size is not None:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="undeclared-font-size",
                        selector=selector,
                        detail=f"font: {kw_size}",
                        line=dline,
                    )
                )
        elif decl.prop == "font-weight":
            font_weight = _parse_font_weight(decl.value)

        # 3. Spacing tokens & negative margin guard
        if decl.prop in SPACING_PROPERTIES:
            for tok in decl.tokens:
                low = tok.strip().lower()
                if low in ("0", "auto", "inherit", "initial", "unset"):
                    continue
                parsed = parse_length_px(low)
                if parsed is None:
                    continue
                px, css_tok = parsed
                if decl.prop in MARGIN_PROPERTIES and px < 0:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="negative-margin",
                            selector=selector,
                            detail=f"{decl.prop}: {css_tok}",
                            line=dline,
                        )
                    )
                    continue
                if css_tok not in tokens.spacing_css and not _matches_px_scale(px, tokens.spacing_px):
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-spacing",
                            selector=selector,
                            detail=f"{decl.prop}: {css_tok} ({px:.2f}px)",
                            line=dline,
                        )
                    )

        # 4. Border-radius tokens
        if decl.prop == "border-radius" and tokens.radii:
            for tok in decl.tokens:
                low = tok.strip().lower()
                if low in ("0", "/"):
                    continue
                if low not in tokens.radii:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-radius",
                            selector=selector,
                            detail=f"border-radius: {low}",
                            line=dline,
                        )
                    )

        # 5. Overflow hidden on print page / card boxes (can silently clip content)
        if decl.prop in ("overflow", "overflow-x", "overflow-y") and "hidden" in [
            t.lower() for t in decl.tokens
        ]:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="forbidden-overflow-hidden",
                    selector=selector,
                    detail=f"{decl.prop}: {decl.value}",
                    line=dline,
                )
            )

    # 6. WCAG AA text contrast on CSS rule (DOM-inherited background, fail-closed if indeterminate)
    for fg_prop, fg_hex, fg_line in fg_entries:
        if bg_color is not None:
            eff_size = font_size_px if font_size_px is not None else (10.0 * PT_TO_PX)
            eff_weight = font_weight if font_weight is not None else 400
            required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
            ratio = contrast_ratio(fg_hex, bg_color)
            if ratio < required_ratio:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="low-contrast-text",
                        selector=selector,
                        detail=f"{fg_hex} on {bg_color} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                        line=fg_line,
                    )
                )
            continue

        if bg_indeterminate:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="indeterminate-contrast",
                    selector=selector,
                    detail=f"{fg_prop}: {fg_hex} over non-solid/unparseable background",
                    line=fg_line,
                )
            )
            continue

        if matched_nodes:
            # Evaluate against the real DOM-inherited background of every matched node (deduped per rule)
            reported_pairs: set[Tuple[str, str]] = set()
            for mnode in matched_nodes:
                if fg_prop == "fill" and mnode.tag in SVG_NON_TEXT_SHAPES:
                    continue
                eff_bg, is_indet = _resolve_inherited_background(mnode, node_styles)
                if is_indet or eff_bg is None:
                    key = ("indet", fg_hex)
                    if key not in reported_pairs:
                        reported_pairs.add(key)
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="indeterminate-contrast",
                                selector=selector,
                                detail=f"{fg_prop}: {fg_hex} has indeterminate inherited background",
                                line=fg_line,
                            )
                        )
                    continue
                inh_size, inh_weight = _resolve_inherited_font(mnode, node_styles)
                eff_size = font_size_px if font_size_px is not None else inh_size
                eff_weight = font_weight if font_weight is not None else inh_weight
                required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
                ratio = contrast_ratio(fg_hex, eff_bg)
                if ratio < required_ratio:
                    key = (fg_hex, eff_bg)
                    if key not in reported_pairs:
                        reported_pairs.add(key)
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="low-contrast-text",
                                selector=selector,
                                detail=f"{fg_hex} on {eff_bg} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                                line=fg_line,
                            )
                        )
        elif not is_inline:
            # Unmatched CSS rule declaring text color/fill with no local background: fail closed!
            eff_size = font_size_px if font_size_px is not None else (10.0 * PT_TO_PX)
            eff_weight = font_weight if font_weight is not None else 400
            required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
            ratio_vs_white = contrast_ratio(fg_hex, "#ffffff")
            if ratio_vs_white < required_ratio:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="low-contrast-text",
                        selector=selector,
                        detail=f"{fg_hex} on #ffffff ({ratio_vs_white:.2f}:1 < {required_ratio:.1f}:1)",
                        line=fg_line,
                    )
                )
            else:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="indeterminate-contrast",
                        selector=selector,
                        detail=f"{fg_prop}: {fg_hex} selector matches no DOM element to verify background",
                        line=fg_line,
                    )
                )


def _parse_svg_transform(raw: str) -> Tuple[float, float, float, float]:
    """Return `(tx, ty, sx, sy)` from simple translate/scale SVG transform attributes."""
    tx, ty, sx, sy = 0.0, 0.0, 1.0, 1.0
    m_tr = _TRANSLATE_RE.search(raw)
    if m_tr:
        tx = float(m_tr.group(1))
        ty = float(m_tr.group(2)) if m_tr.group(2) is not None else 0.0
    m_sc = _SCALE_RE.search(raw)
    if m_sc:
        sx = float(m_sc.group(1))
        sy = float(m_sc.group(2)) if m_sc.group(2) is not None else sx
    return (tx, ty, sx, sy)


def _float_attr(node: DOMNode, name: str, default: float = 0.0) -> float:
    raw = node.attrs.get(name, "").strip()
    if not raw or not _NUM_RE.match(raw):
        return default
    return float(raw)


def _lint_svg_subtree(
    *,
    rel_file: str,
    svg_node: DOMNode,
    svg_index: int,
    tokens: ContractTokens,
    node_styles: Dict[int, Dict[str, Any]],
    violations: List[Violation],
) -> None:
    """Walk an SVG element subtree, checking fill/stroke/stop/flood tokens, SVG text size, and contrast."""
    backdrop_boxes: List[Tuple[float, float, float, float, str]] = []
    svg_bg, svg_bg_indet = _resolve_inherited_background(svg_node, node_styles)
    default_svg_bg = svg_bg if (svg_bg is not None and not svg_bg_indet) else "#ffffff"

    def _walk(
        node: DOMNode,
        inherited_fill: str,
        inherited_font_size: Optional[float],
        inherited_font_weight: int,
        ox: float,
        oy: float,
        sx: float,
        sy: float,
    ) -> None:
        if "transform" in node.attrs:
            tx, ty, lsx, lsy = _parse_svg_transform(node.attrs["transform"])
            ox = ox + tx * sx
            oy = oy + ty * sy
            sx = sx * lsx
            sy = sy * lsy

        local_fill = inherited_fill
        for attr_name in SVG_COLOR_ATTRS:
            if attr_name in node.attrs:
                raw_val = node.attrs[attr_name].strip()
                low = raw_val.lower()
                if not low or low in CSS_COLOR_KEYWORDS_IGNORE:
                    if attr_name == "fill" and low == "none":
                        local_fill = "none"
                    continue
                norm = normalize_color(raw_val)
                if norm is None:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unparseable-color",
                            selector=f"svg[{svg_index}] {node.tag}[{attr_name}]",
                            detail=f"{attr_name}: {raw_val}",
                            line=node.line,
                        )
                    )
                    continue
                if attr_name == "fill":
                    local_fill = norm
                if norm not in tokens.colors:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-color",
                            selector=f"svg[{svg_index}] {node.tag}[{attr_name}]",
                            detail=f"{attr_name}: {norm}",
                            line=node.line,
                        )
                    )

        # Also apply any CSS stylesheet / inline fill & font rules matching this SVG node
        css_st = node_styles.get(id(node))
        if css_st:
            if css_st["fill"] is not None:
                local_fill = css_st["fill"]

        local_font_size = inherited_font_size
        if "font-size" in node.attrs:
            raw_fs = node.attrs["font-size"].strip()
            if _NUM_RE.match(raw_fs):
                local_font_size = float(raw_fs)
            else:
                parsed = parse_length_px(raw_fs)
                if parsed is not None:
                    local_font_size = parsed[0]
        if css_st and css_st["font_size_px"] is not None:
            local_font_size = css_st["font_size_px"]

        local_font_weight = inherited_font_weight
        if "font-weight" in node.attrs:
            local_font_weight = _parse_font_weight(node.attrs["font-weight"])
        if css_st and css_st["font_weight"] is not None:
            local_font_weight = css_st["font_weight"]

        if local_fill.startswith("#"):
            if node.tag == "rect":
                x = ox + _float_attr(node, "x") * sx
                y = oy + _float_attr(node, "y") * sy
                w = _float_attr(node, "width") * sx
                h = _float_attr(node, "height") * sy
                if w > 0 and h > 0:
                    backdrop_boxes.append((x, y, x + w, y + h, local_fill))
            elif node.tag == "circle":
                cx = ox + _float_attr(node, "cx") * sx
                cy = oy + _float_attr(node, "cy") * sy
                r = _float_attr(node, "r") * min(sx, sy)
                if r > 0:
                    backdrop_boxes.append((cx - r, cy - r, cx + r, cy + r, local_fill))
            elif node.tag == "ellipse":
                cx = ox + _float_attr(node, "cx") * sx
                cy = oy + _float_attr(node, "cy") * sy
                rx = _float_attr(node, "rx") * sx
                ry = _float_attr(node, "ry") * sy
                if rx > 0 and ry > 0:
                    backdrop_boxes.append((cx - rx, cy - ry, cx + rx, cy + ry, local_fill))

        if node.tag == "text":
            label_text = " ".join(node.text.split())
            if local_font_size is not None and local_font_size < MIN_SVG_FONT_SIZE_UNITS - 1e-6:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="min-font-size",
                        selector=f"svg[{svg_index}] text({label_text!r})",
                        detail=f"svg font-size: {local_font_size:g} < {MIN_SVG_FONT_SIZE_UNITS:g}",
                        line=node.line,
                    )
                )
            fg = local_fill if local_fill.startswith("#") else "#111111"
            tx_pos = ox + _float_attr(node, "x") * sx
            ty_pos = oy + _float_attr(node, "y") * sy
            probe_y = ty_pos - (local_font_size or 10.0) * 0.35
            bg = default_svg_bg
            for bx0, by0, bx1, by1, fill_hex in reversed(backdrop_boxes):
                if bx0 <= tx_pos <= bx1 and by0 <= probe_y <= by1:
                    bg = fill_hex
                    break
            eff_size = (local_font_size or 10.0) * sx
            required_ratio = 3.0 if _is_large_text(eff_size, local_font_weight) else 4.5
            ratio = contrast_ratio(fg, bg)
            if ratio < required_ratio:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="low-contrast-text",
                        selector=f"svg[{svg_index}] text({label_text!r})",
                        detail=f"{fg} on {bg} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                        line=node.line,
                    )
                )

        for child in node.children:
            _walk(child, local_fill, local_font_size, local_font_weight, ox, oy, sx, sy)

    _walk(svg_node, "#111111", None, 400, 0.0, 0.0, 1.0, 1.0)


def _check_component_anatomy(rel_file: str, dom: DOMNode, violations: List[Violation]) -> None:
    """Verify canonical worker-sheet component slots declared in design-contract.json."""
    all_nodes = list(_iter_dom(dom))
    pages = [n for n in all_nodes if "page" in n.classes]
    if not pages:
        violations.append(
            Violation(
                file=rel_file,
                rule="missing-component-slot",
                selector="A4Page",
                detail="missing .page container",
                line=1,
            )
        )
        return

    page = pages[0]
    page_desc = list(_iter_dom(page))
    required_page_slots = [
        ("header", any(n.tag == "header" for n in page_desc)),
        ("notice", any("notice" in n.classes for n in page_desc)),
        ("steps", any("steps" in n.classes for n in page_desc)),
        ("bottom_or_footer", any(n.tag == "footer" or "bottom" in n.classes for n in page_desc)),
        ("meta", any("meta" in n.classes for n in page_desc)),
        ("legend", any("legend" in n.classes for n in page_desc)),
        ("dot", any("dot" in n.classes for n in page_desc)),
    ]
    for slot_name, present in required_page_slots:
        if not present:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="missing-component-slot",
                    selector="A4Page",
                    detail=f"missing required slot '{slot_name}'",
                    line=page.line,
                )
            )

    steps = [n for n in page_desc if "step" in n.classes]
    if not steps:
        violations.append(
            Violation(
                file=rel_file,
                rule="missing-component-slot",
                selector="StepCard",
                detail="no .step cards found",
                line=page.line,
            )
        )
    for idx, step in enumerate(steps, start=1):
        step_desc = list(_iter_dom(step))
        step_slots = [
            ("head", any("head" in n.classes for n in step_desc)),
            ("num", any("num" in n.classes for n in step_desc)),
            ("heading", any(n.tag == "h2" for n in step_desc)),
            ("art", any("art" in n.classes for n in step_desc)),
            ("caption", any("say" in n.classes or "tri" in n.classes for n in step_desc)),
        ]
        for slot_name, present in step_slots:
            if not present:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="missing-component-slot",
                        selector=f"StepCard[{idx}]",
                        detail=f"missing required slot '{slot_name}'",
                        line=step.line,
                    )
                )


def lint_html_file(
    html_path: Path,
    *,
    repo_root: Path,
    tokens: ContractTokens,
) -> List[Violation]:
    """Lint a single worker-sheet HTML file against the design contract."""
    try:
        rel_file = html_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_file = html_path.as_posix()

    source = html_path.read_text(encoding="utf-8")
    dom = parse_html_dom(source)
    all_nodes = list(_iter_dom(dom))
    violations: List[Violation] = []

    # 0. Reject unlinted external stylesheets (<link rel="stylesheet"> or preload as="style")
    for node in all_nodes:
        if node.tag == "link":
            rels = {r.lower() for r in node.attrs.get("rel", "").split()}
            as_attr = node.attrs.get("as", "").strip().lower()
            if "stylesheet" in rels or ("preload" in rels and as_attr == "style"):
                href = node.attrs.get("href", "").strip() or "(missing href)"
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="external-stylesheet",
                        selector="link[rel=stylesheet]",
                        detail=f"unlinted external stylesheet: {href}",
                        line=node.line,
                    )
                )

    # 1. Parse every <style> block with exact source line numbers
    all_rules: List[CSSRule] = []
    for node in all_nodes:
        if node.tag == "style":
            style_base = node.text_start_line if node.text_start_line is not None else node.line
            parsed_rules = parse_css_stylesheet(node.text, base_line=style_base)
            for rule in parsed_rules:
                if rule.is_import:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="external-stylesheet",
                            selector="@import",
                            detail=f"unlinted external stylesheet: {rule.selectors[0]}",
                            line=rule.line,
                        )
                    )
                else:
                    all_rules.append(rule)

    # Compute DOM-inherited styles before evaluating contrast on rules and SVG text
    node_styles = _compute_node_styles(all_nodes, all_rules)

    # 2. Lint stylesheet rules
    for rule in all_rules:
        for sel in rule.selectors:
            matched = [n for n in all_nodes if selector_matches_node(n, sel)]
            _lint_declarations(
                rel_file=rel_file,
                selector=sel,
                decls=rule.declarations,
                tokens=tokens,
                default_line=rule.line,
                matched_nodes=matched,
                node_styles=node_styles,
                is_inline=False,
                violations=violations,
            )

    # 3. Lint inline style="..." attributes (enforces owns_internal_spacing: true)
    for node in all_nodes:
        if "style" in node.attrs and node.attrs["style"].strip():
            raw_style = node.attrs["style"].strip()
            decls = parse_css_declarations(raw_style, base_line=node.line)
            norm_summary = "; ".join(f"{d.prop}: {d.value}" for d in decls) or raw_style
            selector = f"{node.selector_label()}[style]"
            violations.append(
                Violation(
                    file=rel_file,
                    rule="inline-style",
                    selector=selector,
                    detail=norm_summary,
                    line=node.line,
                )
            )
            _lint_declarations(
                rel_file=rel_file,
                selector=selector,
                decls=decls,
                tokens=tokens,
                default_line=node.line,
                matched_nodes=[node],
                node_styles=node_styles,
                is_inline=True,
                violations=violations,
            )

    # 4. Lint SVG subtrees (colors, text sizes, geometry-aware contrast)
    svg_index = 0
    for node in all_nodes:
        if node.tag == "svg":
            svg_index += 1
            _lint_svg_subtree(
                rel_file=rel_file,
                svg_node=node,
                svg_index=svg_index,
                tokens=tokens,
                node_styles=node_styles,
                violations=violations,
            )

    # 5. Canonical component anatomy check
    _check_component_anatomy(rel_file, dom, violations)

    return violations


# ---------------------------------------------------------------------------
# Discovery (Pinned Sheets), Baseline Comparison (Strict Shrink), and CLI
# ---------------------------------------------------------------------------

def _iter_repo_html_files(repo_root: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(repo_root.rglob("*.html")):
        if any(part in (".git", ".venv", "node_modules", "dist", "build") for part in p.parts):
            continue
        out.append(p)
    return out


def discover_pinned_sheets(repo_root: Path) -> List[Path]:
    """Always locate all committed worker sheets under the pinned sheet directories."""
    matched: List[Path] = []
    for p in _iter_repo_html_files(repo_root):
        rel = p.relative_to(repo_root).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in PINNED_SHEET_GLOBS):
            matched.append(p)
    return sorted(matched, key=lambda x: x.relative_to(repo_root).as_posix())


def discover_worker_sheets(
    repo_root: Path,
    contract: Dict[str, Any],
) -> Tuple[List[Path], List[str]]:
    """Discover pinned + contract-matched worker sheets and fail closed if contract drops any pinned sheet."""
    errors: List[str] = []
    pinned = discover_pinned_sheets(repo_root)
    if not pinned:
        errors.append(
            f"No pinned worker sheets found matching {list(PINNED_SHEET_GLOBS)}"
        )

    raw_patterns = contract.get("frontend_path_patterns") or []
    all_patterns = [p for p in raw_patterns if isinstance(p, str) and p.strip()]
    scoped_html_patterns = [
        p for p in all_patterns if p.endswith(".html") and "/" in p and not p.startswith("**/")
    ]
    if not scoped_html_patterns:
        errors.append(
            "design-contract.json frontend_path_patterns must include explicit worker-sheet HTML globs "
            f"(expected coverage for {list(PINNED_SHEET_GLOBS)})"
        )

    for p in pinned:
        rel = p.relative_to(repo_root).as_posix()
        if not any(fnmatch.fnmatch(rel, pat) for pat in scoped_html_patterns):
            errors.append(
                f"design-contract.json frontend_path_patterns excludes pinned worker sheet: {rel}"
            )

    matched_map: Dict[str, Path] = {
        p.relative_to(repo_root).as_posix(): p for p in pinned
    }
    for p in _iter_repo_html_files(repo_root):
        rel = p.relative_to(repo_root).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in scoped_html_patterns):
            matched_map.setdefault(rel, p)

    return ([matched_map[k] for k in sorted(matched_map)], errors)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def violations_to_baseline_entries(violations: Sequence[Violation]) -> List[Dict[str, Any]]:
    counts: Counter[Tuple[str, str, str, str]] = Counter(v.fingerprint() for v in violations)
    return [
        {
            "file": fp[0],
            "rule": fp[1],
            "selector": fp[2],
            "detail": fp[3],
            "count": counts[fp],
        }
        for fp in sorted(counts)
    ]


def load_baseline(
    baseline_path: Path,
) -> Tuple[Counter[Tuple[str, str, str, str]], Optional[List[str]], List[str]]:
    errors: List[str] = []
    if not baseline_path.is_file():
        return Counter(), None, [f"Missing lint baseline file: {baseline_path}"]
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return Counter(), None, [f"Malformed lint baseline JSON {baseline_path}: {exc}"]
    if not isinstance(data, dict) or not isinstance(data.get("violations"), list):
        return Counter(), None, [
            f"Invalid lint baseline structure in {baseline_path}: expected object with 'violations' list"
        ]

    files_scanned_raw = data.get("files_scanned")
    files_scanned: Optional[List[str]] = None
    if not isinstance(files_scanned_raw, list) or not all(
        isinstance(x, str) and x.strip() for x in files_scanned_raw
    ):
        errors.append(
            f"Lint baseline {baseline_path} must declare a non-empty 'files_scanned' list of sheet paths"
        )
    else:
        files_scanned = [x.strip() for x in files_scanned_raw]

    counts: Counter[Tuple[str, str, str, str]] = Counter()
    for idx, entry in enumerate(data["violations"]):
        if not isinstance(entry, dict):
            errors.append(f"Baseline violations[{idx}] must be an object")
            continue
        try:
            fp = (
                str(entry["file"]),
                str(entry["rule"]),
                str(entry["selector"]),
                str(entry["detail"]),
            )
            cnt = int(entry.get("count", 1))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"Baseline violations[{idx}] malformed: {exc}")
            continue
        if cnt < 1:
            errors.append(f"Baseline violations[{idx}] count must be >= 1, got {cnt}")
            continue
        counts[fp] += cnt
    return counts, files_scanned, errors


def run_lint(
    *,
    repo_root: Path = REPO_ROOT,
    contract_path: Optional[Path] = None,
    baseline_path: Optional[Path] = None,
    explicit_files: Optional[Sequence[Path]] = None,
    write_baseline: bool = False,
) -> Dict[str, Any]:
    root = repo_root.resolve()
    c_path = (contract_path or (root / "design-contract.json")).resolve()
    errors: List[str] = []

    if not c_path.is_file():
        return {
            "ok": False,
            "errors": [f"Missing frontend design contract: {c_path}"],
            "files_scanned": [],
            "total_violations": 0,
            "baseline_violations": 0,
            "new_violations": [],
            "stale_baseline_entries": [],
            "resolved_violations": [],
        }

    try:
        contract = json.loads(c_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "errors": [f"Invalid design contract JSON {c_path}: {exc}"],
            "files_scanned": [],
            "total_violations": 0,
            "baseline_violations": 0,
            "new_violations": [],
            "stale_baseline_entries": [],
            "resolved_violations": [],
        }

    schemas_dir = root / "schemas"
    if not (schemas_dir / "frontend-design-contract.schema.json").is_file():
        schemas_dir = REPO_ROOT / "schemas"
    schema_errors = validate_artifacts.validate_frontend_design_contract(contract, schemas_dir=schemas_dir)
    if schema_errors:
        return {
            "ok": False,
            "errors": [f"Design contract validation failed: {e}" for e in schema_errors],
            "files_scanned": [],
            "total_violations": 0,
            "baseline_violations": 0,
            "new_violations": [],
            "stale_baseline_entries": [],
            "resolved_violations": [],
        }

    tokens = load_contract_tokens(contract)
    b_path = (baseline_path or (root / tokens.baseline_file)).resolve()

    if explicit_files:
        target_files = [Path(f).resolve() for f in explicit_files]
    else:
        target_files, disc_errors = discover_worker_sheets(root, contract)
        errors.extend(disc_errors)
    if not target_files:
        errors.append("No worker-sheet HTML files matched for linting")

    all_violations: List[Violation] = []
    scanned_rel: List[str] = []
    for html_file in target_files:
        if not html_file.is_file():
            errors.append(f"Target HTML file not found: {html_file}")
            continue
        try:
            scanned_rel.append(html_file.relative_to(root).as_posix())
        except ValueError:
            scanned_rel.append(html_file.as_posix())
        all_violations.extend(lint_html_file(html_file, repo_root=root, tokens=tokens))

    if write_baseline:
        b_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            c_rel = c_path.relative_to(root).as_posix()
        except ValueError:
            c_rel = c_path.name
        payload = {
            "schema_version": "1.0.0",
            "contract": c_rel,
            "contract_version": contract["contract_version"],
            "enforcement_strategy": contract["lint_policy"]["enforcement_strategy"],
            "files_scanned": scanned_rel,
            "violations": violations_to_baseline_entries(all_violations),
        }
        b_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    baseline_counts, baseline_files, baseline_errors = load_baseline(b_path)
    errors.extend(baseline_errors)

    # Verify baseline's recorded files_scanned covers every pinned/scanned sheet
    if not explicit_files and baseline_files is not None:
        recorded_set = set(baseline_files)
        for rel in scanned_rel:
            if rel not in recorded_set:
                errors.append(
                    f"Lint baseline files_scanned excludes required worker sheet: {rel}"
                )

    current_counts: Counter[Tuple[str, str, str, str]] = Counter(v.fingerprint() for v in all_violations)
    first_line: Dict[Tuple[str, str, str, str], int] = {}
    for v in all_violations:
        first_line.setdefault(v.fingerprint(), v.line)

    new_violations: List[Dict[str, Any]] = []
    for fp in sorted(current_counts):
        delta = current_counts[fp] - baseline_counts.get(fp, 0)
        if delta > 0:
            new_violations.append(
                {
                    "file": fp[0],
                    "rule": fp[1],
                    "selector": fp[2],
                    "detail": fp[3],
                    "new_count": delta,
                    "current_count": current_counts[fp],
                    "baseline_count": baseline_counts.get(fp, 0),
                    "line": first_line.get(fp, 0),
                }
            )

    stale_baseline_entries: List[Dict[str, Any]] = []
    for fp in sorted(baseline_counts):
        delta = baseline_counts[fp] - current_counts.get(fp, 0)
        if delta > 0:
            stale_baseline_entries.append(
                {
                    "file": fp[0],
                    "rule": fp[1],
                    "selector": fp[2],
                    "detail": fp[3],
                    "stale_count": delta,
                    "baseline_count": baseline_counts[fp],
                    "current_count": current_counts.get(fp, 0),
                }
            )

    ok = (not errors) and (not new_violations) and (not stale_baseline_entries)
    return {
        "ok": ok,
        "contract_path": c_path.relative_to(root).as_posix() if c_path.is_relative_to(root) else str(c_path),
        "contract_sha256": _sha256_file(c_path),
        "baseline_path": b_path.relative_to(root).as_posix() if b_path.is_relative_to(root) else str(b_path),
        "baseline_sha256": _sha256_file(b_path) if b_path.is_file() else None,
        "enforcement_strategy": contract["lint_policy"]["enforcement_strategy"],
        "files_scanned": scanned_rel,
        "total_violations": len(all_violations),
        "baseline_violations": sum(baseline_counts.values()),
        "new_violations": new_violations,
        "stale_baseline_entries": stale_baseline_entries,
        "resolved_violations": stale_baseline_entries,
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--contract",
        type=Path,
        default=None,
        help="Path to design-contract.json (default: <repo-root>/design-contract.json).",
    )
    ap.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to lint baseline JSON (default: lint_policy.baseline_file from contract).",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    ap.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit HTML files to lint instead of auto-discovering worker sheets.",
    )
    ap.add_argument(
        "--write-baseline",
        action="store_true",
        help="Generate/overwrite the baseline file from current violations (manual onboarding/burn-down only).",
    )
    ap.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_lint(
        repo_root=args.repo_root,
        contract_path=args.contract,
        baseline_path=args.baseline,
        explicit_files=args.files,
        write_baseline=args.write_baseline,
    )
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        if report["errors"]:
            for err in report["errors"]:
                print(f"FAIL [lint_worker_sheets]: {err}")
        for nv in report["new_violations"]:
            loc = f"{nv['file']}:{nv['line']}" if nv.get("line") else nv["file"]
            print(
                f"FAIL [lint_worker_sheets]: {loc} [{nv['rule']}] {nv['selector']} -> {nv['detail']} "
                f"(+{nv['new_count']} over baseline {nv['baseline_count']})"
            )
        for sv in report["stale_baseline_entries"]:
            print(
                f"FAIL [lint_worker_sheets]: {sv['file']} [stale-baseline] {sv['rule']} {sv['selector']} -> "
                f"{sv['detail']} (baseline={sv['baseline_count']}, current={sv['current_count']} — "
                "shrink baseline to current debt)"
            )
        if report["ok"]:
            print(
                f"OK [lint_worker_sheets]: {len(report['files_scanned'])} sheet(s) checked, "
                f"0 new violations, 0 stale baseline entries ({report['total_violations']} grandfathered baseline debt)."
            )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
