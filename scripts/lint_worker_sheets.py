#!/usr/bin/env python3
"""Parser-based design-contract linter for Paxini Grip worker quick-start sheets.

Enforces `design-contract.json` (`schemas/frontend-design-contract.schema.json`) using
Python stdlib `html.parser` DOM construction and a deterministic CSS tokenizer/parser
(never naive regex scanning over raw HTML/CSS text).

Checks:
  1. Validates `design-contract.json` against `schemas/frontend-design-contract.schema.json`.
  2. `undeclared-color`: Every CSS/inline-style/SVG colour must be declared in `tokens.colors`.
  3. `low-contrast-text`: WCAG 2.1 AA text contrast (>= 4.5:1 normal, >= 3.0:1 large) on
     CSS rules and SVG `<text>` elements evaluated against their enclosing surface/shape.
  4. `inline-style`: Flags `style="..."` attributes violating `owns_internal_spacing: true`.
  5. `undeclared-font-size`: CSS `font-size` values must match `tokens.typography`.
  6. `min-font-size`: Flags CSS `font-size < 8pt` (10.67px) and SVG `<text>` `font-size < 8`.
  7. `undeclared-spacing`: CSS `padding*`/`margin*`/`gap` lengths must match `tokens.spacing`.
  8. `negative-margin`: Flags negative margins breaking component spacing ownership.
  9. `undeclared-radius`: CSS `border-radius` values must match `tokens.radii`.
 10. `forbidden-overflow-hidden`: Flags `overflow: hidden` on `.page`/content boxes that can
     silently clip print text (`geometry_rules.forbid_text_clipping: true`).
 11. `missing-component-slot`: Verifies canonical sheet component anatomy (`A4Page`,
     `StepCard`, `LegendRow`, `meta`).

Existing legacy violations are tracked in the committed baseline (`lint_policy.baseline_file`);
any new violation or increased count fails closed with exit code 1.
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

# Default worker-sheet scope globs (POSIX relative paths from repo root)
DEFAULT_SHEET_GLOBS: Tuple[str, ...] = (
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
        "auto",
    }
)

CSS_NAMED_COLORS: Dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "orange": "#ffa500",
    "purple": "#800080",
    "pink": "#ffc0cb",
    "gray": "#808080",
    "grey": "#808080",
    "silver": "#c0c0c0",
    "maroon": "#800000",
    "navy": "#000080",
    "teal": "#008080",
    "aqua": "#00ffff",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "fuchsia": "#ff00ff",
    "lime": "#00ff00",
    "olive": "#808000",
    "coral": "#ff7f50",
    "gold": "#ffd700",
    "crimson": "#dc143c",
    "indigo": "#4b0082",
    "violet": "#ee82ee",
    "brown": "#a52a2a",
    "lightgray": "#d3d3d3",
    "lightgrey": "#d3d3d3",
    "darkgray": "#a9a9a9",
    "darkgrey": "#a9a9a9",
}

COLOR_PROPERTIES = frozenset(
    {
        "color",
        "background",
        "background-color",
        "border",
        "border-top",
        "border-right",
        "border-bottom",
        "border-left",
        "border-color",
        "border-top-color",
        "border-right-color",
        "border-bottom-color",
        "border-left-color",
        "outline",
        "outline-color",
        "fill",
        "stroke",
        "text-decoration-color",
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
_LEN_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))(px|pt|mm|cm|in|rem|em|%)$", re.IGNORECASE)
_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")
_TRANSLATE_RE = re.compile(r"translate\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)")
_SCALE_RE = re.compile(r"scale\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)")


@dataclass
class CSSDeclaration:
    prop: str
    value: str
    tokens: List[str]


@dataclass
class CSSRule:
    selectors: List[str]
    declarations: List[CSSDeclaration]
    at_rule: Optional[str] = None


@dataclass
class DOMNode:
    tag: str
    attrs: Dict[str, str]
    line: int
    parent: Optional["DOMNode"] = None
    children: List["DOMNode"] = field(default_factory=list)
    text_parts: List[str] = field(default_factory=list)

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
            self._stack[-1].text_parts.append(data)


def parse_html_dom(source: str) -> DOMNode:
    parser = _DOMBuilder()
    parser.feed(source)
    parser.close()
    return parser.root


# ---------------------------------------------------------------------------
# Deterministic CSS Tokenizer & Parser (stdlib only, no regex comment hacks)
# ---------------------------------------------------------------------------

def _strip_css_comments(css: str) -> str:
    """Remove /* ... */ comments while respecting quoted CSS strings."""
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


def _split_top_level(text: str, delimiter: str) -> List[str]:
    """Split text by delimiter outside quotes and balanced parentheses/brackets."""
    parts: List[str] = []
    buf: List[str] = []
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
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf))
    return parts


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


def parse_css_declarations(block: str) -> List[CSSDeclaration]:
    cleaned = _strip_css_comments(block)
    decls: List[CSSDeclaration] = []
    for raw in _split_top_level(cleaned, ";"):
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
        decls.append(CSSDeclaration(prop=prop, value=val, tokens=_tokenize_css_value(val)))
    return decls


def parse_css_stylesheet(css: str, at_rule: Optional[str] = None) -> List[CSSRule]:
    """Parse a CSS stylesheet into structured CSSRule objects (supports nested @media/@supports)."""
    cleaned = _strip_css_comments(css)
    rules: List[CSSRule] = []
    i = 0
    n = len(cleaned)
    while i < n:
        while i < n and cleaned[i].isspace():
            i += 1
        if i >= n:
            break
        # Read prelude until '{' or ';'
        start = i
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
            continue
        # Match balanced '{ ... }'
        i += 1
        body_start = i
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
                rules.extend(parse_css_stylesheet(body, at_rule=prelude))
            else:
                rules.append(
                    CSSRule(
                        selectors=[prelude],
                        declarations=parse_css_declarations(body),
                        at_rule=prelude,
                    )
                )
        else:
            selectors = [" ".join(s.split()) for s in _split_top_level(prelude, ",") if s.strip()]
            rules.append(
                CSSRule(
                    selectors=selectors,
                    declarations=parse_css_declarations(body),
                    at_rule=at_rule,
                )
            )
    return rules


# ---------------------------------------------------------------------------
# Color Parsing & WCAG 2.1 Contrast Utilities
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
    """Parse a CSS/SVG color token to canonical lowercase `#rrggbb` (or None if not a colour)."""
    t = token.strip().lower()
    if not t or t in CSS_COLOR_KEYWORDS_IGNORE:
        return None
    if t.startswith("url(") or t.startswith("var("):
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
        if len(parts) >= 3:
            rgb: List[int] = []
            for p in parts[:3]:
                if p.endswith("%"):
                    rgb.append(_clamp_byte(float(p[:-1]) * 2.55))
                else:
                    rgb.append(_clamp_byte(float(p)))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

    if (t.startswith("hsl(") or t.startswith("hsla(")) and t.endswith(")"):
        inner = t[t.find("(") + 1 : -1].replace("/", " ")
        parts = [p for p in re.split(r"[\s,]+", inner.strip()) if p]
        if len(parts) >= 3:
            h_str = parts[0].removesuffix("deg")
            h = float(h_str)
            s = float(parts[1].removesuffix("%")) / 100.0
            l = float(parts[2].removesuffix("%")) / 100.0
            r, g, b = _hsl_to_rgb(h, s, l)
            return f"#{r:02x}{g:02x}{b:02x}"

    return None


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


def _extract_decl_colors(decl: CSSDeclaration) -> List[str]:
    if decl.prop not in COLOR_PROPERTIES:
        return []
    found: List[str] = []
    for tok in decl.tokens:
        c = normalize_color(tok)
        if c:
            found.append(c)
    return found


def _lint_declarations(
    *,
    rel_file: str,
    selector: str,
    decls: Sequence[CSSDeclaration],
    tokens: ContractTokens,
    line: int,
    violations: List[Violation],
) -> None:
    fg_color: Optional[str] = None
    bg_color: Optional[str] = None
    font_size_px: Optional[float] = None
    font_weight = 400

    for decl in decls:
        # 1. Color token compliance
        for color_hex in _extract_decl_colors(decl):
            if color_hex not in tokens.colors:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="undeclared-color",
                        selector=selector,
                        detail=f"{decl.prop}: {color_hex}",
                        line=line,
                    )
                )
        if decl.prop == "color":
            cols = _extract_decl_colors(decl)
            if cols:
                fg_color = cols[0]
        elif decl.prop in ("background", "background-color"):
            cols = _extract_decl_colors(decl)
            if cols:
                bg_color = cols[0]

        # 2. Font size & minimum readability floor
        if decl.prop == "font-size" and decl.tokens:
            parsed = parse_length_px(decl.tokens[0])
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
                            line=line,
                        )
                    )
                if px < MIN_CSS_FONT_SIZE_PX - 1e-6:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="min-font-size",
                            selector=selector,
                            detail=f"font-size: {css_tok} ({px:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px / 8pt)",
                            line=line,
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
                            line=line,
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
                            line=line,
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
                            line=line,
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
                    line=line,
                )
            )

    # 6. WCAG AA text contrast on CSS rule
    if fg_color is not None:
        effective_bg = bg_color
        if effective_bg is None:
            if ".notice" in selector:
                effective_bg = "#ffd400"
            elif ".voice" in selector:
                effective_bg = "#e5f7ec"
            else:
                effective_bg = "#ffffff"
        eff_size = font_size_px if font_size_px is not None else (10.0 * PT_TO_PX)
        required_ratio = 3.0 if _is_large_text(eff_size, font_weight) else 4.5
        ratio = contrast_ratio(fg_color, effective_bg)
        if ratio < required_ratio:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="low-contrast-text",
                    selector=selector,
                    detail=f"{fg_color} on {effective_bg} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                    line=line,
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
    violations: List[Violation],
) -> None:
    """Walk an SVG element subtree, checking fill/stroke tokens, SVG text size, and contrast."""
    # Track filled backdrop shapes (x0, y0, x1, y1, fill_hex) in SVG user coordinates
    backdrop_boxes: List[Tuple[float, float, float, float, str]] = []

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
        for attr_name in ("fill", "stroke", "color"):
            if attr_name in node.attrs:
                raw_val = node.attrs[attr_name].strip()
                norm = normalize_color(raw_val)
                if norm is not None:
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
                elif attr_name == "fill" and raw_val.lower() == "none":
                    local_fill = "none"

        local_font_size = inherited_font_size
        if "font-size" in node.attrs:
            raw_fs = node.attrs["font-size"].strip()
            if _NUM_RE.match(raw_fs):
                local_font_size = float(raw_fs)
            else:
                parsed = parse_length_px(raw_fs)
                if parsed is not None:
                    local_font_size = parsed[0]

        local_font_weight = inherited_font_weight
        if "font-weight" in node.attrs:
            local_font_weight = _parse_font_weight(node.attrs["font-weight"])

        # Record filled shape bounding boxes for subsequent text contrast lookup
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
            # Visual ink center is slightly above SVG text baseline
            probe_y = ty_pos - (local_font_size or 10.0) * 0.35
            bg = "#ffffff"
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
    violations: List[Violation] = []

    # 1. Parse and lint every <style> stylesheet block
    for node in _iter_dom(dom):
        if node.tag == "style":
            rules = parse_css_stylesheet(node.text)
            for rule in rules:
                for sel in rule.selectors:
                    _lint_declarations(
                        rel_file=rel_file,
                        selector=sel,
                        decls=rule.declarations,
                        tokens=tokens,
                        line=node.line,
                        violations=violations,
                    )

    # 2. Lint inline style="..." attributes (enforces owns_internal_spacing: true)
    for node in _iter_dom(dom):
        if "style" in node.attrs and node.attrs["style"].strip():
            raw_style = node.attrs["style"].strip()
            decls = parse_css_declarations(raw_style)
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
                line=node.line,
                violations=violations,
            )

    # 3. Lint SVG subtrees (colors, text sizes, geometry-aware contrast)
    svg_index = 0
    for node in _iter_dom(dom):
        if node.tag == "svg":
            svg_index += 1
            _lint_svg_subtree(
                rel_file=rel_file,
                svg_node=node,
                svg_index=svg_index,
                tokens=tokens,
                violations=violations,
            )

    # 4. Canonical component anatomy check
    _check_component_anatomy(rel_file, dom, violations)

    return violations


# ---------------------------------------------------------------------------
# Discovery, Baseline Comparison, and CLI
# ---------------------------------------------------------------------------

def discover_worker_sheets(repo_root: Path, contract: Dict[str, Any]) -> List[Path]:
    """Find committed worker-sheet HTML files matched by the contract's worker-sheet globs."""
    patterns = contract.get("frontend_path_patterns") or []
    sheet_patterns = [
        p
        for p in patterns
        if isinstance(p, str)
        and p.endswith(".html")
        and "/" in p
        and not p.startswith("**/")
    ]
    if not sheet_patterns:
        sheet_patterns = list(DEFAULT_SHEET_GLOBS)

    matched: List[Path] = []
    seen: set[Path] = set()
    for p in sorted(repo_root.rglob("*.html")):
        if any(part in (".git", ".venv", "node_modules", "dist", "build") for part in p.parts):
            continue
        rel = p.relative_to(repo_root).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in sheet_patterns):
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                matched.append(p)
    return sorted(matched, key=lambda x: x.relative_to(repo_root).as_posix())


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


def load_baseline_counts(baseline_path: Path) -> Tuple[Counter[Tuple[str, str, str, str]], List[str]]:
    errors: List[str] = []
    if not baseline_path.is_file():
        return Counter(), [f"Missing lint baseline file: {baseline_path}"]
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return Counter(), [f"Malformed lint baseline JSON {baseline_path}: {exc}"]
    if not isinstance(data, dict) or not isinstance(data.get("violations"), list):
        return Counter(), [f"Invalid lint baseline structure in {baseline_path}: expected object with 'violations' list"]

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
    return counts, errors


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
            "resolved_violations": [],
        }

    tokens = load_contract_tokens(contract)
    b_path = (baseline_path or (root / tokens.baseline_file)).resolve()

    target_files = (
        [Path(f).resolve() for f in explicit_files]
        if explicit_files
        else discover_worker_sheets(root, contract)
    )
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

    baseline_counts, baseline_errors = load_baseline_counts(b_path)
    errors.extend(baseline_errors)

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

    resolved_violations: List[Dict[str, Any]] = []
    for fp in sorted(baseline_counts):
        delta = baseline_counts[fp] - current_counts.get(fp, 0)
        if delta > 0:
            resolved_violations.append(
                {
                    "file": fp[0],
                    "rule": fp[1],
                    "selector": fp[2],
                    "detail": fp[3],
                    "resolved_count": delta,
                }
            )

    ok = (not errors) and (not new_violations)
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
        "resolved_violations": resolved_violations,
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
        help="Generate/overwrite the baseline file from current violations (manual onboarding only).",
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
        if report["ok"]:
            print(
                f"OK [lint_worker_sheets]: {len(report['files_scanned'])} sheet(s) checked, "
                f"0 new violations ({report['total_violations']} grandfathered baseline debt, "
                f"{sum(r['resolved_count'] for r in report['resolved_violations'])} resolved)."
            )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
