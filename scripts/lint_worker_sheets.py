#!/usr/bin/env python3
"""Parser-based design-contract linter for Paxini Grip worker quick-start sheets.

Enforces `design-contract.json` (`schemas/frontend-design-contract.schema.json`) using
Python stdlib `html.parser` DOM construction and a deterministic CSS tokenizer/parser
(never naive regex scanning over raw HTML/CSS text).

Fail-closed checks:
  1. Validates `design-contract.json` against `schemas/frontend-design-contract.schema.json`
     and pins the required worker-sheet set (`docs/quick_start/*.html`,
     `packaging/macos/quick_start/*.html`) against both `frontend_path_patterns` and
     the baseline's `files_scanned` list.
  2. `unsupported-css-construct`: Rejects unlinted CSS nesting (`{` inside declarations),
     escaped CSS property names (`c\\6f lor`), direct bare declarations inside `@scope`
     or top-level stylesheets, and unrecognised block/statement at-rules; recursively
     parses `@media`, `@supports`, `@layer`, `@container`, and `@scope`.
  3. `undeclared-color` & `unparseable-color`: Checks all 148 CSS Color 4 named colours,
     hex/rgb/rgba/hsl/hsla (including alpha), gradients, `border-image*`, `box-shadow`,
     `-webkit-box-shadow`, `text-shadow`, `text-emphasis*`, `filter: drop-shadow(...)`,
     `-webkit-text-fill-color`, `border-block*`/`border-inline*`, SVG colour attributes,
     HTML colour attributes (`bgcolor`, `bordercolor`, `background`, `hr[color]`,
     `font[color]`, `body[text|link|vlink|alink]`), plus a general colour-syntax scan
     across all remaining CSS declarations.
  4. `low-contrast-text` & `indeterminate-contrast`: WCAG 2.1 AA text contrast
     (>= 4.5:1 normal, >= 3.0:1 large) with real CSS cascade (specificity + `!important`
     + reset values `transparent`/`none`/`inherit`/`initial`/`unset` + separate
     `background-color`/`background-image` tracking + attribute selectors + isolated
     `@media` contexts + non-overriding `:hover`/`::before`/`::after` pseudo rules),
     alpha/`opacity`/`fill-opacity`/`filter: opacity()` compositing, fail-closed checks
     on colour-changing filters (`brightness`/`contrast`/`invert`/etc.) and unparseable
     selectors (`:not`, `:is`, `:where`, `:has`, escaped selectors), DOM-inherited
     foreground/background re-checks, SVG `currentColor`, SVG `<text>`/`<tspan>`, and
     filled SVG `<path>`/`<polygon>` backdrops.
  5. `inline-style`: Flags `style="..."` attributes violating `owns_internal_spacing: true`.
  6. `undeclared-font-size` & `min-font-size`: Checks `font-size`, `font` shorthand
     (including `%`, `vw`, `calc()`, `var()`), parent-relative `em`, CSS `zoom` and
     `transform: scale(...)`, and SVG `viewBox` scaling on `<text>`/`<tspan>`.
  7. `undeclared-spacing`, `negative-margin`, `undeclared-radius`,
     `forbidden-overflow-hidden`, `external-stylesheet`, `missing-component-slot`.
  8. Strict baseline parity: fails closed on any new violation, any increased count,
     OR any stale baseline entry (`baseline_count > current_count`).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import fnmatch
import hashlib
import html as _html_mod
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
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
        "-webkit-text-fill-color",
        "-webkit-text-stroke-color",
        "text-emphasis-color",
        "-webkit-text-emphasis-color",
        "background-color",
        "border-color",
        "border-top-color",
        "border-right-color",
        "border-bottom-color",
        "border-left-color",
        "border-block-color",
        "border-block-start-color",
        "border-block-end-color",
        "border-inline-color",
        "border-inline-start-color",
        "border-inline-end-color",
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
        "scrollbar-color",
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
        "border-block",
        "border-block-start",
        "border-block-end",
        "border-inline",
        "border-inline-start",
        "border-inline-end",
        "border-image",
        "border-image-source",
        "outline",
        "box-shadow",
        "-webkit-box-shadow",
        "-moz-box-shadow",
        "text-shadow",
        "text-decoration",
        "text-emphasis",
        "-webkit-text-emphasis",
        "column-rule",
        "-webkit-text-stroke",
        "filter",
        "-webkit-filter",
        "backdrop-filter",
    }
)

CONTRAST_AFFECTING_PROPERTIES = frozenset(
    {
        "color",
        "-webkit-text-fill-color",
        "fill",
        "stroke",
        "background",
        "background-color",
        "background-image",
        "opacity",
        "fill-opacity",
        "filter",
        "-webkit-filter",
        "backdrop-filter",
        "mix-blend-mode",
        "background-blend-mode",
        "mask",
        "mask-image",
        "-webkit-mask",
        "-webkit-mask-image",
        "box-shadow",
        "-webkit-box-shadow",
        "-moz-box-shadow",
    }
)

SVG_COLOR_ATTRS = ("fill", "stroke", "color", "stop-color", "flood-color", "lighting-color")

# Colour-changing CSS filter functions (fail closed for contrast when applied)
COLOR_CHANGING_FILTER_FUNCTIONS = frozenset(
    {"brightness", "contrast", "invert", "grayscale", "sepia", "saturate", "hue-rotate"}
)

NON_COLOR_FILTER_FUNCTIONS = frozenset({"blur"})

NON_COLOR_SHORTHAND_KEYWORDS: Dict[str, frozenset[str]] = {
    "border": frozenset(
        {"none", "hidden", "dotted", "dashed", "solid", "double", "groove", "ridge", "inset", "outset", "thin", "medium", "thick"}
    ),
    "border-image": frozenset({"none", "fill", "stretch", "repeat", "round", "space", "auto", "/"}),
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
    "text-emphasis": frozenset(
        {"none", "filled", "open", "dot", "circle", "double-circle", "triangle", "sesame"}
    ),
    "text-stroke": frozenset({"none", "thin", "medium", "thick"}),
    "filter": frozenset({"none"}),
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

COLOR_LIKE_FUNCTIONS = GRADIENT_FUNCTIONS | frozenset(
    {
        "rgb",
        "rgba",
        "hsl",
        "hsla",
        "oklch",
        "oklab",
        "lab",
        "lch",
        "hwb",
        "color",
        "color-mix",
        "light-dark",
        "drop-shadow",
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

NESTED_AT_RULES = ("@media", "@supports", "@layer", "@container", "@scope")
ALLOWED_BLOCK_AT_RULES = frozenset({"@page", "@media"})
BENIGN_STATEMENT_AT_RULES = ("@charset", "@namespace")

# Unified fail-closed allowlist of supported CSS properties.
# Any CSS property not on this allowlist is unmodelled and fails closed with `unsupported-css-construct`
# (while still running colour/contrast/font diagnostics for detailed reporting).
ALLOWED_CSS_PROPERTIES = frozenset(
    {
        # Layout & box model (cannot overlay text or alter font size / contrast)
        "align-items",
        "box-sizing",
        "display",
        "flex",
        "flex-direction",
        "gap",
        "grid-column",
        "grid-template-columns",
        "grid-template-rows",
        "height",
        "justify-content",
        "margin",
        "margin-bottom",
        "margin-left",
        "margin-right",
        "margin-top",
        "max-height",
        "min-height",
        "overflow",
        "padding",
        "padding-bottom",
        "padding-left",
        "padding-right",
        "padding-top",
        "print-color-adjust",
        "-webkit-print-color-adjust",
        "size",
        "width",
        # Typography (modelled by font-size / font-weight / min-font-size checks)
        "font",
        "font-family",
        "font-size",
        "font-style",
        "font-weight",
        "letter-spacing",
        "line-height",
        "text-align",
        "text-transform",
        "white-space",
        # Colour, background & borders (modelled by token + cascade + WCAG AA contrast)
        "background",
        "background-color",
        "border",
        "border-bottom",
        "border-left",
        "border-radius",
        "border-right",
        "border-top",
        "border-color",
        "border-bottom-color",
        "border-left-color",
        "border-right-color",
        "border-top-color",
        "color",
        "fill",
        "opacity",
        "fill-opacity",
    }
)

# Modelled `display` property values (only those used & modelled on worker sheets)
ALLOWED_DISPLAY_VALUES = frozenset({"block", "flex", "grid", "inline-block"})

# Browser UA default font-size multipliers for tags that shrink text when no explicit font-size is set
UA_SHRUNK_FONT_TAGS: Dict[str, float] = {
    "small": 5.0 / 6.0,
    "h5": 0.83,
    "h6": 0.67,
}

# Unified fail-closed allowlist of supported HTML tags & attributes (outside <svg>)
ALLOWED_HTML_TAGS = frozenset(
    {
        "html",
        "head",
        "meta",
        "title",
        "style",
        "body",
        "header",
        "main",
        "section",
        "footer",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "p",
        "span",
        "b",
        "strong",
        "i",
        "em",
        "small",
        "br",
        "ul",
        "ol",
        "li",
        "svg",
    }
)
ALLOWED_HTML_ATTRS = frozenset(
    {
        "lang",
        "charset",
        "class",
        "id",
        "style",
        "role",
        "aria-hidden",
        "aria-label",
        "title",
        "name",
        "content",
    }
)

# Unified fail-closed allowlist of supported SVG elements, attributes, transforms, and linear path commands
_SVG_COMMON_ATTRS = frozenset(
    {
        "id",
        "class",
        "style",
        "fill",
        "fill-opacity",
        "stroke",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-dasharray",
        "opacity",
        "transform",
    }
)
ALLOWED_SVG_ATTRS_BY_TAG: Dict[str, frozenset[str]] = {
    "svg": frozenset(
        {"id", "class", "style", "viewbox", "width", "height", "aria-hidden", "role", "xmlns", "fill", "stroke", "opacity"}
    ),
    "g": _SVG_COMMON_ATTRS | frozenset({"font-family", "font-size", "font-weight", "text-anchor"}),
    "rect": _SVG_COMMON_ATTRS | frozenset({"x", "y", "width", "height", "rx", "ry"}),
    "circle": _SVG_COMMON_ATTRS | frozenset({"cx", "cy", "r"}),
    "ellipse": _SVG_COMMON_ATTRS | frozenset({"cx", "cy", "rx", "ry"}),
    "polygon": _SVG_COMMON_ATTRS | frozenset({"points"}),
    "path": _SVG_COMMON_ATTRS | frozenset({"d"}),
    "text": _SVG_COMMON_ATTRS | frozenset({"x", "y", "dx", "dy", "font-family", "font-size", "font-weight", "text-anchor"}),
    "tspan": _SVG_COMMON_ATTRS | frozenset({"x", "y", "dx", "dy", "font-family", "font-size", "font-weight", "text-anchor"}),
}
ALLOWED_SVG_TAGS = frozenset(ALLOWED_SVG_ATTRS_BY_TAG.keys())
ALLOWED_SVG_TRANSFORM_FUNCTIONS = frozenset({"translate", "scale", "rotate"})
SVG_LINEAR_PATH_COMMANDS = frozenset({"M", "m", "L", "l", "H", "h", "V", "v", "Z", "z"})
SVG_CURVED_PATH_COMMANDS = frozenset({"C", "c", "S", "s", "Q", "q", "T", "t", "A", "a"})
SVG_ALL_PATH_COMMANDS = SVG_LINEAR_PATH_COMMANDS | SVG_CURVED_PATH_COMMANDS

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

NON_VISIBLE_HTML_TAGS = frozenset({"#document", "html", "head", "title", "style", "script", "meta", "link"})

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
_CSS_SCALE_FN_RE = re.compile(r"scale([xy])?\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)", re.IGNORECASE)
_ATTR_SEL_RE = re.compile(
    r"^\[\s*([a-zA-Z0-9_:-]+)(?:\s*([~|^$*]?=)\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]\"']+))(?:\s+([iIsS]))?)?\s*\]$"
)
_CSS_HEX_ESCAPE_RE = re.compile(r"\\([0-9a-fA-F]{1,6})\s?")
_CSS_CHAR_ESCAPE_RE = re.compile(r"\\(.)")


@dataclass
class CSSDeclaration:
    prop: str
    value: str
    tokens: List[str]
    line: int = 0
    important: bool = False
    raw_prop: Optional[str] = None


@dataclass
class CSSRule:
    selectors: List[str]
    declarations: List[CSSDeclaration]
    at_rule: Optional[str] = None
    line: int = 0
    is_import: bool = False
    unsupported_reason: Optional[str] = None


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
# Deterministic CSS Tokenizer & Parser (fail-closed on nesting, escapes, @scope)
# ---------------------------------------------------------------------------

def _unescape_css_ident(ident: str) -> str:
    def _hex_repl(m: re.Match[str]) -> str:
        cp = int(m.group(1), 16)
        return chr(cp) if 0 < cp <= 0x10FFFF else "\ufffd"

    step1 = _CSS_HEX_ESCAPE_RE.sub(_hex_repl, ident)
    return _CSS_CHAR_ESCAPE_RE.sub(r"\1", step1)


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


def _contains_unquoted_brace(text: str) -> Optional[int]:
    """Return offset of first `{` outside strings/comments, or None."""
    quote: Optional[str] = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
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
            return i
        i += 1
    return None


def _split_top_level_with_offsets(text: str, delimiter: str) -> List[Tuple[str, int]]:
    """Split text by delimiter outside quotes/parens/brackets/braces, returning `(chunk, start_offset)`."""
    parts: List[Tuple[str, int]] = []
    buf: List[str] = []
    chunk_start = 0
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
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
        elif ch == "{":
            depth_brace += 1
            buf.append(ch)
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
            buf.append(ch)
        elif ch == delimiter and depth_paren == 0 and depth_bracket == 0 and depth_brace == 0:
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


def parse_css_declarations(block: str, base_line: int = 1) -> Tuple[List[CSSDeclaration], List[Tuple[int, str]]]:
    """Parse CSS declarations and return `(declarations, unsupported_constructs)`."""
    cleaned = _strip_css_comments(block)
    decls: List[CSSDeclaration] = []
    unsupported: List[Tuple[int, str]] = []
    for raw, offset in _split_top_level_with_offsets(cleaned, ";"):
        leading_ws = len(raw) - len(raw.lstrip())
        chunk = raw.strip()
        if not chunk:
            continue
        decl_line = base_line + cleaned[: offset + leading_ws].count("\n")
        if _contains_unquoted_brace(chunk) is not None:
            snippet = " ".join(chunk.split())[:80]
            unsupported.append((decl_line, f"nested CSS block in declaration body: {snippet}"))
            continue
        colon = chunk.find(":")
        if colon <= 0:
            continue
        raw_prop = chunk[:colon].strip()
        if "\\" in raw_prop:
            unsupported.append((decl_line, f"escaped CSS property name: {raw_prop}"))
            prop = _unescape_css_ident(raw_prop).strip().lower()
        else:
            prop = raw_prop.lower()
        val = chunk[colon + 1 :].strip()
        important = False
        m_imp = re.search(r"!\s*important\s*$", val, re.IGNORECASE)
        if m_imp:
            important = True
            val = val[: m_imp.start()].strip()
        if not prop or not val:
            continue
        decls.append(
            CSSDeclaration(
                prop=prop,
                value=val,
                tokens=_tokenize_css_value(val),
                line=decl_line,
                important=important,
                raw_prop=raw_prop if "\\" in raw_prop else None,
            )
        )
    return decls, unsupported


def parse_css_stylesheet(
    css: str,
    *,
    at_rule: Optional[str] = None,
    base_line: int = 1,
) -> List[CSSRule]:
    """Parse a CSS stylesheet into line-accurate CSSRule objects, fail-closed on nesting, @scope bare decls & unknown at-rules."""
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
            if prelude:
                # Trailing bare declaration without `;` (e.g., last decl directly inside `@scope`)
                decls, nested_errs = parse_css_declarations(prelude, base_line=rule_line)
                if decls:
                    rules.append(
                        CSSRule(
                            selectors=[at_rule or "(top-level)"],
                            declarations=decls,
                            at_rule=at_rule,
                            line=rule_line,
                        )
                    )
                rules.append(
                    CSSRule(
                        selectors=[at_rule or prelude],
                        declarations=[],
                        at_rule=at_rule,
                        line=rule_line,
                        unsupported_reason=f"direct bare declaration/statement inside {at_rule or 'stylesheet'}: {prelude}",
                    )
                )
                for nline, nreason in nested_errs:
                    rules.append(
                        CSSRule(
                            selectors=[at_rule or prelude],
                            declarations=[],
                            at_rule=at_rule,
                            line=nline,
                            unsupported_reason=nreason,
                        )
                    )
            break
        if cleaned[i] == ";":
            i += 1
            if not prelude:
                continue
            low_p = prelude.lower()
            if low_p.startswith("@import"):
                rules.append(
                    CSSRule(
                        selectors=[prelude],
                        declarations=[],
                        at_rule="@import",
                        line=rule_line,
                        is_import=True,
                    )
                )
            elif low_p.startswith("@"):
                at_head = low_p.split(None, 1)[0]
                if at_head not in BENIGN_STATEMENT_AT_RULES:
                    rules.append(
                        CSSRule(
                            selectors=[prelude],
                            declarations=[],
                            at_rule=prelude,
                            line=rule_line,
                            unsupported_reason=f"unrecognised statement at-rule: {prelude}",
                        )
                    )
            else:
                # Direct declaration inside `@scope` (or bare statement at stylesheet level):
                # lint its declarations AND fail closed so it can never be silently dropped.
                decls, nested_errs = parse_css_declarations(prelude, base_line=rule_line)
                if decls:
                    rules.append(
                        CSSRule(
                            selectors=[at_rule or "(top-level)"],
                            declarations=decls,
                            at_rule=at_rule,
                            line=rule_line,
                        )
                    )
                rules.append(
                    CSSRule(
                        selectors=[at_rule or prelude],
                        declarations=[],
                        at_rule=at_rule,
                        line=rule_line,
                        unsupported_reason=f"direct declaration inside {at_rule or 'stylesheet'}: {prelude}",
                    )
                )
                for nline, nreason in nested_errs:
                    rules.append(
                        CSSRule(
                            selectors=[at_rule or prelude],
                            declarations=[],
                            at_rule=at_rule,
                            line=nline,
                            unsupported_reason=nreason,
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
            at_head = lower_p.split(None, 1)[0].split("(", 1)[0]
            if at_head in NESTED_AT_RULES:
                if at_head not in ALLOWED_BLOCK_AT_RULES:
                    rules.append(
                        CSSRule(
                            selectors=[prelude],
                            declarations=[],
                            at_rule=prelude,
                            line=rule_line,
                            unsupported_reason=f"unsupported block at-rule not on allowlist: {prelude}",
                        )
                    )
                nested = parse_css_stylesheet(body, at_rule=prelude, base_line=body_base_line)
                if not nested and body.strip():
                    rules.append(
                        CSSRule(
                            selectors=[prelude],
                            declarations=[],
                            at_rule=prelude,
                            line=rule_line,
                            unsupported_reason=f"unparsed block body inside {at_head}",
                        )
                    )
                else:
                    rules.extend(nested)
            elif at_head == "@page":
                decls, nested_errs = parse_css_declarations(body, base_line=body_base_line)
                rules.append(
                    CSSRule(
                        selectors=[prelude],
                        declarations=decls,
                        at_rule=prelude,
                        line=rule_line,
                    )
                )
                for nline, nreason in nested_errs:
                    rules.append(
                        CSSRule(
                            selectors=[prelude],
                            declarations=[],
                            at_rule=prelude,
                            line=nline,
                            unsupported_reason=nreason,
                        )
                    )
            else:
                rules.append(
                    CSSRule(
                        selectors=[prelude],
                        declarations=[],
                        at_rule=prelude,
                        line=rule_line,
                        unsupported_reason=f"unrecognised block at-rule: {prelude}",
                    )
                )
        else:
            selectors = [" ".join(s.split()) for s in _split_top_level(prelude, ",") if s.strip()]
            decls, nested_errs = parse_css_declarations(body, base_line=body_base_line)
            rules.append(
                CSSRule(
                    selectors=selectors,
                    declarations=decls,
                    at_rule=at_rule,
                    line=rule_line,
                )
            )
            for nline, nreason in nested_errs:
                rules.append(
                    CSSRule(
                        selectors=selectors,
                        declarations=[],
                        at_rule=at_rule,
                        line=nline,
                        unsupported_reason=nreason,
                    )
                )
    return rules


# ---------------------------------------------------------------------------
# Color Parsing (Fail-Closed + Alpha-Aware + Generic Token Scan) & Contrast
# ---------------------------------------------------------------------------

def _clamp_byte(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _clamp_alpha(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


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


def _parse_alpha_token(raw: str) -> Optional[float]:
    s = raw.strip()
    if not s:
        return None
    try:
        if s.endswith("%"):
            return _clamp_alpha(float(s[:-1]) / 100.0)
        return _clamp_alpha(float(s))
    except ValueError:
        return None


def parse_color_rgba(token: str) -> Optional[Tuple[str, float]]:
    """Parse a CSS/SVG color token into `(#rrggbb, alpha)` or None if unparseable."""
    t = token.strip().lower()
    if not t or t in CSS_COLOR_KEYWORDS_IGNORE:
        return None

    m_hex = _HEX_RE.match(t)
    if m_hex:
        digits = m_hex.group(1)
        if len(digits) == 3:
            return ("#" + "".join(ch * 2 for ch in digits), 1.0)
        if len(digits) == 4:
            rgb_hex = "#" + "".join(ch * 2 for ch in digits[:3])
            alpha = int(digits[3] * 2, 16) / 255.0
            return (rgb_hex, alpha)
        if len(digits) == 6:
            return ("#" + digits, 1.0)
        if len(digits) == 8:
            rgb_hex = "#" + digits[:6]
            alpha = int(digits[6:8], 16) / 255.0
            return (rgb_hex, alpha)

    if t in CSS_NAMED_COLORS:
        return (CSS_NAMED_COLORS[t], 1.0)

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
                alpha = 1.0
                if len(parts) == 4:
                    parsed_a = _parse_alpha_token(parts[3])
                    if parsed_a is None:
                        return None
                    alpha = parsed_a
                return (f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}", alpha)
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
                alpha = 1.0
                if len(parts) == 4:
                    parsed_a = _parse_alpha_token(parts[3])
                    if parsed_a is None:
                        return None
                    alpha = parsed_a
                r, g, b = _hsl_to_rgb(h, s, l)
                return (f"#{r:02x}{g:02x}{b:02x}", alpha)
            except ValueError:
                return None

    return None


def normalize_color(token: str) -> Optional[str]:
    parsed = parse_color_rgba(token)
    return parsed[0] if parsed is not None else None


def composite_over(fg_hex: str, alpha: float, bg_hex: str) -> str:
    """Composite `fg_hex` with opacity `alpha` in [0, 1] over opaque `bg_hex` in sRGB."""
    a = _clamp_alpha(alpha)
    if a >= 1.0 - 1e-6:
        return fg_hex
    fr, fg, fb = int(fg_hex[1:3], 16), int(fg_hex[3:5], 16), int(fg_hex[5:7], 16)
    br, bg, bb = int(bg_hex[1:3], 16), int(bg_hex[3:5], 16), int(bg_hex[5:7], 16)
    rr = _clamp_byte(a * fr + (1.0 - a) * br)
    rg = _clamp_byte(a * fg + (1.0 - a) * bg)
    rb = _clamp_byte(a * fb + (1.0 - a) * bb)
    return f"#{rr:02x}{rg:02x}{rb:02x}"


def _is_numeric_or_length_or_angle(token: str) -> bool:
    t = token.strip().lower()
    if t == "0":
        return True
    return bool(_LEN_RE.match(t) or _ANGLE_RE.match(t) or _NUM_RE.match(t))


def _extract_gradient_colors(func_token: str) -> Tuple[List[Tuple[str, float]], List[str]]:
    """Parse colour stops inside a CSS gradient function, returning `(parsed_rgba, unparseable)`."""
    parsed: List[Tuple[str, float]] = []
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
            col = parse_color_rgba(subtok)
            if col is not None:
                parsed.append(col)
            else:
                unparseable.append(subtok)
    if not parsed and not unparseable:
        unparseable.append(func_token)
    return (parsed, unparseable)


def _extract_drop_shadow_colors(func_token: str) -> Tuple[List[Tuple[str, float]], List[str]]:
    """Parse colour token inside CSS `drop-shadow(...)` filter function."""
    parsed: List[Tuple[str, float]] = []
    unparseable: List[str] = []
    lpar = func_token.find("(")
    if lpar < 0 or not func_token.endswith(")"):
        return ([], [func_token])
    inner = func_token[lpar + 1 : -1].strip()
    for subtok in _tokenize_css_value(inner):
        low = subtok.strip().lower()
        if not low or low in CSS_COLOR_KEYWORDS_IGNORE:
            continue
        if _is_numeric_or_length_or_angle(low):
            continue
        col = parse_color_rgba(subtok)
        if col is not None:
            parsed.append(col)
        else:
            unparseable.append(subtok)
    return (parsed, unparseable)


def _inspect_filter_declaration(
    decl: CSSDeclaration,
) -> Tuple[List[Tuple[str, float]], List[str], float, List[str]]:
    """Inspect `filter`/`-webkit-filter`/`backdrop-filter`.

    Returns `(parsed_colors, unparseable_tokens, opacity_factor, contrast_altering_fns)`.
    """
    parsed: List[Tuple[str, float]] = []
    unparseable: List[str] = []
    opacity_factor = 1.0
    contrast_altering: List[str] = []

    for tok in _tokenize_css_value(decl.value):
        low = tok.strip().lower()
        if not low or low in CSS_COLOR_KEYWORDS_IGNORE or low == "none":
            continue
        lpar = low.find("(")
        if lpar > 0 and low.endswith(")"):
            fn_name = low[:lpar]
            inner = tok[lpar + 1 : -1].strip()
            if fn_name == "drop-shadow":
                ds_parsed, ds_unparseable = _extract_drop_shadow_colors(tok)
                parsed.extend(ds_parsed)
                unparseable.extend(ds_unparseable)
            elif fn_name == "opacity":
                p_op = _parse_alpha_token(inner)
                if p_op is None:
                    contrast_altering.append(tok)
                else:
                    opacity_factor = _clamp_alpha(opacity_factor * p_op)
            elif fn_name in COLOR_CHANGING_FILTER_FUNCTIONS:
                contrast_altering.append(tok)
            elif fn_name in NON_COLOR_FILTER_FUNCTIONS:
                continue
            else:
                unparseable.append(tok)
                contrast_altering.append(tok)
        else:
            unparseable.append(tok)
    return (parsed, unparseable, opacity_factor, contrast_altering)


def _shorthand_keyword_set(prop: str) -> frozenset[str]:
    if prop.startswith("border-image"):
        return NON_COLOR_SHORTHAND_KEYWORDS["border-image"]
    if prop.startswith("border") or prop == "column-rule":
        return NON_COLOR_SHORTHAND_KEYWORDS["border"]
    if prop == "outline":
        return NON_COLOR_SHORTHAND_KEYWORDS["outline"]
    if prop in ("box-shadow", "-webkit-box-shadow", "-moz-box-shadow", "text-shadow"):
        return NON_COLOR_SHORTHAND_KEYWORDS["shadow"]
    if prop in ("background", "background-image"):
        return NON_COLOR_SHORTHAND_KEYWORDS["background"]
    if prop == "text-decoration":
        return NON_COLOR_SHORTHAND_KEYWORDS["text-decoration"]
    if prop in ("text-emphasis", "-webkit-text-emphasis"):
        return NON_COLOR_SHORTHAND_KEYWORDS["text-emphasis"]
    if prop == "-webkit-text-stroke":
        return NON_COLOR_SHORTHAND_KEYWORDS["text-stroke"]
    if prop in ("filter", "-webkit-filter", "backdrop-filter"):
        return NON_COLOR_SHORTHAND_KEYWORDS["filter"]
    return frozenset()


def inspect_declaration_colors(decl: CSSDeclaration) -> Tuple[List[Tuple[str, float]], List[str], bool]:
    """Extract colours from a CSS declaration fail-closed.

    Returns `(parsed_rgba_list, unparseable_tokens, has_non_solid_bg)`.
    Also scans non-colour properties for colour-like syntax (hex, rgb/hsl/oklch/gradients).
    """
    prop = decl.prop
    parsed: List[Tuple[str, float]] = []
    unparseable: List[str] = []
    has_non_solid_bg = False

    if prop in PURE_COLOR_PROPERTIES:
        for segment in _split_top_level(decl.value, ","):
            for tok in _tokenize_css_value(segment.strip()):
                low = tok.strip().lower()
                if not low or low in CSS_COLOR_KEYWORDS_IGNORE:
                    continue
                col = parse_color_rgba(tok)
                if col is not None:
                    parsed.append(col)
                else:
                    unparseable.append(tok)
        return (parsed, unparseable, False)

    if prop in ("filter", "-webkit-filter", "backdrop-filter"):
        f_parsed, f_unparseable, _, _ = _inspect_filter_declaration(decl)
        return (f_parsed, f_unparseable, False)

    if prop in SHORTHAND_COLOR_PROPERTIES:
        allowed_kw = _shorthand_keyword_set(prop)
        for layer in _split_top_level(decl.value, ","):
            for tok in _tokenize_css_value(layer.strip()):
                low = tok.strip().lower()
                if not low or low in CSS_COLOR_KEYWORDS_IGNORE or low in allowed_kw:
                    continue
                if _is_numeric_or_length_or_angle(low):
                    continue
                if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
                    if prop in ("text-emphasis", "-webkit-text-emphasis"):
                        continue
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
                    if fn_name == "url" and prop in ("background", "background-image", "border-image", "border-image-source"):
                        has_non_solid_bg = True
                        unparseable.append(tok)
                        continue
                col = parse_color_rgba(tok)
                if col is not None:
                    parsed.append(col)
                else:
                    unparseable.append(tok)
        return (parsed, unparseable, has_non_solid_bg)

    # Generic fallback colour-syntax scan across ALL other CSS properties
    # (catches vendor-prefixed properties, custom properties, mask/list-style gradients, etc.)
    for layer in _split_top_level(decl.value, ","):
        for tok in _tokenize_css_value(layer.strip()):
            if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
                continue
            low = tok.strip().lower()
            if not low:
                continue
            if low.startswith("#"):
                col = parse_color_rgba(tok)
                if col is not None:
                    parsed.append(col)
                else:
                    unparseable.append(tok)
                continue
            lpar = low.find("(")
            if lpar > 0 and low.endswith(")"):
                fn_name = low[:lpar]
                if fn_name in GRADIENT_FUNCTIONS:
                    g_parsed, g_unparseable = _extract_gradient_colors(tok)
                    parsed.extend(g_parsed)
                    unparseable.extend(g_unparseable)
                elif fn_name == "drop-shadow":
                    ds_parsed, ds_unparseable = _extract_drop_shadow_colors(tok)
                    parsed.extend(ds_parsed)
                    unparseable.extend(ds_unparseable)
                elif fn_name in COLOR_LIKE_FUNCTIONS:
                    col = parse_color_rgba(tok)
                    if col is not None:
                        parsed.append(col)
                    else:
                        unparseable.append(tok)
    return (parsed, unparseable, False)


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


def parse_length_px(token: str, *, parent_font_size_px: Optional[float] = None) -> Optional[Tuple[float, str]]:
    """Return `(px_value, normalized_css_token)` for a CSS length (`em` resolved against `parent_font_size_px`)."""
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
    if unit == "rem":
        return (val * REM_TO_PX, t)
    if unit == "em":
        if parent_font_size_px is None:
            return None
        return (val * parent_font_size_px, t)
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


def _split_font_size_slash(token: str) -> str:
    """Extract `<font-size>` from `<font-size>/<line-height>` while respecting parentheses."""
    depth = 0
    for idx, ch in enumerate(token):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "/" and depth == 0:
            return token[:idx].strip()
    return token.strip()


def _parse_font_shorthand(
    tokens: Sequence[str],
    *,
    parent_font_size_px: Optional[float] = None,
) -> Tuple[Optional[Tuple[float, str]], Optional[int], Optional[str]]:
    """Parse CSS `font` shorthand fail-closed into `((px, css_tok), weight_or_None, unparseable_size_or_None)`."""
    if not tokens:
        return (None, None, None)
    if len(tokens) == 1 and tokens[0].strip().lower() in FONT_SYSTEM_KEYWORDS:
        return (None, None, None)
    weight: Optional[int] = None
    for tok in tokens:
        raw = tok.strip()
        low = raw.lower()
        if low in ("bold", "bolder"):
            weight = 700
            continue
        if _NUM_RE.match(low):
            try:
                num = int(float(low))
                if 100 <= num <= 1000:
                    weight = num
                    continue
            except ValueError:
                pass
        if low in FONT_STYLE_OR_VARIANT_KEYWORDS:
            continue
        size_part = _split_font_size_slash(raw)
        parsed = parse_length_px(size_part, parent_font_size_px=parent_font_size_px)
        if parsed is not None:
            return (parsed, weight, None)
        return (None, weight, size_part)
    return (None, weight, " ".join(tokens))


def _parse_css_scale_factor(transform_val: str) -> Tuple[float, bool]:
    """Return `(min_scale_factor, is_indeterminate)` from CSS `transform` value."""
    low = transform_val.strip().lower()
    if not low or low == "none":
        return (1.0, False)
    if any(fn in low for fn in ("matrix(", "matrix3d(", "scale3d(", "perspective(", "translatez(", "translate3d(")):
        return (1.0, True)
    scale = 1.0
    for m in _CSS_SCALE_FN_RE.finditer(low):
        s1 = abs(float(m.group(2)))
        s2 = abs(float(m.group(3))) if m.group(3) is not None else s1
        scale *= min(s1, s2)
    return (scale, False)


def _parse_css_scale_property(raw_val: str) -> Tuple[float, bool]:
    """Parse standalone CSS `scale` property (`0.5`, `50%`, `0.5 0.8`, `none`)."""
    low = raw_val.strip().lower()
    if not low or low in ("none", "initial", "unset", "inherit", "revert", "revert-layer"):
        return (1.0, False)
    factors: List[float] = []
    for tok in _tokenize_css_value(low):
        if tok.endswith("%"):
            try:
                factors.append(abs(float(tok[:-1]) / 100.0))
            except ValueError:
                return (1.0, True)
        elif _NUM_RE.match(tok):
            factors.append(abs(float(tok)))
        else:
            return (1.0, True)
    if not factors:
        return (1.0, True)
    return (min(factors), False)


# ---------------------------------------------------------------------------
# CSS Selector Matcher (Attribute Selectors, Specificity, No Pseudo Override)
# ---------------------------------------------------------------------------

def _selector_has_pseudo(selector: str) -> bool:
    """Return True if selector contains any pseudo-class/pseudo-element (`:` outside `[...]`)."""
    depth_br = 0
    quote: Optional[str] = None
    for ch in selector:
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "[":
            depth_br += 1
        elif ch == "]":
            depth_br = max(0, depth_br - 1)
        elif ch == ":" and depth_br == 0:
            return True
    return False


def _tokenize_simple_selector(simple: str) -> Optional[Tuple[Optional[str], List[str], List[str], List[str]]]:
    """Parse a static (non-pseudo, non-escaped) simple selector into `(tag, ids, classes, attr_exprs)`."""
    if "\\" in simple:
        return None
    if _selector_has_pseudo(simple):
        return None
    base = simple.strip()
    if not base:
        return None

    tag: Optional[str] = None
    ids: List[str] = []
    classes: List[str] = []
    attrs: List[str] = []
    i = 0
    n = len(base)
    if base[0] == "*":
        tag = "*"
        i = 1
    elif base[0] not in (".", "#", "["):
        m_tag = re.match(r"^[a-zA-Z][a-zA-Z0-9_-]*", base)
        if not m_tag:
            return None
        tag = m_tag.group(0).lower()
        i = m_tag.end()

    while i < n:
        ch = base[i]
        if ch == "#":
            m_id = re.match(r"^#([a-zA-Z0-9_-]+)", base[i:])
            if not m_id:
                return None
            ids.append(m_id.group(1))
            i += m_id.end()
        elif ch == ".":
            m_cl = re.match(r"^\.([a-zA-Z0-9_-]+)", base[i:])
            if not m_cl:
                return None
            classes.append(m_cl.group(1))
            i += m_cl.end()
        elif ch == "[":
            end = base.find("]", i)
            if end < 0:
                return None
            expr = base[i : end + 1]
            if not _ATTR_SEL_RE.match(expr):
                return None
            attrs.append(expr)
            i = end + 1
        else:
            return None
    return (tag, ids, classes, attrs)


def _match_attr_expr(node: DOMNode, expr: str) -> bool:
    m = _ATTR_SEL_RE.match(expr)
    if not m:
        return False
    attr_name = m.group(1).lower()
    if attr_name not in node.attrs:
        return False
    op = m.group(2)
    if op is None:
        return True
    expected = m.group(3) if m.group(3) is not None else (m.group(4) if m.group(4) is not None else (m.group(5) or ""))
    actual = node.attrs[attr_name]
    if m.group(6) and m.group(6).lower() == "i":
        actual = actual.lower()
        expected = expected.lower()
    if op == "=":
        return actual == expected
    if op == "~=":
        return expected in actual.split()
    if op == "|=":
        return actual == expected or actual.startswith(expected + "-")
    if op == "^=":
        return bool(expected) and actual.startswith(expected)
    if op == "$=":
        return bool(expected) and actual.endswith(expected)
    if op == "*=":
        return bool(expected) and expected in actual
    return False


def _matches_simple_selector(node: DOMNode, simple: str) -> bool:
    if node.tag == "#document":
        return False
    parsed = _tokenize_simple_selector(simple)
    if parsed is None:
        return False
    tag, ids, classes, attrs = parsed
    if tag and tag != "*" and node.tag != tag:
        return False
    for id_val in ids:
        if node.attrs.get("id") != id_val:
            return False
    for cl in classes:
        if cl not in node.classes:
            return False
    for expr in attrs:
        if not _match_attr_expr(node, expr):
            return False
    return True


def _parse_selector_chain(selector: str) -> Optional[List[Tuple[Optional[str], str]]]:
    """Parse selector into list of `(combinator_before, simple_selector)` pairs respecting `[...]`."""
    s = selector.strip()
    if not s or s.startswith("@") or "\\" in s:
        return None
    tokens: List[str] = []
    buf: List[str] = []
    depth_br = 0
    quote: Optional[str] = None
    for ch in s:
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "[":
            depth_br += 1
            buf.append(ch)
        elif ch == "]":
            depth_br = max(0, depth_br - 1)
            buf.append(ch)
        elif depth_br == 0 and ch in (">", "+", "~"):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        elif depth_br == 0 and ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    if not tokens:
        return None
    chain: List[Tuple[Optional[str], str]] = []
    comb: Optional[str] = None
    for tok in tokens:
        if tok in (">", "+", "~"):
            comb = tok
        else:
            if _tokenize_simple_selector(tok) is None:
                return None
            if comb is None and chain:
                comb = " "
            chain.append((comb, tok))
            comb = None
    return chain


def selector_specificity(selector: str) -> Tuple[int, int, int]:
    """Compute CSS `(ids, classes+attrs, tags)` specificity tuple."""
    chain = _parse_selector_chain(selector)
    if not chain:
        return (0, 0, 0)
    a = b = c = 0
    for _, simple in chain:
        parsed = _tokenize_simple_selector(simple)
        if parsed is None:
            continue
        tag, ids, classes, attrs = parsed
        a += len(ids)
        b += len(classes) + len(attrs)
        if tag and tag != "*":
            c += 1
    return (a, b, c)


def _prev_element_sibling(node: DOMNode) -> Optional[DOMNode]:
    if node.parent is None:
        return None
    siblings = node.parent.children
    for idx, sib in enumerate(siblings):
        if sib is node:
            return siblings[idx - 1] if idx > 0 else None
    return None


def selector_matches_node(node: DOMNode, selector: str) -> bool:
    """Return True if a static CSS selector matches the given DOMNode."""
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
    parsed = _tokenize_simple_selector(chain[-1][1])
    if not parsed:
        return False
    return (parsed[0] or "") in SVG_NON_TEXT_SHAPES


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
# CSS Cascade Resolver (Specificity, !important, Reset Values, Separate BG layers)
# ---------------------------------------------------------------------------

def _iter_dom(node: DOMNode) -> Iterable[DOMNode]:
    yield node
    for child in node.children:
        yield from _iter_dom(child)


def _compute_node_styles(
    all_nodes: Sequence[DOMNode],
    stylesheet_rules: Sequence[CSSRule],
) -> Dict[int, Dict[str, Any]]:
    """Resolve cascaded CSS + inline + HTML-attribute properties per DOM node (top-down for `em`)."""
    styles: Dict[int, Dict[str, Any]] = {}
    for node in all_nodes:
        # Parent font-size already computed since `_iter_dom` visits parents before children
        parent_fs: Optional[float] = None
        anc = node.parent
        while anc is not None and anc.tag != "#document":
            pst = styles.get(id(anc))
            if pst and pst["font_size_px"] is not None:
                parent_fs = float(pst["font_size_px"])
                break
            anc = anc.parent
        if parent_fs is None:
            parent_fs = REM_TO_PX

        candidates: List[Tuple[Tuple[int, int, Tuple[int, int, int], int], CSSDeclaration]] = []
        order = 0

        # HTML presentation attributes (lowest cascade priority)
        if "bgcolor" in node.attrs and node.attrs["bgcolor"].strip():
            raw_bg = node.attrs["bgcolor"].strip()
            candidates.append(
                (
                    (0, -1, (0, 0, 0), order),
                    CSSDeclaration(prop="background-color", value=raw_bg, tokens=[raw_bg], line=node.line),
                )
            )
            order += 1
        if "background" in node.attrs and node.attrs["background"].strip():
            raw_bgi = node.attrs["background"].strip()
            candidates.append(
                (
                    (0, -1, (0, 0, 0), order),
                    CSSDeclaration(prop="background-image", value=f"url({raw_bgi})", tokens=[f"url({raw_bgi})"], line=node.line),
                )
            )
            order += 1
        if node.tag == "font" and "color" in node.attrs and node.attrs["color"].strip():
            raw_fc = node.attrs["color"].strip()
            candidates.append(
                (
                    (0, -1, (0, 0, 0), order),
                    CSSDeclaration(prop="color", value=raw_fc, tokens=[raw_fc], line=node.line),
                )
            )
            order += 1
        if node.tag == "body" and "text" in node.attrs and node.attrs["text"].strip():
            raw_bt = node.attrs["text"].strip()
            candidates.append(
                (
                    (0, -1, (0, 0, 0), order),
                    CSSDeclaration(prop="color", value=raw_bt, tokens=[raw_bt], line=node.line),
                )
            )
            order += 1

        # Stylesheet rules sorted by real CSS cascade (static selectors only; pseudo rules never override normal state)
        for rule in stylesheet_rules:
            if rule.unsupported_reason or rule.is_import:
                continue
            if rule.at_rule is not None and rule.at_rule.lower().startswith("@page"):
                continue
            matched_specs = [
                selector_specificity(sel)
                for sel in rule.selectors
                if selector_matches_node(node, sel)
            ]
            if not matched_specs:
                continue
            best_spec = max(matched_specs)
            for decl in rule.declarations:
                candidates.append(((1 if decl.important else 0, 0, best_spec, order), decl))
                order += 1

        # Inline styles beat normal stylesheet rules; !important inline beats !important stylesheet
        if "style" in node.attrs and node.attrs["style"].strip():
            in_decls, _ = parse_css_declarations(node.attrs["style"], base_line=node.line)
            for decl in in_decls:
                candidates.append(((1 if decl.important else 0, 1, (0, 0, 0), order), decl))
                order += 1

        candidates.sort(key=lambda item: item[0])

        st: Dict[str, Any] = {
            "background": None,                  # (hex, alpha) from background-color / background
            "background_color_indeterminate": False,
            "background_image_indeterminate": False,
            "background_indeterminate": False,
            "color": None,                       # (hex, alpha) or None (inherit)
            "color_indeterminate": False,
            "fill": None,                        # (hex, alpha)
            "opacity": 1.0,
            "fill_opacity": 1.0,
            "filter_opacity": 1.0,
            "filter_indeterminate": False,
            "blend_indeterminate": False,
            "mask_indeterminate": False,
            "inset_shadow_indeterminate": False,
            "font_size_px": None,
            "ua_scaled_font": False,
            "font_weight": None,
            "zoom": 1.0,
            "css_scale": 1.0,
            "transform_scale": 1.0,
            "transform_indeterminate": False,
            "max_height_px": None,
            "width_px": None,
            "height_px": None,
        }
        for _, decl in candidates:
            low_val = decl.value.strip().lower()
            if decl.prop == "background":
                # Shorthand resets both background-color and background-image before applying specified values
                st["background"] = None
                st["background_color_indeterminate"] = False
                st["background_image_indeterminate"] = False
                if low_val not in ("none", "transparent", "inherit", "initial", "unset", "revert", "revert-layer"):
                    cols, unparseable, non_solid = inspect_declaration_colors(decl)
                    if non_solid:
                        st["background_image_indeterminate"] = True
                    if unparseable:
                        st["background_color_indeterminate"] = True
                    if cols and not non_solid:
                        st["background"] = cols[0]
            elif decl.prop == "background-color":
                # Only updates background-color layer; NEVER clears background_image_indeterminate!
                if low_val in ("transparent", "none", "inherit", "initial", "unset", "revert", "revert-layer"):
                    st["background"] = None
                    st["background_color_indeterminate"] = False
                else:
                    cols, unparseable, _ = inspect_declaration_colors(decl)
                    if unparseable:
                        st["background"] = None
                        st["background_color_indeterminate"] = True
                    elif cols:
                        st["background"] = cols[0]
                        st["background_color_indeterminate"] = False
            elif decl.prop == "background-image":
                if low_val in ("none", "initial", "unset", "revert", "revert-layer"):
                    st["background_image_indeterminate"] = False
                else:
                    _, unparseable, non_solid = inspect_declaration_colors(decl)
                    st["background_image_indeterminate"] = bool(non_solid or unparseable or low_val)
            elif decl.prop in ("color", "-webkit-text-fill-color"):
                if low_val in ("inherit", "currentcolor", "unset", "revert", "revert-layer"):
                    st["color"] = None
                    st["color_indeterminate"] = False
                elif low_val == "initial":
                    st["color"] = ("#000000", 1.0)
                    st["color_indeterminate"] = False
                elif low_val == "transparent":
                    st["color"] = ("#000000", 0.0)
                    st["color_indeterminate"] = False
                else:
                    cols, unparseable, _ = inspect_declaration_colors(decl)
                    if unparseable:
                        st["color"] = None
                        st["color_indeterminate"] = True
                    elif cols:
                        st["color"] = cols[0]
                        st["color_indeterminate"] = False
            elif decl.prop == "fill":
                if low_val in ("none", "revert", "revert-layer"):
                    st["fill"] = None
                else:
                    cols, _, _ = inspect_declaration_colors(decl)
                    if cols:
                        st["fill"] = cols[0]
            elif decl.prop == "opacity":
                if low_val in ("initial", "unset", "inherit", "revert", "revert-layer"):
                    st["opacity"] = 1.0
                else:
                    parsed_op = _parse_alpha_token(decl.value)
                    if parsed_op is not None:
                        st["opacity"] = parsed_op
                    else:
                        st["filter_indeterminate"] = True
            elif decl.prop == "fill-opacity":
                if low_val in ("initial", "unset", "inherit", "revert", "revert-layer"):
                    st["fill_opacity"] = 1.0
                else:
                    parsed_fo = _parse_alpha_token(decl.value)
                    if parsed_fo is not None:
                        st["fill_opacity"] = parsed_fo
                    else:
                        st["filter_indeterminate"] = True
            elif decl.prop in ("filter", "-webkit-filter", "backdrop-filter"):
                if low_val in ("none", "initial", "unset", "revert", "revert-layer"):
                    st["filter_opacity"] = 1.0
                    st["filter_indeterminate"] = False
                else:
                    _, _, f_op, f_alt = _inspect_filter_declaration(decl)
                    st["filter_opacity"] = f_op
                    st["filter_indeterminate"] = bool(f_alt)
            elif decl.prop in ("mix-blend-mode", "background-blend-mode"):
                if low_val in ("normal", "initial", "unset", "inherit", "revert", "revert-layer"):
                    st["blend_indeterminate"] = False
                else:
                    st["blend_indeterminate"] = True
            elif decl.prop in ("mask", "mask-image", "-webkit-mask", "-webkit-mask-image"):
                if low_val in ("none", "initial", "unset", "inherit", "revert", "revert-layer"):
                    st["mask_indeterminate"] = False
                else:
                    st["mask_indeterminate"] = True
            elif decl.prop in ("box-shadow", "-webkit-box-shadow", "-moz-box-shadow"):
                if low_val in ("none", "initial", "unset", "inherit", "revert", "revert-layer"):
                    st["inset_shadow_indeterminate"] = False
                else:
                    has_inset = any(
                        "inset" in [t.lower() for t in _tokenize_css_value(layer)]
                        for layer in _split_top_level(decl.value, ",")
                    )
                    if has_inset:
                        st["inset_shadow_indeterminate"] = True
            elif decl.prop == "font-size" and decl.tokens:
                parsed = parse_length_px(decl.tokens[0], parent_font_size_px=parent_fs)
                if parsed is not None:
                    st["font_size_px"] = parsed[0]
            elif decl.prop == "font":
                parsed, weight, _ = _parse_font_shorthand(decl.tokens, parent_font_size_px=parent_fs)
                if parsed is not None:
                    st["font_size_px"] = parsed[0]
                if weight is not None:
                    st["font_weight"] = weight
            elif decl.prop == "font-weight":
                st["font_weight"] = _parse_font_weight(decl.value)
            elif decl.prop == "zoom":
                if low_val in ("normal", "initial", "unset", "revert", "revert-layer"):
                    st["zoom"] = 1.0
                else:
                    p_z = _parse_alpha_token(decl.value) if decl.value.strip().endswith("%") else None
                    if p_z is None and _NUM_RE.match(low_val):
                        p_z = max(0.0, float(low_val))
                    if p_z is not None:
                        st["zoom"] = p_z
            elif decl.prop == "scale":
                sc_p, indet_p = _parse_css_scale_property(decl.value)
                st["css_scale"] = sc_p
                if indet_p:
                    st["transform_indeterminate"] = True
            elif decl.prop in ("transform", "-webkit-transform", "-moz-transform"):
                sc, indet = _parse_css_scale_factor(decl.value)
                st["transform_scale"] = sc
                st["transform_indeterminate"] = indet
            elif decl.prop == "max-height" and decl.tokens:
                p_mh = parse_length_px(decl.tokens[0], parent_font_size_px=parent_fs)
                if p_mh is not None:
                    st["max_height_px"] = p_mh[0]
            elif decl.prop == "width" and decl.tokens:
                p_w = parse_length_px(decl.tokens[0], parent_font_size_px=parent_fs)
                if p_w is not None:
                    st["width_px"] = p_w[0]
            elif decl.prop == "height" and decl.tokens:
                p_h = parse_length_px(decl.tokens[0], parent_font_size_px=parent_fs)
                if p_h is not None:
                    st["height_px"] = p_h[0]

        if st["font_size_px"] is None and node.tag in UA_SHRUNK_FONT_TAGS:
            st["font_size_px"] = parent_fs * UA_SHRUNK_FONT_TAGS[node.tag]
            st["ua_scaled_font"] = True

        st["background_indeterminate"] = (
            st["background_color_indeterminate"]
            or st["background_image_indeterminate"]
            or st["inset_shadow_indeterminate"]
        )
        styles[id(node)] = st
    return styles


def _resolve_inherited_background(
    node: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
) -> Tuple[Optional[str], bool]:
    """Walk up DOM ancestors, compositing translucent backgrounds over ancestor solid backgrounds."""
    chain: List[Tuple[str, float]] = []
    cur: Optional[DOMNode] = node
    while cur is not None and cur.tag != "#document":
        st = node_styles.get(id(cur))
        if st:
            if (
                st["background_indeterminate"]
                or st["filter_indeterminate"]
                or st["blend_indeterminate"]
                or st["mask_indeterminate"]
            ):
                return (None, True)
            if st["background"] is not None:
                bg_hex, bg_alpha = st["background"]
                chain.append((bg_hex, bg_alpha))
                if bg_alpha >= 1.0 - 1e-6:
                    eff = bg_hex
                    for top_hex, top_alpha in reversed(chain[:-1]):
                        eff = composite_over(top_hex, top_alpha, eff)
                    return (eff, False)
        cur = cur.parent
    return (None, True)


def _resolve_inherited_color(
    node: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
) -> Tuple[Optional[Tuple[str, float]], bool]:
    cur: Optional[DOMNode] = node
    while cur is not None and cur.tag != "#document":
        st = node_styles.get(id(cur))
        if st:
            if st["color_indeterminate"]:
                return (None, True)
            if st["color"] is not None:
                return (st["color"], False)
        cur = cur.parent
    return (None, False)


def _resolve_effective_opacity(
    node: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
) -> Tuple[float, bool]:
    op = 1.0
    indet = False
    cur: Optional[DOMNode] = node
    while cur is not None and cur.tag != "#document":
        st = node_styles.get(id(cur))
        if st:
            if st["filter_indeterminate"] or st["blend_indeterminate"] or st["mask_indeterminate"]:
                indet = True
            op *= float(st["opacity"]) * float(st["filter_opacity"])
        if "opacity" in cur.attrs:
            parsed_attr = _parse_alpha_token(cur.attrs["opacity"])
            if parsed_attr is not None:
                op *= parsed_attr
        cur = cur.parent
    return (_clamp_alpha(op), indet)


def _resolve_inherited_font(
    node: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
) -> Tuple[float, int]:
    size_px: Optional[float] = None
    weight: Optional[int] = None
    scale = 1.0
    cur: Optional[DOMNode] = node
    while cur is not None and cur.tag != "#document":
        st = node_styles.get(id(cur))
        if st:
            if size_px is None and st["font_size_px"] is not None:
                size_px = float(st["font_size_px"])
            if weight is None and st["font_weight"] is not None:
                weight = int(st["font_weight"])
            scale *= float(st["zoom"]) * float(st["css_scale"]) * float(st["transform_scale"])
        cur = cur.parent
    base_size = size_px if size_px is not None else 10.0 * PT_TO_PX
    return (base_size * scale, weight if weight is not None else 400)


# ---------------------------------------------------------------------------
# SVG 2D Affine Transform Matrix & Exact Path Geometry Helpers
# ---------------------------------------------------------------------------

AffineMatrix = Tuple[float, float, float, float, float, float]
IDENTITY_MATRIX: AffineMatrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(m1: AffineMatrix, m2: AffineMatrix) -> AffineMatrix:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _mat_apply(m: AffineMatrix, x: float, y: float) -> Tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _mat_inv(m: AffineMatrix) -> Optional[AffineMatrix]:
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) <= 1e-12:
        return None
    inv_det = 1.0 / det
    return (
        d * inv_det,
        -b * inv_det,
        -c * inv_det,
        a * inv_det,
        (c * f - d * e) * inv_det,
        (b * e - a * f) * inv_det,
    )


def _mat_is_positive_axis_aligned(m: AffineMatrix) -> bool:
    a, b, c, d, _, _ = m
    return abs(b) <= 1e-6 and abs(c) <= 1e-6 and a > 1e-6 and d > 1e-6


def _mat_axis_scales(m: AffineMatrix) -> Tuple[float, float]:
    a, b, c, d, _, _ = m
    return (math.hypot(a, b), math.hypot(c, d))


_SVG_TRANSFORM_ITEM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_SVG_NUM_TOKEN_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _parse_svg_transform_matrix(raw: str) -> Tuple[AffineMatrix, Optional[str]]:
    """Parse SVG transform list strictly left-to-right into a 2D affine matrix.

    Only `translate`, `scale`, and `rotate` are on the allowlist; any other
    transform (`matrix`, `skewX`, `skewY`, syntax errors, or singular scale)
    returns a non-None error reason so callers fail closed.
    """
    s = raw.strip()
    if not s:
        return (IDENTITY_MATRIX, None)
    mat: AffineMatrix = IDENTITY_MATRIX
    pos = 0
    n = len(s)
    found_any = False
    while pos < n:
        while pos < n and (s[pos].isspace() or s[pos] == ","):
            pos += 1
        if pos >= n:
            break
        m = _SVG_TRANSFORM_ITEM_RE.match(s, pos)
        if not m:
            return (mat, f"unparseable SVG transform syntax: {s[pos:][:60]}")
        pos = m.end()
        found_any = True
        fn = m.group(1)
        fn_low = fn.lower()
        if fn_low not in ALLOWED_SVG_TRANSFORM_FUNCTIONS:
            return (mat, f"unsupported SVG transform function '{fn}(...)' not on allowlist")
        arg_str = m.group(2).strip()
        raw_parts = [p for p in re.split(r"[\s,]+", arg_str) if p]
        if not raw_parts:
            return (mat, f"SVG transform '{fn}()' missing arguments")
        nums: List[float] = []
        for p in raw_parts:
            if not _SVG_NUM_TOKEN_RE.fullmatch(p):
                return (mat, f"unparseable argument '{p}' in SVG transform '{fn}(...)'")
            nums.append(float(p))
        if fn_low == "translate":
            if len(nums) not in (1, 2):
                return (mat, f"invalid argument count for translate(): {raw_parts}")
            tx = nums[0]
            ty = nums[1] if len(nums) == 2 else 0.0
            mat = _mat_mul(mat, (1.0, 0.0, 0.0, 1.0, tx, ty))
        elif fn_low == "scale":
            if len(nums) not in (1, 2):
                return (mat, f"invalid argument count for scale(): {raw_parts}")
            sx = nums[0]
            sy = nums[1] if len(nums) == 2 else sx
            mat = _mat_mul(mat, (sx, 0.0, 0.0, sy, 0.0, 0.0))
        elif fn_low == "rotate":
            if len(nums) not in (1, 3):
                return (mat, f"invalid argument count for rotate(): {raw_parts}")
            rad = math.radians(nums[0])
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            rot: AffineMatrix = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
            if len(nums) == 3:
                cx, cy = nums[1], nums[2]
                rot = _mat_mul(_mat_mul((1.0, 0.0, 0.0, 1.0, cx, cy), rot), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            mat = _mat_mul(mat, rot)
    if not found_any:
        return (mat, f"unparseable SVG transform: {raw}")
    if _mat_inv(mat) is None:
        return (mat, f"singular/zero-area SVG transform: {raw}")
    return (mat, None)


def _parse_svg_points(raw: str) -> List[Tuple[float, float]]:
    nums = [float(m) for m in _SVG_NUM_TOKEN_RE.findall(raw)]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def _svg_arc_sample_points(
    x1: float,
    y1: float,
    rx_in: float,
    ry_in: float,
    phi_deg: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> List[Tuple[float, float]]:
    """Compute exact SVG 1.1 Appendix F.6.5 elliptical arc points + exact axis extrema."""
    if abs(x1 - x2) <= 1e-9 and abs(y1 - y2) <= 1e-9:
        return [(x1, y1)]
    rx = abs(rx_in)
    ry = abs(ry_in)
    if rx <= 1e-9 or ry <= 1e-9:
        return [(x1, y1), (x2, y2)]

    phi = math.radians(phi_deg % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)
    dx2 = (x1 - x2) / 2.0
    dy2 = (y1 - y2) / 2.0
    x1p = cos_phi * dx2 + sin_phi * dy2
    y1p = -sin_phi * dx2 + cos_phi * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    rx2, ry2 = rx * rx, ry * ry
    x1p2, y1p2 = x1p * x1p, y1p * y1p
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = rx2 * y1p2 + ry2 * x1p2
    coef = math.sqrt(num / den) if den > 1e-12 else 0.0
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) / 2.0
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) / 2.0

    def _vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        cos_v = max(-1.0, min(1.0, dot / (mag or 1e-12)))
        ang = math.acos(cos_v)
        return -ang if (ux * vy - uy * vx) < 0 else ang

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _vec_angle(1.0, 0.0, ux, uy)
    dtheta = _vec_angle(ux, uy, vx, vy)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    def _pt_at(t: float) -> Tuple[float, float]:
        ct, st = math.cos(t), math.sin(t)
        return (
            cx + rx * ct * cos_phi - ry * st * sin_phi,
            cy + rx * ct * sin_phi + ry * st * cos_phi,
        )

    pts: List[Tuple[float, float]] = [(x1, y1), (x2, y2)]
    steps = 16
    for k in range(1, steps):
        pts.append(_pt_at(theta1 + dtheta * (k / steps)))

    # Include exact analytical x/y extrema that lie within the swept angle [theta1, theta1 + dtheta]
    t_candidates = [
        math.atan2(-ry * sin_phi, rx * cos_phi),
        math.atan2(ry * cos_phi, rx * sin_phi),
    ]
    lo_t, hi_t = (theta1, theta1 + dtheta) if dtheta >= 0 else (theta1 + dtheta, theta1)
    for base_t in t_candidates:
        for k in range(-4, 5):
            cand = base_t + k * math.pi
            if lo_t - 1e-9 <= cand <= hi_t + 1e-9:
                pts.append(_pt_at(cand))
    return pts


def _parse_svg_path_geometry(
    d_attr: str,
) -> Tuple[List[List[Tuple[float, float]]], List[Tuple[float, float]], bool, Optional[str]]:
    """Strictly parse SVG path `d` attribute.

    Returns `(subpaths, conservative_points, has_curves_or_arcs, error_reason)`.
    - Linear-only single-subpath paths (`M/m/L/l/H/h/V/v/Z/z`) yield exact polygon vertices.
    - Curved/arc commands (`C/c/S/s/Q/q/T/t/A/a`) set `has_curves_or_arcs=True` and record
      mathematically conservative envelope points (control points + exact elliptical arc extrema).
    - Unknown commands or malformed numbers return a non-None `error_reason` (fail closed).
    """
    s = d_attr
    n = len(s)
    pos = 0

    def _skip_sep() -> None:
        nonlocal pos
        while pos < n and (s[pos].isspace() or s[pos] == ","):
            pos += 1

    def _read_num() -> Optional[float]:
        nonlocal pos
        _skip_sep()
        m = _SVG_NUM_TOKEN_RE.match(s, pos)
        if not m:
            return None
        pos = m.end()
        return float(m.group(0))

    def _read_flag() -> Optional[int]:
        nonlocal pos
        _skip_sep()
        if pos < n and s[pos] in ("0", "1"):
            val = int(s[pos])
            pos += 1
            return val
        return None

    subpaths: List[List[Tuple[float, float]]] = []
    cur_subpath: List[Tuple[float, float]] = []
    conservative_pts: List[Tuple[float, float]] = []
    has_curves_or_arcs = False

    cmd = ""
    prev_cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl_x, last_ctrl_y = 0.0, 0.0

    def _start_subpath(x: float, y: float) -> None:
        nonlocal cur_subpath, sx, sy
        if cur_subpath:
            subpaths.append(cur_subpath)
        cur_subpath = [(x, y)]
        conservative_pts.append((x, y))
        sx, sy = x, y

    while True:
        _skip_sep()
        if pos >= n:
            break
        ch = s[pos]
        if ch.isalpha():
            if ch not in SVG_ALL_PATH_COMMANDS:
                return ([], [], True, f"unsupported SVG path command '{ch}' in d={d_attr[:60]!r}")
            cmd = ch
            pos += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
                if cur_subpath:
                    subpaths.append(cur_subpath)
                    cur_subpath = []
                prev_cmd = cmd
                continue
        elif not cmd:
            return ([], [], True, f"SVG path missing initial command in d={d_attr[:60]!r}")

        if cmd in ("M", "m"):
            x = _read_num()
            y = _read_num()
            if x is None or y is None:
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            cx, cy = (x, y) if cmd == "M" else (cx + x, cy + y)
            _start_subpath(cx, cy)
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x = _read_num()
            y = _read_num()
            if x is None or y is None:
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            cx, cy = (x, y) if cmd == "L" else (cx + x, cy + y)
            cur_subpath.append((cx, cy))
            conservative_pts.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            x = _read_num()
            if x is None:
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            cx = x if cmd == "H" else (cx + x)
            cur_subpath.append((cx, cy))
            conservative_pts.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            y = _read_num()
            if y is None:
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            cy = y if cmd == "V" else (cy + y)
            cur_subpath.append((cx, cy))
            conservative_pts.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            has_curves_or_arcs = True
            vals = [_read_num() for _ in range(6)]
            if any(v is None for v in vals):
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            x1, y1, x2, y2, x, y = vals  # type: ignore[misc]
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            conservative_pts.extend([(cx, cy), (x1, y1), (x2, y2), (x, y)])
            last_ctrl_x, last_ctrl_y = x2, y2
            cx, cy = x, y
            cur_subpath.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            has_curves_or_arcs = True
            vals = [_read_num() for _ in range(4)]
            if any(v is None for v in vals):
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            x2, y2, x, y = vals  # type: ignore[misc]
            if cmd == "s":
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            if prev_cmd in ("C", "c", "S", "s"):
                x1, y1 = 2.0 * cx - last_ctrl_x, 2.0 * cy - last_ctrl_y
            else:
                x1, y1 = cx, cy
            conservative_pts.extend([(cx, cy), (x1, y1), (x2, y2), (x, y)])
            last_ctrl_x, last_ctrl_y = x2, y2
            cx, cy = x, y
            cur_subpath.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            has_curves_or_arcs = True
            vals = [_read_num() for _ in range(4)]
            if any(v is None for v in vals):
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            x1, y1, x, y = vals  # type: ignore[misc]
            if cmd == "q":
                x1, y1 = cx + x1, cy + y1
                x, y = cx + x, cy + y
            conservative_pts.extend([(cx, cy), (x1, y1), (x, y)])
            last_ctrl_x, last_ctrl_y = x1, y1
            cx, cy = x, y
            cur_subpath.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            has_curves_or_arcs = True
            vals = [_read_num() for _ in range(2)]
            if any(v is None for v in vals):
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            x, y = vals  # type: ignore[misc]
            if cmd == "t":
                x, y = cx + x, cy + y
            if prev_cmd in ("Q", "q", "T", "t"):
                x1, y1 = 2.0 * cx - last_ctrl_x, 2.0 * cy - last_ctrl_y
            else:
                x1, y1 = cx, cy
            conservative_pts.extend([(cx, cy), (x1, y1), (x, y)])
            last_ctrl_x, last_ctrl_y = x1, y1
            cx, cy = x, y
            cur_subpath.append((cx, cy))
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            has_curves_or_arcs = True
            rx = _read_num()
            ry = _read_num()
            rot = _read_num()
            la = _read_flag()
            sw = _read_flag()
            x = _read_num()
            y = _read_num()
            if any(v is None for v in (rx, ry, rot, la, sw, x, y)):
                return ([], [], True, f"truncated '{cmd}' command in SVG path d={d_attr[:60]!r}")
            nx, ny = (x, y) if cmd == "A" else (cx + x, cy + y)  # type: ignore[operator]
            arc_pts = _svg_arc_sample_points(cx, cy, rx, ry, rot, la, sw, nx, ny)  # type: ignore[arg-type]
            conservative_pts.extend(arc_pts)
            cx, cy = nx, ny
            cur_subpath.append((cx, cy))
            prev_cmd = cmd
        else:
            return ([], [], True, f"unhandled SVG path command '{cmd}' in d={d_attr[:60]!r}")

    if cur_subpath:
        subpaths.append(cur_subpath)
    return (subpaths, conservative_pts, has_curves_or_arcs, None)


def _point_in_polygon(px: float, py: float, poly: Sequence[Tuple[float, float]]) -> bool:
    if len(poly) < 3:
        return False
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _point_to_segment_dist_sq(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def _point_near_polyline(
    px: float, py: float, pts: Sequence[Tuple[float, float]], radius: float
) -> bool:
    if len(pts) < 2 or radius <= 0.0:
        return False
    r_sq = radius * radius
    for i in range(len(pts) - 1):
        if _point_to_segment_dist_sq(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) <= r_sq:
            return True
    return False


# ---------------------------------------------------------------------------
# Declaration, DOM-Inherited, and SVG Linting
# ---------------------------------------------------------------------------

def _check_color_token(
    *,
    rel_file: str,
    selector: str,
    prop: str,
    color_hex: str,
    alpha: float,
    tokens: ContractTokens,
    line: int,
    violations: List[Violation],
) -> None:
    if alpha < 1.0 - 1e-6:
        violations.append(
            Violation(
                file=rel_file,
                rule="undeclared-color",
                selector=selector,
                detail=f"{prop}: {color_hex} (alpha={alpha:.2f})",
                line=line,
            )
        )
    elif color_hex not in tokens.colors:
        violations.append(
            Violation(
                file=rel_file,
                rule="undeclared-color",
                selector=selector,
                detail=f"{prop}: {color_hex}",
                line=line,
            )
        )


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
    selector_supported: bool,
    is_pseudo: bool,
    violations: List[Violation],
    reported_contrast_nodes: set[Tuple[int, str, str]],
) -> None:
    fg_entries: List[Tuple[str, str, float, int]] = []  # (prop, hex, alpha, line)
    bg_rgba: Optional[Tuple[str, float]] = None
    bg_indeterminate = False
    local_opacity = 1.0
    local_fill_opacity = 1.0
    local_filter_indet = False
    font_size_px: Optional[float] = None
    font_weight: Optional[int] = None
    has_contrast_affecting_decl = False
    contrast_decl_line = default_line

    # Resolve parent font-size for `em` evaluation on matched nodes
    em_parent_fs: Optional[float] = None
    if matched_nodes:
        first_parent = matched_nodes[0].parent
        if first_parent is not None and first_parent.tag != "#document":
            pfs, _ = _resolve_inherited_font(first_parent, node_styles)
            em_parent_fs = pfs
        else:
            em_parent_fs = REM_TO_PX

    for decl in decls:
        dline = decl.line or default_line

        # Unified fail-closed CSS property allowlist (catches outline, outline-offset,
        # -webkit-text-stroke, clip-path, position, z-index, unmodelled overlays, etc.)
        if decl.prop not in ALLOWED_CSS_PROPERTIES:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="unsupported-css-construct",
                    selector=selector,
                    detail=f"unsupported CSS property not on allowlist: {decl.prop}",
                    line=dline,
                )
            )
        elif decl.prop == "display":
            low_disp = decl.value.strip().lower()
            if low_disp not in ALLOWED_DISPLAY_VALUES:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unsupported-css-construct",
                        selector=selector,
                        detail=f"unsupported display value not on allowlist: {decl.value}",
                        line=dline,
                    )
                )

        if decl.prop in CONTRAST_AFFECTING_PROPERTIES:
            has_contrast_affecting_decl = True
            contrast_decl_line = dline

        if decl.prop == "opacity":
            low_op = decl.value.strip().lower()
            if low_op not in ("initial", "unset", "inherit", "revert", "revert-layer"):
                p_op = _parse_alpha_token(decl.value)
                if p_op is not None:
                    local_opacity = p_op
                else:
                    local_filter_indet = True
                    count_nodes = matched_nodes if matched_nodes else [None]
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="indeterminate-contrast",
                                selector=selector,
                                detail=f"opacity: {decl.value} (unparseable opacity value)",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )
        elif decl.prop == "fill-opacity":
            low_fo = decl.value.strip().lower()
            if low_fo not in ("initial", "unset", "inherit", "revert", "revert-layer"):
                p_fo = _parse_alpha_token(decl.value)
                if p_fo is not None:
                    local_fill_opacity = p_fo
                else:
                    local_filter_indet = True
                    count_nodes = matched_nodes if matched_nodes else [None]
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="indeterminate-contrast",
                                selector=selector,
                                detail=f"fill-opacity: {decl.value} (unparseable fill-opacity value)",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )
        elif decl.prop in ("mix-blend-mode", "background-blend-mode"):
            low_bm = decl.value.strip().lower()
            if low_bm not in ("normal", "initial", "unset", "inherit", "revert", "revert-layer"):
                local_filter_indet = True
                count_nodes = matched_nodes if matched_nodes else [None]
                for mnode in count_nodes:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=selector,
                            detail=f"{decl.prop}: {decl.value} alters contrast indeterminately",
                            line=mnode.line if mnode is not None else dline,
                        )
                    )
        elif decl.prop in ("mask", "mask-image", "-webkit-mask", "-webkit-mask-image"):
            low_mk = decl.value.strip().lower()
            if low_mk not in ("none", "initial", "unset", "inherit", "revert", "revert-layer"):
                local_filter_indet = True
                count_nodes = matched_nodes if matched_nodes else [None]
                for mnode in count_nodes:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=selector,
                            detail=f"{decl.prop}: {decl.value} alters visibility/contrast indeterminately",
                            line=mnode.line if mnode is not None else dline,
                        )
                    )
        elif decl.prop in ("box-shadow", "-webkit-box-shadow", "-moz-box-shadow"):
            low_bs = decl.value.strip().lower()
            if low_bs not in ("none", "initial", "unset", "inherit", "revert", "revert-layer"):
                has_inset = any(
                    "inset" in [t.lower() for t in _tokenize_css_value(layer)]
                    for layer in _split_top_level(decl.value, ",")
                )
                if has_inset:
                    bg_indeterminate = True
                    count_nodes = matched_nodes if matched_nodes else [None]
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="indeterminate-contrast",
                                selector=selector,
                                detail=f"{decl.prop}: inset shadow alters background contrast indeterminately",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )
        elif decl.prop in ("filter", "-webkit-filter", "backdrop-filter"):
            _, _, f_op, f_alt = _inspect_filter_declaration(decl)
            local_opacity = _clamp_alpha(local_opacity * f_op)
            if f_alt:
                local_filter_indet = True
                count_nodes = matched_nodes if matched_nodes else [None]
                for fn_tok in f_alt:
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="indeterminate-contrast",
                                selector=selector,
                                detail=f"{decl.prop}: colour-altering filter {fn_tok}",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )

        # 1. Fail-closed color token compliance (explicit colour props + generic colour-syntax scan)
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
        for color_hex, alpha in cols:
            _check_color_token(
                rel_file=rel_file,
                selector=selector,
                prop=decl.prop,
                color_hex=color_hex,
                alpha=alpha,
                tokens=tokens,
                line=dline,
                violations=violations,
            )
        if decl.prop in ("color", "-webkit-text-fill-color"):
            low_c = decl.value.strip().lower()
            if low_c == "transparent":
                fg_entries = [e for e in fg_entries if e[0] != decl.prop]
                fg_entries.append((decl.prop, "#000000", 0.0, dline))
            elif low_c in ("inherit", "currentcolor", "unset", "revert", "revert-layer"):
                fg_entries = [e for e in fg_entries if e[0] != decl.prop]
            elif low_c == "initial":
                fg_entries = [e for e in fg_entries if e[0] != decl.prop]
                fg_entries.append((decl.prop, "#000000", 1.0, dline))
            elif cols:
                fg_entries = [e for e in fg_entries if e[0] != decl.prop]
                fg_entries.append((decl.prop, cols[0][0], cols[0][1], dline))
        elif decl.prop in ("fill", "stroke") and cols and not _selector_targets_non_text_svg_shape_only(selector):
            fg_entries.append((decl.prop, cols[0][0], cols[0][1], dline))
        elif decl.prop == "background":
            low_bg = decl.value.strip().lower()
            if low_bg in ("transparent", "none", "inherit", "initial", "unset", "revert", "revert-layer"):
                bg_rgba = None
                bg_indeterminate = False
            elif non_solid or unparseable:
                bg_rgba = None
                bg_indeterminate = True
            elif cols:
                bg_rgba = cols[0]
                bg_indeterminate = False
        elif decl.prop == "background-color":
            low_bg = decl.value.strip().lower()
            if low_bg in ("transparent", "none", "inherit", "initial", "unset", "revert", "revert-layer"):
                bg_rgba = None
            elif unparseable:
                bg_rgba = None
                bg_indeterminate = True
            elif cols:
                bg_rgba = cols[0]
        elif decl.prop == "background-image":
            low_bg = decl.value.strip().lower()
            if low_bg in ("none", "initial", "unset", "revert", "revert-layer"):
                bg_indeterminate = False
            else:
                bg_indeterminate = True

        # 2. Font size, shorthand, `em`, `zoom`, `scale`, `font-size-adjust`, `transform: scale(...)`
        if decl.prop == "font-size" and decl.tokens:
            raw_tok = decl.tokens[0].strip().lower()
            if raw_tok not in ("inherit", "initial", "unset", "revert", "revert-layer"):
                parsed = parse_length_px(raw_tok, parent_font_size_px=em_parent_fs)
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
                        count_nodes = matched_nodes if matched_nodes else [None]
                        for mnode in count_nodes:
                            violations.append(
                                Violation(
                                    file=rel_file,
                                    rule="min-font-size",
                                    selector=selector,
                                    detail=f"font-size: {css_tok} ({px:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px / 8pt)",
                                    line=mnode.line if mnode is not None else dline,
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
            parsed, sh_weight, bad_size = _parse_font_shorthand(decl.tokens, parent_font_size_px=em_parent_fs)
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
                    count_nodes = matched_nodes if matched_nodes else [None]
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=selector,
                                detail=f"font: {css_tok} ({px:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px / 8pt)",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )
            elif bad_size is not None:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="undeclared-font-size",
                        selector=selector,
                        detail=f"font: {bad_size}",
                        line=dline,
                    )
                )
        elif decl.prop == "font-weight":
            font_weight = _parse_font_weight(decl.value)
        elif decl.prop == "font-size-adjust":
            low_fsa = decl.value.strip().lower()
            if low_fsa not in ("none", "initial", "unset", "inherit", "revert", "revert-layer"):
                count_nodes = matched_nodes if matched_nodes else [None]
                for mnode in count_nodes:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="min-font-size",
                            selector=selector,
                            detail=f"font-size-adjust: {decl.value} (unverified effective glyph size)",
                            line=mnode.line if mnode is not None else dline,
                        )
                    )
        elif decl.prop == "zoom":
            low_z = decl.value.strip().lower()
            if low_z not in ("normal", "initial", "unset", "revert", "revert-layer"):
                zf = _parse_alpha_token(low_z) if low_z.endswith("%") else (float(low_z) if _NUM_RE.match(low_z) else None)
                count_nodes = matched_nodes if matched_nodes else [None]
                if zf is None:
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=selector,
                                detail=f"zoom: {decl.value} (indeterminate text scaling)",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )
                elif zf < 1.0 - 1e-6:
                    eff_base = font_size_px if font_size_px is not None else (em_parent_fs or 10.0 * PT_TO_PX)
                    if eff_base * zf < MIN_CSS_FONT_SIZE_PX - 1e-6:
                        for mnode in count_nodes:
                            violations.append(
                                Violation(
                                    file=rel_file,
                                    rule="min-font-size",
                                    selector=selector,
                                    detail=f"zoom: {decl.value} scales text to {eff_base * zf:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px",
                                    line=mnode.line if mnode is not None else dline,
                                )
                            )
        elif decl.prop == "scale":
            sc_p, sc_indet = _parse_css_scale_property(decl.value)
            count_nodes = matched_nodes if matched_nodes else [None]
            if sc_indet:
                for mnode in count_nodes:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="min-font-size",
                            selector=selector,
                            detail=f"scale: {decl.value} (indeterminate text scaling)",
                            line=mnode.line if mnode is not None else dline,
                        )
                    )
            elif sc_p < 1.0 - 1e-6:
                eff_base = font_size_px if font_size_px is not None else (em_parent_fs or 10.0 * PT_TO_PX)
                if eff_base * sc_p < MIN_CSS_FONT_SIZE_PX - 1e-6:
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=selector,
                                detail=f"scale: {decl.value} scales text to {eff_base * sc_p:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )
        elif decl.prop in ("transform", "-webkit-transform", "-moz-transform"):
            sc, sc_indet = _parse_css_scale_factor(decl.value)
            count_nodes = matched_nodes if matched_nodes else [None]
            if sc_indet:
                for mnode in count_nodes:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="min-font-size",
                            selector=selector,
                            detail=f"{decl.prop}: {decl.value} (indeterminate text scaling)",
                            line=mnode.line if mnode is not None else dline,
                        )
                    )
            elif sc < 1.0 - 1e-6:
                eff_base = font_size_px if font_size_px is not None else (em_parent_fs or 10.0 * PT_TO_PX)
                if eff_base * sc < MIN_CSS_FONT_SIZE_PX - 1e-6:
                    for mnode in count_nodes:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=selector,
                                detail=f"{decl.prop}: {decl.value} scales text to {eff_base * sc:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px",
                                line=mnode.line if mnode is not None else dline,
                            )
                        )

        # 3. Spacing tokens & negative margin guard
        if decl.prop in SPACING_PROPERTIES:
            for tok in decl.tokens:
                low = tok.strip().lower()
                if low in ("0", "auto", "inherit", "initial", "unset"):
                    continue
                parsed = parse_length_px(low, parent_font_size_px=em_parent_fs)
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

        # 5. Overflow hidden on print page / card boxes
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

    # 6. Fail-closed contrast on unsupported / complex / pseudo selectors declaring ANY contrast-affecting property
    if not selector_supported and not is_inline and has_contrast_affecting_decl:
        if is_pseudo and fg_entries and bg_rgba is not None and bg_rgba[1] >= 1.0 - 1e-6 and not bg_indeterminate:
            # Self-contained pseudo rule (e.g. `.btn:hover { color: #fff; background: #10262c }`): check contrast directly
            bg_hex = bg_rgba[0]
            for _, fg_hex, fg_alpha, fg_line in fg_entries:
                eff_fg = composite_over(fg_hex, _clamp_alpha(fg_alpha * local_opacity), bg_hex)
                eff_size = font_size_px if font_size_px is not None else (10.0 * PT_TO_PX)
                eff_weight = font_weight if font_weight is not None else 400
                required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
                ratio = contrast_ratio(eff_fg, bg_hex)
                if ratio < required_ratio:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="low-contrast-text",
                            selector=selector,
                            detail=f"{eff_fg} on {bg_hex} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                            line=fg_line,
                        )
                    )
        else:
            reason_kind = "pseudo-state/element" if is_pseudo else "unsupported/complex"
            violations.append(
                Violation(
                    file=rel_file,
                    rule="indeterminate-contrast",
                    selector=selector,
                    detail=f"{reason_kind} selector alters contrast-affecting properties",
                    line=contrast_decl_line,
                )
            )
        return

    # 7. WCAG AA text contrast on supported CSS rule
    for fg_prop, fg_hex, fg_alpha, fg_line in fg_entries:
        extra_op = local_opacity * (local_fill_opacity if fg_prop == "fill" else 1.0)
        if local_filter_indet or bg_indeterminate:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="indeterminate-contrast",
                    selector=selector,
                    detail=f"{fg_prop}: {fg_hex} over non-solid/filtered background",
                    line=fg_line,
                )
            )
            continue

        if bg_rgba is not None and bg_rgba[1] >= 1.0 - 1e-6 and not matched_nodes:
            bg_hex = bg_rgba[0]
            eff_fg = composite_over(fg_hex, _clamp_alpha(fg_alpha * extra_op), bg_hex)
            eff_size = font_size_px if font_size_px is not None else (10.0 * PT_TO_PX)
            eff_weight = font_weight if font_weight is not None else 400
            required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
            ratio = contrast_ratio(eff_fg, bg_hex)
            if ratio < required_ratio:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="low-contrast-text",
                        selector=selector,
                        detail=f"{eff_fg} on {bg_hex} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                        line=fg_line,
                    )
                )
            continue

        if matched_nodes:
            for mnode in matched_nodes:
                if fg_prop in ("fill", "stroke") and mnode.tag in SVG_NON_TEXT_SHAPES:
                    continue
                eff_bg, is_indet = _resolve_inherited_background(mnode, node_styles)
                if is_indet or eff_bg is None:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=selector,
                            detail=f"{fg_prop}: {fg_hex} has indeterminate inherited background",
                            line=mnode.line,
                        )
                    )
                    continue
                node_op, op_indet = _resolve_effective_opacity(mnode, node_styles)
                if op_indet:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=selector,
                            detail=f"{fg_prop}: {fg_hex} affected by colour-altering filter",
                            line=mnode.line,
                        )
                    )
                    continue
                fo = float(node_styles[id(mnode)]["fill_opacity"]) if fg_prop == "fill" else 1.0
                eff_alpha = _clamp_alpha(fg_alpha * node_op * fo)
                eff_fg = composite_over(fg_hex, eff_alpha, eff_bg)
                inh_size, inh_weight = _resolve_inherited_font(mnode, node_styles)
                eff_size = font_size_px if font_size_px is not None else inh_size
                eff_weight = font_weight if font_weight is not None else inh_weight
                required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
                ratio = contrast_ratio(eff_fg, eff_bg)
                if ratio < required_ratio:
                    reported_contrast_nodes.add((id(mnode), eff_fg, eff_bg))
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="low-contrast-text",
                            selector=selector,
                            detail=f"{eff_fg} on {eff_bg} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                            line=mnode.line,
                        )
                    )
        elif not is_inline:
            eff_fg = composite_over(fg_hex, _clamp_alpha(fg_alpha * extra_op), "#ffffff")
            eff_size = font_size_px if font_size_px is not None else (10.0 * PT_TO_PX)
            eff_weight = font_weight if font_weight is not None else 400
            required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
            ratio_vs_white = contrast_ratio(eff_fg, "#ffffff")
            if ratio_vs_white < required_ratio:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="low-contrast-text",
                        selector=selector,
                        detail=f"{eff_fg} on #ffffff ({ratio_vs_white:.2f}:1 < {required_ratio:.1f}:1)",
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


def _lint_inherited_html_text_contrast(
    *,
    rel_file: str,
    dom: DOMNode,
    node_styles: Dict[int, Dict[str, Any]],
    reported_contrast_nodes: set[Tuple[int, str, str]],
    violations: List[Violation],
) -> None:
    """Re-check contrast and UA default font-size floor on every visible HTML text node."""
    def _walk(node: DOMNode, in_svg: bool) -> None:
        now_svg = in_svg or node.tag == "svg"
        if not now_svg and node.tag not in NON_VISIBLE_HTML_TAGS:
            if node.text.strip():
                # Check if effective font-size comes from an unstyled <small>/<h5>/<h6> UA default
                ua_source: Optional[DOMNode] = None
                anc_f: Optional[DOMNode] = node
                while anc_f is not None and anc_f.tag != "#document":
                    st_f = node_styles.get(id(anc_f))
                    if st_f and st_f["font_size_px"] is not None:
                        if st_f.get("ua_scaled_font"):
                            ua_source = anc_f
                        break
                    anc_f = anc_f.parent
                if ua_source is not None:
                    ua_size, _ = _resolve_inherited_font(node, node_styles)
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-font-size",
                            selector=ua_source.selector_label(),
                            detail=f"<{ua_source.tag}> relies on browser default font-size (~{ua_size:.2f}px) without explicit font-size",
                            line=ua_source.line,
                        )
                    )
                    if ua_size < MIN_CSS_FONT_SIZE_PX - 1e-6:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=ua_source.selector_label(),
                                detail=f"<{ua_source.tag}> default font-size (~{ua_size:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px / 8pt)",
                                line=ua_source.line,
                            )
                        )
                fg_rgba, fg_indet = _resolve_inherited_color(node, node_styles)
                eff_bg, bg_indet = _resolve_inherited_background(node, node_styles)
                eff_op, op_indet = _resolve_effective_opacity(node, node_styles)
                if bg_indet or eff_bg is None:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=node.selector_label(),
                            detail="visible text has indeterminate inherited background",
                            line=node.line,
                        )
                    )
                elif fg_indet or fg_rgba is None:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=node.selector_label(),
                            detail="visible text has indeterminate inherited foreground colour",
                            line=node.line,
                        )
                    )
                elif op_indet:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=node.selector_label(),
                            detail="visible text affected by colour-altering filter",
                            line=node.line,
                        )
                    )
                else:
                    fg_hex, fg_alpha = fg_rgba
                    eff_fg = composite_over(fg_hex, fg_alpha * eff_op, eff_bg)
                    eff_size, eff_weight = _resolve_inherited_font(node, node_styles)
                    required_ratio = 3.0 if _is_large_text(eff_size, eff_weight) else 4.5
                    ratio = contrast_ratio(eff_fg, eff_bg)
                    if ratio < required_ratio and (id(node), eff_fg, eff_bg) not in reported_contrast_nodes:
                        reported_contrast_nodes.add((id(node), eff_fg, eff_bg))
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="low-contrast-text",
                                selector=node.selector_label(),
                                detail=f"{eff_fg} on {eff_bg} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                                line=node.line,
                            )
                        )
        for child in node.children:
            _walk(child, now_svg)

    _walk(dom, False)


def _float_attr(node: DOMNode, name: str, default: float = 0.0) -> float:
    raw = node.attrs.get(name, "").strip()
    if not raw or not _NUM_RE.match(raw):
        return default
    return float(raw)


def _compute_svg_viewbox_scale(svg_node: DOMNode, node_styles: Dict[int, Dict[str, Any]]) -> float:
    """Compute shrinking viewBox scale factor (<= 1.0) if explicit/CSS SVG dimensions shrink the viewBox."""
    vb_raw = svg_node.attrs.get("viewbox", "").strip()
    if not vb_raw:
        return 1.0
    parts = [float(x) for x in re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", vb_raw)]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        return 1.0
    vbw, vbh = parts[2], parts[3]
    scales: List[float] = []
    st = node_styles.get(id(svg_node), {})

    for attr_name, vb_dim in (("width", vbw), ("height", vbh)):
        raw_dim = svg_node.attrs.get(attr_name, "").strip()
        if raw_dim and not raw_dim.endswith("%"):
            if _NUM_RE.match(raw_dim):
                scales.append(float(raw_dim) / vb_dim)
            else:
                p = parse_length_px(raw_dim)
                if p is not None and p[0] > 0:
                    scales.append(p[0] / vb_dim)

    if st.get("width_px") and st["width_px"] > 0:
        scales.append(float(st["width_px"]) / vbw)
    if st.get("height_px") and st["height_px"] > 0:
        scales.append(float(st["height_px"]) / vbh)
    if st.get("max_height_px") and st["max_height_px"] > 0:
        scales.append(float(st["max_height_px"]) / vbh)

    if not scales:
        return 1.0
    return min(1.0, min(scales))


def _lint_svg_subtree(
    *,
    rel_file: str,
    svg_node: DOMNode,
    svg_index: int,
    tokens: ContractTokens,
    node_styles: Dict[int, Dict[str, Any]],
    violations: List[Violation],
) -> None:
    """Walk an SVG subtree with strict element/attribute/transform/path allowlists and exact 2D affine geometry."""
    backdrops: List[Tuple[str, Any, str, float]] = []
    svg_bg, svg_bg_indet = _resolve_inherited_background(svg_node, node_styles)
    default_svg_bg = svg_bg if (svg_bg is not None and not svg_bg_indet) else "#ffffff"
    svg_base_op, svg_op_indet = (
        _resolve_effective_opacity(svg_node.parent, node_styles) if svg_node.parent else (1.0, False)
    )
    vb_scale = _compute_svg_viewbox_scale(svg_node, node_styles)

    # Resolve the SVG's inherited HTML font-size context once (including UA-scaled <small>/<h5>/<h6>
    # and ancestor CSS zoom/scale/transform) so relative SVG font-sizes (em, %, etc.) and
    # unstyled SVG text both enforce the 10.67px (8pt) HTML floor and UA-default checks.
    inh_html_px: Optional[float] = None
    inh_ua_tag: Optional[str] = None
    html_scale = 1.0
    anc_h: Optional[DOMNode] = svg_node.parent
    while anc_h is not None and anc_h.tag != "#document":
        st_h = node_styles.get(id(anc_h))
        if st_h:
            if inh_html_px is None and st_h["font_size_px"] is not None:
                inh_html_px = float(st_h["font_size_px"])
                if st_h.get("ua_scaled_font"):
                    inh_ua_tag = anc_h.tag
            html_scale *= float(st_h["zoom"]) * float(st_h["css_scale"]) * float(st_h["transform_scale"])
        anc_h = anc_h.parent

    def _walk(
        node: DOMNode,
        inherited_fill: Optional[Tuple[str, float]],
        inherited_stroke: Optional[Tuple[str, float]],
        inherited_stroke_width: float,
        inherited_font_size: Optional[float],
        inherited_font_is_css_px: bool,
        inherited_font_ua_tag: Optional[str],
        inherited_font_weight: int,
        inherited_opacity: float,
        inherited_fill_opacity: float,
        inherited_effect_indet: bool,
        mat: AffineMatrix,
        inherited_transform_err: Optional[str],
        text_anchor_pos: Optional[Tuple[float, float]],
    ) -> None:
        # 1. Unified fail-closed SVG element & attribute allowlist (also reject nested <svg>)
        if node is not svg_node and node.tag == "svg":
            violations.append(
                Violation(
                    file=rel_file,
                    rule="unsupported-svg-construct",
                    selector=f"svg[{svg_index}] svg",
                    detail="nested <svg> element inside <svg> is not supported",
                    line=node.line,
                )
            )
            return
        if node.tag not in ALLOWED_SVG_TAGS:
            violations.append(
                Violation(
                    file=rel_file,
                    rule="unsupported-svg-construct",
                    selector=f"svg[{svg_index}] {node.tag}",
                    detail=f"unsupported SVG element <{node.tag}> not on allowlist",
                    line=node.line,
                )
            )
        else:
            allowed_attrs = ALLOWED_SVG_ATTRS_BY_TAG[node.tag]
            for attr_key in sorted(node.attrs):
                if attr_key not in allowed_attrs and not attr_key.startswith("data-"):
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unsupported-svg-construct",
                            selector=f"svg[{svg_index}] {node.tag}[{attr_key}]",
                            detail=f"unsupported SVG attribute '{attr_key}' on <{node.tag}> not on allowlist",
                            line=node.line,
                        )
                    )

        # 2. Exact left-to-right 2D affine SVG transform composition (strict allowlist)
        local_transform_err = inherited_transform_err
        if "transform" in node.attrs:
            local_mat, tr_err = _parse_svg_transform_matrix(node.attrs["transform"])
            if tr_err is not None:
                local_transform_err = tr_err
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unsupported-svg-construct",
                        selector=f"svg[{svg_index}] {node.tag}[transform]",
                        detail=tr_err,
                        line=node.line,
                    )
                )
            else:
                mat = _mat_mul(mat, local_mat)
                if _mat_inv(mat) is None:
                    local_transform_err = f"singular cumulative SVG transform: {node.attrs['transform']}"
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unsupported-svg-construct",
                            selector=f"svg[{svg_index}] {node.tag}[transform]",
                            detail=local_transform_err,
                            line=node.line,
                        )
                    )

        sx_eff, sy_eff = _mat_axis_scales(mat)
        mat_inv = _mat_inv(mat)

        if node.tag in ("use", "symbol"):
            violations.append(
                Violation(
                    file=rel_file,
                    rule="indeterminate-contrast",
                    selector=f"svg[{svg_index}] {node.tag}",
                    detail=f"unmodelled SVG <{node.tag}> reference/scaling",
                    line=node.line,
                )
            )

        local_effect_indet = inherited_effect_indet
        for eff_attr in ("filter", "mask"):
            if eff_attr in node.attrs:
                raw_eff = node.attrs[eff_attr].strip()
                if raw_eff and raw_eff.lower() != "none":
                    local_effect_indet = True
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=f"svg[{svg_index}] {node.tag}[{eff_attr}]",
                            detail=f"{eff_attr}: {raw_eff} (unmodelled SVG visual effect)",
                            line=node.line,
                        )
                    )

        local_stroke_width = inherited_stroke_width
        if "stroke-width" in node.attrs:
            raw_sw = node.attrs["stroke-width"].strip()
            if _NUM_RE.match(raw_sw):
                local_stroke_width = abs(float(raw_sw))
            else:
                p_sw = parse_length_px(raw_sw)
                if p_sw is not None:
                    local_stroke_width = abs(p_sw[0])

        local_op = inherited_opacity
        if "opacity" in node.attrs and node.attrs["opacity"].strip():
            raw_op = node.attrs["opacity"].strip()
            p_op = _parse_alpha_token(raw_op)
            if p_op is not None:
                local_op = _clamp_alpha(local_op * p_op)
            else:
                local_effect_indet = True
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="indeterminate-contrast",
                        selector=f"svg[{svg_index}] {node.tag}[opacity]",
                        detail=f"opacity: {raw_op} (unparseable SVG opacity)",
                        line=node.line,
                    )
                )
        css_st = node_styles.get(id(node))
        if css_st:
            local_op = _clamp_alpha(local_op * float(css_st["opacity"]) * float(css_st["filter_opacity"]))

        local_fill_op = inherited_fill_opacity
        if "fill-opacity" in node.attrs and node.attrs["fill-opacity"].strip():
            raw_fo = node.attrs["fill-opacity"].strip()
            p_fo = _parse_alpha_token(raw_fo)
            if p_fo is not None:
                local_fill_op = p_fo
            else:
                local_effect_indet = True
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="indeterminate-contrast",
                        selector=f"svg[{svg_index}] {node.tag}[fill-opacity]",
                        detail=f"fill-opacity: {raw_fo} (unparseable SVG fill-opacity)",
                        line=node.line,
                    )
                )
        if css_st and float(css_st["fill_opacity"]) < 1.0 - 1e-6:
            local_fill_op = float(css_st["fill_opacity"])

        local_fill = inherited_fill
        local_stroke = inherited_stroke
        fill_is_current_color = False

        for attr_name in SVG_COLOR_ATTRS:
            if attr_name in node.attrs:
                raw_val = node.attrs[attr_name].strip()
                low = raw_val.lower()
                if not low:
                    continue
                if low == "currentcolor":
                    if attr_name == "fill":
                        fill_is_current_color = True
                        inh_c, _ = _resolve_inherited_color(node, node_styles)
                        local_fill = inh_c
                    continue
                if low in CSS_COLOR_KEYWORDS_IGNORE:
                    if attr_name == "fill" and low == "none":
                        local_fill = None
                    elif attr_name == "stroke" and low == "none":
                        local_stroke = None
                    continue
                parsed_c = parse_color_rgba(raw_val)
                if parsed_c is None:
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
                c_hex, c_alpha = parsed_c
                if attr_name == "fill":
                    local_fill = (c_hex, c_alpha)
                elif attr_name == "stroke":
                    local_stroke = (c_hex, c_alpha)
                _check_color_token(
                    rel_file=rel_file,
                    selector=f"svg[{svg_index}] {node.tag}[{attr_name}]",
                    prop=attr_name,
                    color_hex=c_hex,
                    alpha=c_alpha,
                    tokens=tokens,
                    line=node.line,
                    violations=violations,
                )

        if css_st and css_st["fill"] is not None:
            local_fill = css_st["fill"]

        local_font_size = inherited_font_size
        local_font_is_css_px = inherited_font_is_css_px
        local_font_ua_tag = inherited_font_ua_tag
        if "font-size" in node.attrs:
            raw_fs = node.attrs["font-size"].strip()
            if _NUM_RE.match(raw_fs):
                local_font_size = float(raw_fs)
                local_font_is_css_px = False
                local_font_ua_tag = None
            else:
                low_fs = raw_fs.lower()
                if inherited_font_size is not None:
                    parent_fs_base: Optional[float] = inherited_font_size
                    parent_ua_base: Optional[str] = inherited_font_ua_tag
                elif inh_html_px is not None:
                    parent_fs_base = inh_html_px * html_scale
                    parent_ua_base = inh_ua_tag
                else:
                    parent_fs_base = None
                    parent_ua_base = None

                pct_m = re.match(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))%$", low_fs)
                if pct_m:
                    # Percentage font-size in SVG is undeclared (fail closed) AND resolved against
                    # parent/inherited HTML font-size so 10.67px floor & UA-default checks still run.
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="undeclared-font-size",
                            selector=f"svg[{svg_index}] {node.tag}[font-size]",
                            detail=f"svg font-size: {raw_fs}",
                            line=node.line,
                        )
                    )
                    if parent_fs_base is not None:
                        local_font_size = (float(pct_m.group(1)) / 100.0) * parent_fs_base
                        local_font_is_css_px = True
                        local_font_ua_tag = parent_ua_base
                    else:
                        local_font_size = None
                        local_font_is_css_px = True
                        local_font_ua_tag = None
                else:
                    parsed_len = parse_length_px(raw_fs, parent_font_size_px=parent_fs_base)
                    if parsed_len is not None:
                        local_font_size = parsed_len[0]
                        local_font_is_css_px = True
                        if low_fs.endswith("em") and not low_fs.endswith("rem"):
                            local_font_ua_tag = parent_ua_base
                        else:
                            local_font_ua_tag = None
                    else:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="undeclared-font-size",
                                selector=f"svg[{svg_index}] {node.tag}[font-size]",
                                detail=f"svg font-size: {raw_fs}",
                                line=node.line,
                            )
                        )
        if css_st and css_st["font_size_px"] is not None:
            local_font_size = css_st["font_size_px"]
            local_font_is_css_px = True
            if css_st.get("ua_scaled_font"):
                local_font_ua_tag = node.tag

        local_font_weight = inherited_font_weight
        if "font-weight" in node.attrs:
            local_font_weight = _parse_font_weight(node.attrs["font-weight"])
        if css_st and css_st["font_weight"] is not None:
            local_font_weight = css_st["font_weight"]

        # Parse <path d="..."> once strictly so both fill & stroke handling share exact results
        parsed_path: Optional[
            Tuple[List[List[Tuple[float, float]]], List[Tuple[float, float]], bool, Optional[str]]
        ] = None
        if node.tag == "path" and "d" in node.attrs:
            parsed_path = _parse_svg_path_geometry(node.attrs["d"])
            if parsed_path[3] is not None:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unsupported-svg-construct",
                        selector=f"svg[{svg_index}] path[d]",
                        detail=parsed_path[3],
                        line=node.line,
                    )
                )

        # Validate <rect> corner radii `rx` / `ry` strictly (reject unparseable or negative values)
        rect_rx_val: Optional[float] = None
        rect_ry_val: Optional[float] = None
        rect_r_err = False
        if node.tag == "rect":
            rx_raw = node.attrs.get("rx", "").strip()
            ry_raw = node.attrs.get("ry", "").strip()
            if rx_raw:
                if _NUM_RE.match(rx_raw):
                    rect_rx_val = float(rx_raw)
                    if rect_rx_val < 0:
                        rect_r_err = True
                else:
                    rect_r_err = True
            if ry_raw:
                if _NUM_RE.match(ry_raw):
                    rect_ry_val = float(ry_raw)
                    if rect_ry_val < 0:
                        rect_r_err = True
                else:
                    rect_r_err = True
            if rect_r_err:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unsupported-svg-construct",
                        selector=f"svg[{svg_index}] rect[rx/ry]",
                        detail=f"negative or unparseable SVG rect corner radius rx={rx_raw!r} ry={ry_raw!r}",
                        line=node.line,
                    )
                )

        if local_fill is not None:
            f_hex, f_alpha = local_fill
            eff_shape_alpha = _clamp_alpha(f_alpha * local_op * local_fill_op)
            if node.tag == "rect" and mat_inv is not None:
                x = _float_attr(node, "x")
                y = _float_attr(node, "y")
                w = _float_attr(node, "width")
                h = _float_attr(node, "height")
                if not rect_r_err and w > 0 and h > 0:
                    if rect_rx_val is None and rect_ry_val is None:
                        rx_eff, ry_eff = 0.0, 0.0
                    elif rect_rx_val is not None and rect_ry_val is None:
                        rx_eff = ry_eff = rect_rx_val
                    elif rect_rx_val is None and rect_ry_val is not None:
                        rx_eff = ry_eff = rect_ry_val
                    else:
                        rx_eff, ry_eff = rect_rx_val, rect_ry_val
                    rx_eff = min(rx_eff, w / 2.0)
                    ry_eff = min(ry_eff, h / 2.0)
                    backdrops.append(
                        ("affine_rounded_rect", (mat_inv, x, y, w, h, rx_eff, ry_eff), f_hex, eff_shape_alpha)
                    )
            elif node.tag == "circle" and mat_inv is not None:
                cx = _float_attr(node, "cx")
                cy = _float_attr(node, "cy")
                r = _float_attr(node, "r")
                if r > 0:
                    backdrops.append(("affine_ellipse", (mat_inv, cx, cy, r, r), f_hex, eff_shape_alpha))
            elif node.tag == "ellipse" and mat_inv is not None:
                cx = _float_attr(node, "cx")
                cy = _float_attr(node, "cy")
                rx = _float_attr(node, "rx")
                ry = _float_attr(node, "ry")
                if rx > 0 and ry > 0:
                    backdrops.append(("affine_ellipse", (mat_inv, cx, cy, rx, ry), f_hex, eff_shape_alpha))
            elif node.tag == "polygon" and "points" in node.attrs:
                raw_pts = _parse_svg_points(node.attrs["points"])
                if len(raw_pts) >= 3:
                    tpts = [_mat_apply(mat, px, py) for px, py in raw_pts]
                    backdrops.append(("poly", tpts, f_hex, eff_shape_alpha))
            elif node.tag == "polyline" and "points" in node.attrs:
                raw_pts = _parse_svg_points(node.attrs["points"])
                if len(raw_pts) >= 2:
                    tpts = [_mat_apply(mat, px, py) for px, py in raw_pts]
                    backdrops.append(("unmodelled_poly", tpts, f_hex, eff_shape_alpha))
            elif node.tag == "path" and parsed_path is not None and parsed_path[3] is None:
                subpaths, conservative_pts, has_curves_or_arcs, _ = parsed_path
                if not has_curves_or_arcs and len(subpaths) == 1 and len(subpaths[0]) >= 3:
                    tpts = [_mat_apply(mat, px, py) for px, py in subpaths[0]]
                    backdrops.append(("poly", tpts, f_hex, eff_shape_alpha))
                elif conservative_pts:
                    tpts = [_mat_apply(mat, px, py) for px, py in conservative_pts]
                    xs = [p[0] for p in tpts]
                    ys = [p[1] for p in tpts]
                    backdrops.append(
                        ("unmodelled_curved_path", (min(xs), min(ys), max(xs), max(ys)), f_hex, eff_shape_alpha)
                    )

        # Unmodelled SVG backdrops: <image>, stroked <line>, and stroke-only shapes
        if node.tag == "image":
            has_w = "width" in node.attrs and _float_attr(node, "width") > 0
            has_h = "height" in node.attrs and _float_attr(node, "height") > 0
            if has_w and has_h:
                ix = _float_attr(node, "x")
                iy = _float_attr(node, "y")
                iw = _float_attr(node, "width")
                ih = _float_attr(node, "height")
                ic = [
                    _mat_apply(mat, ix, iy),
                    _mat_apply(mat, ix + iw, iy),
                    _mat_apply(mat, ix + iw, iy + ih),
                    _mat_apply(mat, ix, iy + ih),
                ]
                xs = [p[0] for p in ic]
                ys = [p[1] for p in ic]
                backdrops.append(("unmodelled_image", (min(xs), min(ys), max(xs), max(ys)), "", 1.0))
            else:
                backdrops.append(("unmodelled_image", None, "", 1.0))
        elif local_stroke is not None and local_stroke_width > 0:
            s_hex, _ = local_stroke
            radius = (local_stroke_width * max(sx_eff, sy_eff)) / 2.0
            if node.tag == "line":
                p1 = _mat_apply(mat, _float_attr(node, "x1"), _float_attr(node, "y1"))
                p2 = _mat_apply(mat, _float_attr(node, "x2"), _float_attr(node, "y2"))
                backdrops.append(("unmodelled_stroke", ([p1, p2], radius), s_hex, 1.0))
            elif local_fill is None:
                if node.tag == "path" and parsed_path is not None and parsed_path[3] is None:
                    subpaths, conservative_pts, has_curves_or_arcs, _ = parsed_path
                    if not has_curves_or_arcs:
                        for sp in subpaths:
                            if len(sp) >= 2:
                                tpts = [_mat_apply(mat, px, py) for px, py in sp]
                                backdrops.append(("unmodelled_stroke", (tpts, radius), s_hex, 1.0))
                    elif conservative_pts:
                        tpts = [_mat_apply(mat, px, py) for px, py in conservative_pts]
                        xs = [p[0] for p in tpts]
                        ys = [p[1] for p in tpts]
                        backdrops.append(
                            (
                                "unmodelled_curved_path",
                                (min(xs) - radius, min(ys) - radius, max(xs) + radius, max(ys) + radius),
                                s_hex,
                                1.0,
                            )
                        )
                elif node.tag == "rect":
                    rx0 = _float_attr(node, "x")
                    ry0 = _float_attr(node, "y")
                    rw = _float_attr(node, "width")
                    rh = _float_attr(node, "height")
                    if rw > 0 and rh > 0:
                        edges = [
                            _mat_apply(mat, rx0, ry0),
                            _mat_apply(mat, rx0 + rw, ry0),
                            _mat_apply(mat, rx0 + rw, ry0 + rh),
                            _mat_apply(mat, rx0, ry0 + rh),
                            _mat_apply(mat, rx0, ry0),
                        ]
                        backdrops.append(("unmodelled_stroke", (edges, radius), s_hex, 1.0))
                elif node.tag in ("polygon", "polyline") and "points" in node.attrs:
                    raw_pts = _parse_svg_points(node.attrs["points"])
                    if len(raw_pts) >= 2:
                        tpts = [_mat_apply(mat, px, py) for px, py in raw_pts]
                        if node.tag == "polygon" and len(tpts) >= 3:
                            tpts = tpts + [tpts[0]]
                        backdrops.append(("unmodelled_stroke", (tpts, radius), s_hex, 1.0))
                elif node.tag == "circle" and mat_inv is not None:
                    cx = _float_attr(node, "cx")
                    cy = _float_attr(node, "cy")
                    r = _float_attr(node, "r")
                    if r > 0:
                        backdrops.append(
                            ("affine_ellipse_stroke", (mat_inv, cx, cy, r, r, local_stroke_width / 2.0), s_hex, 1.0)
                        )
                elif node.tag == "ellipse" and mat_inv is not None:
                    cx = _float_attr(node, "cx")
                    cy = _float_attr(node, "cy")
                    rx = _float_attr(node, "rx")
                    ry = _float_attr(node, "ry")
                    if rx > 0 and ry > 0:
                        backdrops.append(
                            ("affine_ellipse_stroke", (mat_inv, cx, cy, rx, ry, local_stroke_width / 2.0), s_hex, 1.0)
                        )

        cur_anchor = text_anchor_pos
        if node.tag in ("text", "tspan"):
            dx_dy_indet = False
            for coord_attr in ("x", "y"):
                if coord_attr in node.attrs and node.attrs[coord_attr].strip():
                    raw_coord = node.attrs[coord_attr].strip()
                    if not _NUM_RE.match(raw_coord):
                        dx_dy_indet = True
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="unsupported-svg-construct",
                                selector=f"svg[{svg_index}] {node.tag}[{coord_attr}]",
                                detail=f"multi-value or unparseable SVG {coord_attr}={raw_coord!r} is not supported",
                                line=node.line,
                            )
                        )
            if "x" in node.attrs or "y" in node.attrs or cur_anchor is None:
                if cur_anchor is not None and mat_inv is not None:
                    def_lx, def_ly = _mat_apply(mat_inv, cur_anchor[0], cur_anchor[1])
                else:
                    def_lx, def_ly = (0.0, 0.0)
                lx = _float_attr(node, "x", def_lx) if "x" in node.attrs else def_lx
                ly = _float_attr(node, "y", def_ly) if "y" in node.attrs else def_ly
                cur_anchor = _mat_apply(mat, lx, ly)
            dx_local = 0.0
            dy_local = 0.0
            for off_attr in ("dx", "dy"):
                if off_attr in node.attrs and node.attrs[off_attr].strip():
                    raw_attr_val = node.attrs[off_attr].strip()
                    parts = [p for p in re.split(r"[\s,]+", raw_attr_val) if p]
                    if len(parts) != 1:
                        dx_dy_indet = True
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="unsupported-svg-construct",
                                selector=f"svg[{svg_index}] {node.tag}[{off_attr}]",
                                detail=f"multi-value SVG {off_attr}={raw_attr_val!r} is not supported",
                                line=node.line,
                            )
                        )
                        continue
                    raw_off = parts[0]
                    if _NUM_RE.match(raw_off):
                        val = float(raw_off)
                    else:
                        p_off = parse_length_px(raw_off, parent_font_size_px=local_font_size)
                        val = p_off[0] if p_off is not None else None  # type: ignore[assignment]
                    if val is None:
                        dx_dy_indet = True
                    elif off_attr == "dx":
                        dx_local += val
                    else:
                        dy_local += val
            if dx_local != 0.0 or dy_local != 0.0:
                a, b, c, d, _, _ = mat
                cur_anchor = (
                    cur_anchor[0] + a * dx_local + c * dy_local,
                    cur_anchor[1] + b * dx_local + d * dy_local,
                )

            direct_label = " ".join(node.text.split())
            if direct_label:
                if local_transform_err is not None or not _mat_is_positive_axis_aligned(mat):
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unsupported-svg-construct",
                            selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                            detail="svg text affected by non-axis-aligned, rotated, or unsupported transform",
                            line=node.line,
                        )
                    )
                if local_stroke is not None:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unsupported-svg-construct",
                            selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                            detail="svg text stroke overlay is not supported",
                            line=node.line,
                        )
                    )

                scale_min = min(sx_eff, sy_eff)
                resolved_font_size = local_font_size
                if resolved_font_size is not None:
                    eff_size_units = resolved_font_size * scale_min * vb_scale
                    if local_font_ua_tag is not None:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="undeclared-font-size",
                                selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                detail=f"svg text inherits browser default font-size from <{local_font_ua_tag}> (~{eff_size_units:.2f}px)",
                                line=node.line,
                            )
                        )
                    floor = MIN_CSS_FONT_SIZE_PX if local_font_is_css_px else MIN_SVG_FONT_SIZE_UNITS
                    if eff_size_units < floor - 1e-6:
                        if local_font_is_css_px:
                            detail_val = (
                                f"svg font-size: {resolved_font_size:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px"
                                if abs(vb_scale * scale_min - 1.0) < 1e-6
                                else f"svg font-size: {resolved_font_size:.2f}px scaled to {eff_size_units:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px"
                            )
                        else:
                            detail_val = (
                                f"svg font-size: {resolved_font_size:g} < {MIN_SVG_FONT_SIZE_UNITS:g}"
                                if abs(vb_scale * scale_min - 1.0) < 1e-6
                                else f"svg font-size: {resolved_font_size:g} scaled to {eff_size_units:.2f} < {MIN_SVG_FONT_SIZE_UNITS:g}"
                            )
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="min-font-size",
                                selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                detail=detail_val,
                                line=node.line,
                            )
                        )
                else:
                    # No SVG font-size resolved: inherit cascaded HTML font-size (including unstyled
                    # <small>/<h5>/<h6>) and enforce floor, or fail closed if indeterminate.
                    if inh_html_px is None:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="undeclared-font-size",
                                selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                detail="svg text has no resolvable SVG or inherited HTML font-size",
                                line=node.line,
                            )
                        )
                    else:
                        resolved_font_size = inh_html_px * html_scale
                        eff_html_size = resolved_font_size * scale_min * vb_scale
                        if inh_ua_tag is not None:
                            violations.append(
                                Violation(
                                    file=rel_file,
                                    rule="undeclared-font-size",
                                    selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                    detail=f"svg text inherits browser default font-size from <{inh_ua_tag}> (~{eff_html_size:.2f}px)",
                                    line=node.line,
                                )
                            )
                        if eff_html_size < MIN_CSS_FONT_SIZE_PX - 1e-6:
                            violations.append(
                                Violation(
                                    file=rel_file,
                                    rule="min-font-size",
                                    selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                    detail=f"svg text inherited font-size {resolved_font_size:.2f}px scaled to {eff_html_size:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px",
                                    line=node.line,
                                )
                            )

                if svg_op_indet or local_effect_indet or (css_st and css_st["filter_indeterminate"]):
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                            detail="svg text affected by colour-altering filter or mask",
                            line=node.line,
                        )
                    )
                elif dx_dy_indet:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                            detail="svg text has unparseable dx/dy offset",
                            line=node.line,
                        )
                    )
                elif fill_is_current_color and local_fill is None:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="indeterminate-contrast",
                            selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                            detail="svg fill=currentColor has indeterminate inherited CSS color",
                            line=node.line,
                        )
                    )
                else:
                    fg_source = local_fill if local_fill is not None else local_stroke
                    if fg_source is None:
                        fg_hex, fg_alpha = ("#111111", 1.0)
                    else:
                        fg_hex, fg_alpha = fg_source

                    tx_pos, ty_pos = cur_anchor
                    probe_y = ty_pos - ((resolved_font_size or 10.0) * sy_eff) * 0.35
                    bg = default_svg_bg
                    covered_by_opaque_svg = False
                    backdrop_unmodelled_reason: Optional[str] = None
                    for kind, geom, fill_hex, b_alpha in backdrops:
                        if kind == "affine_rounded_rect":
                            r_inv, rx0, ry0, rw, rh, rrx, rry = geom
                            rlx, rly = _mat_apply(r_inv, tx_pos, probe_y)
                            inside_rr = False
                            if rx0 <= rlx <= rx0 + rw and ry0 <= rly <= ry0 + rh:
                                if rrx <= 0.0 or rry <= 0.0:
                                    inside_rr = True
                                elif rlx < rx0 + rrx and rly < ry0 + rry:
                                    inside_rr = ((rlx - (rx0 + rrx)) / rrx) ** 2 + ((rly - (ry0 + rry)) / rry) ** 2 <= 1.0
                                elif rlx > rx0 + rw - rrx and rly < ry0 + rry:
                                    inside_rr = ((rlx - (rx0 + rw - rrx)) / rrx) ** 2 + ((rly - (ry0 + rry)) / rry) ** 2 <= 1.0
                                elif rlx < rx0 + rrx and rly > ry0 + rh - rry:
                                    inside_rr = ((rlx - (rx0 + rrx)) / rrx) ** 2 + ((rly - (ry0 + rh - rry)) / rry) ** 2 <= 1.0
                                elif rlx > rx0 + rw - rrx and rly > ry0 + rh - rry:
                                    inside_rr = ((rlx - (rx0 + rw - rrx)) / rrx) ** 2 + ((rly - (ry0 + rh - rry)) / rry) ** 2 <= 1.0
                                else:
                                    inside_rr = True
                            if inside_rr:
                                bg = composite_over(fill_hex, b_alpha, bg)
                                if b_alpha >= 1.0 - 1e-6:
                                    covered_by_opaque_svg = True
                                backdrop_unmodelled_reason = None
                        elif kind == "poly":
                            if _point_in_polygon(tx_pos, probe_y, geom):
                                bg = composite_over(fill_hex, b_alpha, bg)
                                if b_alpha >= 1.0 - 1e-6:
                                    covered_by_opaque_svg = True
                                backdrop_unmodelled_reason = None
                        elif kind == "affine_ellipse":
                            e_inv, ecx, ecy, erx, ery = geom
                            elx, ely = _mat_apply(e_inv, tx_pos, probe_y)
                            if ((elx - ecx) / erx) ** 2 + ((ely - ecy) / ery) ** 2 <= 1.0:
                                bg = composite_over(fill_hex, b_alpha, bg)
                                if b_alpha >= 1.0 - 1e-6:
                                    covered_by_opaque_svg = True
                                backdrop_unmodelled_reason = None
                        elif kind == "unmodelled_curved_path":
                            bx0, by0, bx1, by1 = geom
                            if bx0 <= tx_pos <= bx1 and by0 <= probe_y <= by1:
                                backdrop_unmodelled_reason = "svg text overlaps unmodelled curved/arc <path> backdrop"
                        elif kind == "unmodelled_poly":
                            xs = [p[0] for p in geom]
                            ys = [p[1] for p in geom]
                            if _point_in_polygon(tx_pos, probe_y, geom) or (
                                min(xs) <= tx_pos <= max(xs) and min(ys) <= probe_y <= max(ys)
                            ):
                                backdrop_unmodelled_reason = "svg text over unmodelled filled polyline backdrop"
                        elif kind == "unmodelled_image":
                            if geom is None or (geom[0] <= tx_pos <= geom[2] and geom[1] <= probe_y <= geom[3]):
                                backdrop_unmodelled_reason = "svg text over unmodelled <image> backdrop"
                        elif kind == "unmodelled_stroke":
                            pts, rad = geom
                            if _point_near_polyline(tx_pos, probe_y, pts, rad):
                                backdrop_unmodelled_reason = "svg text over unmodelled stroked shape backdrop"
                        elif kind == "affine_ellipse_stroke":
                            e_inv, ecx, ecy, erx, ery, lrad = geom
                            elx, ely = _mat_apply(e_inv, tx_pos, probe_y)
                            outer_rx, outer_ry = erx + lrad, ery + lrad
                            inner_rx, inner_ry = max(1e-6, erx - lrad), max(1e-6, ery - lrad)
                            in_outer = ((elx - ecx) / outer_rx) ** 2 + ((ely - ecy) / outer_ry) ** 2 <= 1.0
                            in_inner = (erx > lrad and ery > lrad) and (
                                ((elx - ecx) / inner_rx) ** 2 + ((ely - ecy) / inner_ry) ** 2 < 1.0
                            )
                            if in_outer and not in_inner:
                                backdrop_unmodelled_reason = "svg text over unmodelled stroked circle/ellipse backdrop"

                    if svg_bg_indet and not covered_by_opaque_svg and backdrop_unmodelled_reason is None:
                        backdrop_unmodelled_reason = "svg text over indeterminate container background"

                    if backdrop_unmodelled_reason is not None:
                        violations.append(
                            Violation(
                                file=rel_file,
                                rule="indeterminate-contrast",
                                selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                detail=backdrop_unmodelled_reason,
                                line=node.line,
                            )
                        )
                    else:
                        eff_fg_alpha = _clamp_alpha(fg_alpha * local_op * (local_fill_op if local_fill is not None else 1.0))
                        eff_fg = composite_over(fg_hex, eff_fg_alpha, bg)
                        eff_size = (resolved_font_size or 10.0) * scale_min * vb_scale
                        required_ratio = 3.0 if _is_large_text(eff_size, local_font_weight) else 4.5
                        ratio = contrast_ratio(eff_fg, bg)
                        if ratio < required_ratio:
                            violations.append(
                                Violation(
                                    file=rel_file,
                                    rule="low-contrast-text",
                                    selector=f"svg[{svg_index}] {node.tag}({direct_label!r})",
                                    detail=f"{eff_fg} on {bg} ({ratio:.2f}:1 < {required_ratio:.1f}:1)",
                                    line=node.line,
                                )
                            )

        for child in node.children:
            _walk(
                child,
                local_fill,
                local_stroke,
                local_stroke_width,
                local_font_size,
                local_font_is_css_px,
                local_font_ua_tag,
                local_font_weight,
                local_op,
                local_fill_op,
                local_effect_indet,
                mat,
                local_transform_err,
                cur_anchor,
            )

    _walk(
        svg_node,
        ("#111111", 1.0),
        None,
        1.0,
        None,
        False,
        None,
        400,
        svg_base_op,
        1.0,
        False,
        IDENTITY_MATRIX,
        None,
        None,
    )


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


def _check_html_color_attr(
    *,
    rel_file: str,
    node: DOMNode,
    attr_name: str,
    tokens: ContractTokens,
    violations: List[Violation],
) -> None:
    raw = node.attrs.get(attr_name, "").strip()
    if not raw:
        return
    sel = f"{node.selector_label()}[{attr_name}]"
    parsed = parse_color_rgba(raw)
    if parsed is None:
        violations.append(
            Violation(
                file=rel_file,
                rule="unparseable-color",
                selector=sel,
                detail=f"{attr_name}: {raw}",
                line=node.line,
            )
        )
    else:
        _check_color_token(
            rel_file=rel_file,
            selector=sel,
            prop=attr_name,
            color_hex=parsed[0],
            alpha=parsed[1],
            tokens=tokens,
            line=node.line,
            violations=violations,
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
    reported_contrast_nodes: set[Tuple[int, str, str]] = set()

    # 0. Reject unlinted external stylesheets, enforce HTML element/attribute allowlist, & check legacy HTML colour/background attributes
    def _is_inside_svg(n: DOMNode) -> bool:
        anc = n.parent
        while anc is not None:
            if anc.tag == "svg":
                return True
            anc = anc.parent
        return False

    for node in all_nodes:
        in_svg = _is_inside_svg(node)
        if not in_svg and node.tag not in ("#document", "svg"):
            if node.tag not in ALLOWED_HTML_TAGS:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unsupported-html-construct",
                        selector=node.selector_label(),
                        detail=f"unsupported HTML element <{node.tag}> not on allowlist",
                        line=node.line,
                    )
                )
            for attr_key in sorted(node.attrs):
                if attr_key not in ALLOWED_HTML_ATTRS and not attr_key.startswith("data-"):
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unsupported-html-construct",
                            selector=f"{node.selector_label()}[{attr_key}]",
                            detail=f"unsupported HTML attribute '{attr_key}' on <{node.tag}> not on allowlist",
                            line=node.line,
                        )
                    )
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
        if "bgcolor" in node.attrs:
            _check_html_color_attr(rel_file=rel_file, node=node, attr_name="bgcolor", tokens=tokens, violations=violations)
        if "bordercolor" in node.attrs:
            _check_html_color_attr(rel_file=rel_file, node=node, attr_name="bordercolor", tokens=tokens, violations=violations)
        if "background" in node.attrs and node.attrs["background"].strip():
            violations.append(
                Violation(
                    file=rel_file,
                    rule="unparseable-color",
                    selector=f"{node.selector_label()}[background]",
                    detail=f"background: {node.attrs['background'].strip()}",
                    line=node.line,
                )
            )
        if node.tag in ("font", "hr") and "color" in node.attrs:
            _check_html_color_attr(rel_file=rel_file, node=node, attr_name="color", tokens=tokens, violations=violations)
        if node.tag == "body":
            for battr in ("text", "link", "vlink", "alink"):
                if battr in node.attrs:
                    _check_html_color_attr(rel_file=rel_file, node=node, attr_name=battr, tokens=tokens, violations=violations)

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
                elif rule.unsupported_reason:
                    violations.append(
                        Violation(
                            file=rel_file,
                            rule="unsupported-css-construct",
                            selector=", ".join(rule.selectors),
                            detail=rule.unsupported_reason,
                            line=rule.line,
                        )
                    )
                else:
                    all_rules.append(rule)

    # Partition base rules vs conditional `@media`/`@supports`/`@container`/`@scope` contexts
    # so e.g. `@media screen` and `@media print` are evaluated independently and never override each other.
    base_rules = [r for r in all_rules if r.at_rule is None or r.at_rule.lower().startswith("@page")]
    conditional_contexts = sorted(
        {r.at_rule for r in all_rules if r.at_rule is not None and not r.at_rule.lower().startswith("@page")}
    )

    base_node_styles = _compute_node_styles(all_nodes, base_rules)

    # 2a. Lint base stylesheet rules against base_node_styles
    for rule in base_rules:
        for sel in rule.selectors:
            is_at = sel.startswith("@")
            is_pseudo = (not is_at) and _selector_has_pseudo(sel)
            supported = is_at or (_parse_selector_chain(sel) is not None)
            matched = [] if (is_at or not supported) else [n for n in all_nodes if selector_matches_node(n, sel)]
            _lint_declarations(
                rel_file=rel_file,
                selector=sel,
                decls=rule.declarations,
                tokens=tokens,
                default_line=rule.line,
                matched_nodes=matched,
                node_styles=base_node_styles,
                is_inline=False,
                selector_supported=supported,
                is_pseudo=is_pseudo,
                violations=violations,
                reported_contrast_nodes=reported_contrast_nodes,
            )

    # 2b. Lint each conditional context independently (base_rules + that context ONLY)
    for ctx in conditional_contexts:
        ctx_rules = [r for r in all_rules if r.at_rule == ctx]
        ctx_node_styles = _compute_node_styles(all_nodes, base_rules + ctx_rules)
        ctx_reported: set[Tuple[int, str, str]] = set(reported_contrast_nodes)
        for rule in ctx_rules:
            for sel in rule.selectors:
                is_at = sel.startswith("@")
                is_pseudo = (not is_at) and _selector_has_pseudo(sel)
                supported = is_at or (_parse_selector_chain(sel) is not None)
                matched = [] if (is_at or not supported) else [n for n in all_nodes if selector_matches_node(n, sel)]
                _lint_declarations(
                    rel_file=rel_file,
                    selector=sel,
                    decls=rule.declarations,
                    tokens=tokens,
                    default_line=rule.line,
                    matched_nodes=matched,
                    node_styles=ctx_node_styles,
                    is_inline=False,
                    selector_supported=supported,
                    is_pseudo=is_pseudo,
                    violations=violations,
                    reported_contrast_nodes=ctx_reported,
                )
        _lint_inherited_html_text_contrast(
            rel_file=rel_file,
            dom=dom,
            node_styles=ctx_node_styles,
            reported_contrast_nodes=ctx_reported,
            violations=violations,
        )

    # 3. Lint inline style="..." attributes (enforces owns_internal_spacing: true)
    for node in all_nodes:
        if "style" in node.attrs and node.attrs["style"].strip():
            raw_style = node.attrs["style"].strip()
            decls, nested_errs = parse_css_declarations(raw_style, base_line=node.line)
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
            for nline, nreason in nested_errs:
                violations.append(
                    Violation(
                        file=rel_file,
                        rule="unsupported-css-construct",
                        selector=selector,
                        detail=nreason,
                        line=nline,
                    )
                )
            _lint_declarations(
                rel_file=rel_file,
                selector=selector,
                decls=decls,
                tokens=tokens,
                default_line=node.line,
                matched_nodes=[node],
                node_styles=base_node_styles,
                is_inline=True,
                selector_supported=True,
                is_pseudo=False,
                violations=violations,
                reported_contrast_nodes=reported_contrast_nodes,
            )

    # 4. Re-check inherited text colour against child backgrounds across the HTML DOM (base context)
    _lint_inherited_html_text_contrast(
        rel_file=rel_file,
        dom=dom,
        node_styles=base_node_styles,
        reported_contrast_nodes=reported_contrast_nodes,
        violations=violations,
    )

    # 5. Lint top-level SVG subtrees (nested <svg> is explicitly rejected inside _lint_svg_subtree)
    svg_index = 0
    for node in all_nodes:
        if node.tag == "svg" and not _is_inside_svg(node):
            svg_index += 1
            _lint_svg_subtree(
                rel_file=rel_file,
                svg_node=node,
                svg_index=svg_index,
                tokens=tokens,
                node_styles=base_node_styles,
                violations=violations,
            )

    # 6. Canonical component anatomy check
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


_RENDERED_SVG_MEASURE_JS = r"""
<script>
(function () {
  const items = [];
  document.querySelectorAll('svg').forEach(function (svg, si) {
    svg.querySelectorAll('text, tspan').forEach(function (el) {
      let direct = '';
      for (const n of el.childNodes) {
        if (n.nodeType === 3) direct += n.nodeValue || '';
      }
      direct = direct.replace(/\s+/g, ' ').trim();
      if (!direct) return;
      const cs = getComputedStyle(el);
      if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return;
      const fs = parseFloat(cs.fontSize);
      const ctm = el.getScreenCTM();
      const sc = ctm ? Math.min(Math.hypot(ctm.a, ctm.b), Math.hypot(ctm.c, ctm.d)) : 1;
      items.push({svg: si, tag: el.tagName.toLowerCase(), text: direct, rendered: fs * sc});
    });
  });
  const out = document.createElement('pre');
  out.id = 'lws-svg-measure';
  out.textContent = JSON.stringify(items);
  document.body.appendChild(out);
})();
</script>
"""


def _find_chrome_binary() -> Optional[str]:
    candidates = [
        os.environ.get("CHROME", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


def _check_rendered_svg_font_sizes_chrome(
    html_file: Path,
    rel_file: str,
    chrome_bin: Optional[str] = None,
) -> Tuple[List[Violation], Optional[str]]:
    """Measure rendered SVG <text>/<tspan> font sizes in headless Chrome at A4 (794x1123)."""
    chrome = chrome_bin or _find_chrome_binary()
    if not chrome:
        return [], f"Chrome/Chromium binary not found for rendered SVG check on {rel_file}"
    src = html_file.read_text(encoding="utf-8")
    if "<svg" not in src.lower():
        return [], None
    injected = src.replace("</body>", _RENDERED_SVG_MEASURE_JS + "</body>") if "</body>" in src else (src + _RENDERED_SVG_MEASURE_JS)
    with tempfile.TemporaryDirectory(prefix="lws_svg_") as td:
        probe = Path(td) / html_file.name
        probe.write_text(injected, encoding="utf-8")
        try:
            res = subprocess.run(
                [
                    chrome,
                    "--headless",
                    "--disable-gpu",
                    "--no-first-run",
                    "--no-default-browser-check",
                    f"--user-data-dir={td}/profile",
                    "--window-size=794,1123",
                    "--virtual-time-budget=3000",
                    "--dump-dom",
                    probe.as_uri(),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except Exception as exc:
            return [], f"Rendered SVG probe failed on {rel_file}: {exc}"
    m = re.search(r'<pre id="lws-svg-measure">(.*?)</pre>', res.stdout, re.S)
    if not m:
        return [], f"Rendered SVG probe produced no output on {rel_file} (rc={res.returncode})"
    items = json.loads(_html_mod.unescape(m.group(1)))
    viols: List[Violation] = []
    for item in items:
        rendered = float(item["rendered"])
        if rendered < MIN_CSS_FONT_SIZE_PX - 1e-6:
            viols.append(
                Violation(
                    file=rel_file,
                    rule="min-font-size",
                    selector=f"svg[{item['svg']}] {item['tag']}({item['text']!r})",
                    detail=f"rendered svg font-size: {rendered:.2f}px < {MIN_CSS_FONT_SIZE_PX:.2f}px (8pt)",
                    line=0,
                )
            )
    return viols, None


def run_lint(
    *,
    repo_root: Path = REPO_ROOT,
    contract_path: Optional[Path] = None,
    baseline_path: Optional[Path] = None,
    explicit_files: Optional[Sequence[Path]] = None,
    write_baseline: bool = False,
    check_rendered_svg: bool = False,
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
            rel_path = html_file.relative_to(root).as_posix()
        except ValueError:
            rel_path = html_file.as_posix()
        scanned_rel.append(rel_path)
        all_violations.extend(lint_html_file(html_file, repo_root=root, tokens=tokens))
        if check_rendered_svg:
            r_viols, r_err = _check_rendered_svg_font_sizes_chrome(html_file, rel_path)
            if r_err:
                errors.append(r_err)
            all_violations.extend(r_viols)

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
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
        "--check-rendered-svg",
        dest="check_rendered_svg",
        action="store_true",
        default=None,
        help="Require headless Chrome measurement of rendered SVG <text>/<tspan> font sizes (>= 8pt / 10.67px).",
    )
    ap.add_argument(
        "--no-rendered-svg",
        dest="check_rendered_svg",
        action="store_false",
        help="Skip headless Chrome measurement of rendered SVG text sizes.",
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
    use_rendered = (
        args.check_rendered_svg
        if args.check_rendered_svg is not None
        else (_find_chrome_binary() is not None)
    )
    report = run_lint(
        repo_root=args.repo_root,
        contract_path=args.contract,
        baseline_path=args.baseline,
        explicit_files=args.files,
        write_baseline=args.write_baseline,
        check_rendered_svg=use_rendered,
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
