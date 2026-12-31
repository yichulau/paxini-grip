#!/usr/bin/env python3
"""Verify worker quick-start sheets: exactly 1 A4 page, no clipped / overflowing boxes.

Usage: check_quick_start.py <sheet.html> <sheet.pdf> [<sheet.html> <sheet.pdf> ...]

1. PDF: exactly one page with an A4 media box (595 x 842 pt, +/- 1 pt), via ``pypdf`` (or macOS
   PDFKit through ``xcrun swift`` when pypdf is unavailable).
2. Layout: headless Chrome loads a temporary copy of the HTML at A4 size (96 dpi) with a tiny
   measurement script appended, and every ``[data-fit]`` box (legacy sheet: every step / notice /
   footer box) must not overflow (scroll size <= client
   size), the page must end within 297 mm, and every step illustration must stay >= 15 mm tall.
3. Bahasa Indonesia sheet: the 11 spoken workflow phrases are present verbatim in the PDF text.

Prints one JSON line per sheet; exit code 0 only if every check passes. Runs fully offline.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Dict, List

A4_PT = (595, 842)
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
ID_PHRASES = (
    "Silakan hubungkan sarung tangan.",
    "Buka tangan dan jangan bergerak.",
    "Kalibrasi berhasil.",
    "Cubit roti perlahan.",
    "Tahan selama satu setengah detik.",
    "Lepaskan roti.",
    "Sampel berhasil direkam.",
    "Silakan coba lagi.",
    "Lanjutkan ke roti berikutnya.",
    "Semua data berhasil dikirim.",
    "Pekerjaan hari ini selesai.",
)
MEASURE_JS = r"""
<script>
(function () {
  const mm = 96 / 25.4, problems = [];
  let boxes = document.querySelectorAll('[data-fit]');
  if (!boxes.length) boxes = document.querySelectorAll('.step, .notice, footer .box');  // legacy trilingual sheet
  boxes.forEach(function (el, i) {
    if (el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1) {
      problems.push('overflow#' + i + ':' + (el.className || el.tagName) + ' ' + el.scrollHeight + '>' + el.clientHeight);
    }
  });
  const page = document.querySelector('.page');
  const bottom = page ? page.getBoundingClientRect().bottom : 0;
  if (bottom > 297 * mm + 1) problems.push('page bottom ' + (bottom / mm).toFixed(1) + 'mm > 297mm');
  document.querySelectorAll('.art svg').forEach(function (svg, i) {
    const h = svg.getBoundingClientRect().height / mm;
    if (h < 15) problems.push('illustration#' + i + ' only ' + h.toFixed(1) + 'mm tall');
  });
  const minSvgPx = 8 * 96 / 72;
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
      const rendered = fs * sc;
      if (rendered < minSvgPx - 1e-6) {
        problems.push('svg#' + si + ' ' + el.tagName.toLowerCase() + '("' + direct + '") rendered at ' + rendered.toFixed(2) + 'px < 10.67px');
      }
    });
  });
  const out = document.createElement('pre');
  out.id = 'qs-measure';
  out.textContent = JSON.stringify({boxes: boxes.length, problems: problems,
                                    page_bottom_mm: +(bottom / mm).toFixed(1)});
  document.body.appendChild(out);
})();
</script>
"""


def pdf_pages(pdf: Path) -> Dict[str, object]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf))
        box = reader.pages[0].mediabox
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        return {"pages": len(reader.pages), "width_pt": round(float(box.width)), "height_pt": round(float(box.height)),
                "text": text}
    except ImportError:
        swift = (
            "import PDFKit\nlet d = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!\n"
            "let b = d.page(at: 0)!.bounds(for: .mediaBox)\n"
            'print("\\(d.pageCount) \\(Int(b.width.rounded())) \\(Int(b.height.rounded()))")\n'
            "var s = \"\"; for i in 0..<d.pageCount { s += d.page(at: i)!.string ?? \"\" }; print(s)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as fh:
            fh.write(swift)
        res = subprocess.run(["xcrun", "swift", fh.name, str(pdf)], capture_output=True, text=True, check=True)
        os.unlink(fh.name)
        first, _, rest = res.stdout.partition("\n")
        pages, w, h = (int(x) for x in first.split())
        return {"pages": pages, "width_pt": w, "height_pt": h, "text": rest}


def measure_layout(html_path: Path) -> Dict[str, object]:
    src = html_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="qs_measure_") as td:
        probe = Path(td) / html_path.name
        probe.write_text(src.replace("</body>", MEASURE_JS + "</body>"), encoding="utf-8")
        res = subprocess.run(
            [CHROME, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
             f"--user-data-dir={td}/profile", "--window-size=794,1123", "--virtual-time-budget=3000",
             "--dump-dom", probe.as_uri()],
            capture_output=True, text=True, timeout=120, check=False,
        )
    m = re.search(r'<pre id="qs-measure">(.*?)</pre>', res.stdout, re.S)
    if not m:
        return {"boxes": 0, "problems": [f"layout probe failed (rc={res.returncode})"]}
    return json.loads(html.unescape(m.group(1)))


def check_sheet(html_path: Path, pdf_path: Path) -> Dict[str, object]:
    info = pdf_pages(pdf_path)
    layout = measure_layout(html_path)
    problems: List[str] = list(layout.get("problems", []))
    if info["pages"] != 1:
        problems.append(f"{info['pages']} pages (expected exactly 1)")
    if abs(int(info["width_pt"]) - A4_PT[0]) > 1 or abs(int(info["height_pt"]) - A4_PT[1]) > 1:
        problems.append(f"page size {info['width_pt']}x{info['height_pt']} pt is not A4 {A4_PT}")
    if int(layout.get("boxes", 0)) < 1:
        problems.append("no [data-fit] boxes measured")
    text = re.sub(r"\s+", " ", str(info["text"]))
    if html_path.name.endswith("-ID.html"):
        for phrase in ID_PHRASES:
            if phrase not in text:
                problems.append(f"missing Indonesian phrase in PDF text: {phrase!r}")
    return {
        "html": str(html_path),
        "pdf": str(pdf_path),
        "pages": info["pages"],
        "width_pt": info["width_pt"],
        "height_pt": info["height_pt"],
        "boxes_checked": layout.get("boxes", 0),
        "page_bottom_mm": layout.get("page_bottom_mm"),
        "problems": problems,
        "ok": not problems,
    }


def main(argv: List[str]) -> int:
    if len(argv) < 2 or len(argv) % 2:
        print(__doc__, file=sys.stderr)
        return 2
    ok = True
    for html_path, pdf_path in zip(argv[0::2], argv[1::2]):
        res = check_sheet(Path(html_path), Path(pdf_path))
        print(json.dumps(res, ensure_ascii=False))
        ok = ok and bool(res["ok"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
