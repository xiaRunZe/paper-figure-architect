#!/usr/bin/env python3
"""Automated Pre-Audit Health Checker & 2x2 Zoom Slicer for Paper Figures.

Enforces hard quality gates before visual inspection:
  1. Executes render script (if provided) and FAILS on ANY matplotlib glyph/font warning
     (catches missing-glyph tofu boxes automatically).
  2. Checks PNG pixel resolution, aspect ratio, and print-scale suitability.
  3. Checks PDF font embedding via `pdffonts` (if available) to ensure no Type 3 bitmaps.
  4. Slices the PNG into 4 overlapping 2x2 high-res zoomed quadrants (`zoom_tl/tr/bl/br.png`)
     so the agent can inspect fine details, arrow tips, and typography at 200%+ zoom.

Usage:
  python3 check_figure_health.py --png out.png [--pdf out.pdf] [--script render.py] [--zoom-dir /tmp/zoom]
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from math import hypot, isfinite

from PIL import Image


def run_render_script(script_path, script_args=None):
    print(f"[1/4] Running render script: {script_path}")
    cmd = [sys.executable, script_path] + list(script_args or [])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("FAIL: Render script exited with non-zero code:", proc.returncode)
        print(proc.stderr)
        return False
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    bad_patterns = [
        r"UserWarning: Glyph .* missing",
        r"findfont: Font family .* not found",
        r"findfont: Generic family .* not found",
        r"ParseFatalException",
        r"RuntimeWarning:",
    ]
    warnings_found = []
    for line in combined.splitlines():
        for pat in bad_patterns:
            if re.search(pat, line):
                warnings_found.append(line.strip())
    if warnings_found:
        print(f"FAIL: Detected {len(warnings_found)} font/glyph/math warning(s):")
        for w in warnings_found[:10]:
            print("  -", w)
        return False
    print("PASS: Zero font/glyph/math warnings.")
    return True


def check_png(png_path):
    print(f"[2/4] Inspecting PNG: {png_path}")
    if not os.path.exists(png_path):
        print(f"FAIL: PNG not found: {png_path}")
        return False, None
    im = Image.open(png_path)
    w, h = im.size
    im.load()
    aspect = w / max(1, h)
    print(f"      Resolution: {w} x {h} px | Aspect W/H: {aspect:.2f}")
    ok = True
    if w < 1800:
        print(f"WARN: Width {w}px < 1800px (recommend >= 2400px at 300 DPI for 2-column figures).")
    print("PASS: PNG readable and inspected.")
    return ok, im


def _inspect_pdf_fonts_pure_python(pdf_path):
    """Cross-platform pure-Python PDF font inspector (no poppler/pdffonts required)."""
    import zlib

    with open(pdf_path, "rb") as f:
        data = f.read()

    blobs = [data]
    # Also decompress any FlateDecode streams in case font dicts sit inside ObjStm
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
        raw = m.group(1)
        try:
            dec = zlib.decompress(raw)
            if b"/BaseFont" in dec or b"/Type3" in dec:
                blobs.append(dec)
        except zlib.error:
            pass

    joined = b"\n".join(blobs)
    has_type3 = bool(re.search(rb"/Subtype\s*/Type3\b", joined))
    fonts = []
    seen = set()
    for fm in re.finditer(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", joined):
        name = fm.group(1).decode("latin-1", errors="replace")
        # Strip subset prefix like ABCDEF+Roboto-Bold -> Roboto-Bold
        clean = re.sub(r"^[A-Z]{6}\+", "", name)
        if clean not in seen:
            seen.add(clean)
            fonts.append(clean)
    return has_type3, fonts


def check_print_size(pdf_path, width_inches=None, min_font_pt=None):
    """Estimate the effective type size of live text after inclusion in the paper."""
    import pypdfium2 as pdfium
    from pypdfium2 import raw

    ok = True
    with pdfium.PdfDocument(pdf_path) as pdf:
        if not len(pdf):
            print("FAIL: Empty PDF.")
            return False
        for index, page in enumerate(pdf, 1):
            native_width = page.get_width() / 72
            target = width_inches or native_width
            scale = target / native_width
            text = page.get_textpage()
            matrix = raw.FS_MATRIX()
            sizes = []
            for i in range(text.count_chars()):
                code = raw.FPDFText_GetUnicode(text, i)
                if not code or chr(code).isspace():
                    continue
                if not raw.FPDFText_GetMatrix(text, i, matrix):
                    continue
                # The vertical basis vector retains length under rotation.
                size = raw.FPDFText_GetFontSize(text, i) * hypot(matrix.c, matrix.d) * scale
                if size > 0:
                    sizes.append(size)
            if not sizes:
                print(
                    f"WARN: Page {index} has no measurable text. Inspect outlines or images manually."
                )
                if min_font_pt is not None:
                    print("FAIL: Requested font threshold cannot be verified.")
                    ok = False
                continue
            smallest = min(sizes)
            print(
                f"      Page {index} at {target:.2f} in: smallest measurable text {smallest:.2f} pt"
            )
            if min_font_pt is not None and smallest + 1e-4 < min_font_pt:
                print(f"FAIL: Printed size below {min_font_pt:g} pt on page {index}.")
                ok = False
    return ok


def check_pdf(pdf_path, width_inches=None, min_font_pt=None):
    print(f"[3/4] Inspecting PDF: {pdf_path}")
    if not pdf_path:
        print("SKIP: No --pdf provided.")
        return True
    if not os.path.exists(pdf_path):
        print(f"FAIL: PDF not found: {pdf_path}")
        return False
    size_kb = os.path.getsize(pdf_path) / 1024.0
    print(f"      File size: {size_kb:.1f} KB")
    if shutil.which("pdffonts"):
        p = subprocess.run(["pdffonts", pdf_path], capture_output=True, text=True)
        if p.returncode:
            print("FAIL: pdffonts could not inspect the PDF.", p.stderr)
            return False
        out = p.stdout or ""
        if "Type 3" in out:
            print("FAIL: PDF contains bitmapped Type 3 fonts! Set pdf.fonttype=42.")
            print(out)
            return False
        font_lines = [ln for ln in out.splitlines()[2:] if ln.strip()]
        print(
            f"      Font names ({len(font_lines)}): "
            + ", ".join(ln.split()[0] for ln in font_lines[:8])
        )
        print("PASS: pdffonts reported no Type 3 fonts.")
    else:
        has_type3, fonts = _inspect_pdf_fonts_pure_python(pdf_path)
        if has_type3:
            print("FAIL: PDF contains bitmapped Type 3 fonts! Set pdf.fonttype=42.")
            return False
        if fonts:
            print(f"      Font names ({len(fonts)}, pure-Python scan): " + ", ".join(fonts[:8]))
            print("PASS: Vector fonts cleanly detected (0 Type 3).")
        else:
            print("INFO: No /BaseFont entries detected (vector outlines or custom streams).")
    return check_print_size(pdf_path, width_inches, min_font_pt)


def make_zoom_crops(im, zoom_dir):
    print(f"[4/4] Generating 2x2 overlapping high-res zoom crops in: {zoom_dir}")
    os.makedirs(zoom_dir, exist_ok=True)
    w, h = im.size
    # 55% span per quadrant gives 10% overlap at center so no junction is cut in half!
    x_mid_l, x_mid_r = int(w * 0.55), int(w * 0.45)
    y_mid_t, y_mid_b = int(h * 0.55), int(h * 0.45)
    crops = {
        "zoom_tl.png": (0, 0, x_mid_l, y_mid_t),
        "zoom_tr.png": (x_mid_r, 0, w, y_mid_t),
        "zoom_bl.png": (0, y_mid_b, x_mid_l, h),
        "zoom_br.png": (x_mid_r, y_mid_b, w, h),
    }
    paths = []
    for name, box in crops.items():
        p = os.path.join(zoom_dir, name)
        im.crop(box).save(p)
        paths.append(p)
        print(f"      Saved {p} ({box[2] - box[0]}x{box[3] - box[1]})")
    return paths


def main():
    ap = argparse.ArgumentParser(
        description="Validate paper figure health & create 2x2 zoom audit crops."
    )
    ap.add_argument(
        "--script", default=None, help="Optional Python render script to execute and audit stderr."
    )
    ap.add_argument(
        "--script-args",
        nargs=argparse.REMAINDER,
        default=None,
        help="Optional extra CLI arguments passed after --script.",
    )
    ap.add_argument("--png", required=True, help="Rendered PNG path.")
    ap.add_argument("--pdf", default=None, help="Rendered PDF path.")
    ap.add_argument("--zoom-dir", default=None, help="Directory to save 4 zoomed audit crops.")
    ap.add_argument(
        "--width-in",
        type=float,
        help="Width in the paper, in inches. Defaults to the PDF page width.",
    )
    ap.add_argument(
        "--min-font-pt", type=float, help="Require the smallest measurable text to reach this size."
    )
    args = ap.parse_args()
    for value in (args.width_in, args.min_font_pt):
        if value is not None and (not args.pdf or not isfinite(value) or value <= 0):
            ap.error("Print checks require --pdf and positive finite sizes.")

    all_ok = True
    if args.script:
        if not run_render_script(args.script, args.script_args):
            all_ok = False

    png_ok, im = check_png(args.png)
    if not png_ok:
        all_ok = False

    if not check_pdf(args.pdf, args.width_in, args.min_font_pt):
        all_ok = False

    if im is not None and args.zoom_dir:
        make_zoom_crops(im, args.zoom_dir)

    if all_ok:
        print("\nOVERALL HEALTH CHECK: PASS (inspect the final layout visually)")
        sys.exit(0)
    else:
        print("\nOVERALL HEALTH CHECK: FAIL (fix reported issues before visual delivery!)")
        sys.exit(1)


if __name__ == "__main__":
    main()
