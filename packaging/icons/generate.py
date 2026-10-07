#!/usr/bin/env python3
"""Render the app icon from lumberjack.svg into every size and format the
packages need. Needs `rsvg-convert` (librsvg) and ImageMagick `convert`.

Outputs, next to this script:
  png/<size>.png        hicolor icons for Linux, window icon (256)
  lumberjack.ico        Windows (exe resource and installer)
  lumberjack.icns       macOS app bundle
Run it again after editing the SVG and commit the results.
"""
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SVG = HERE / "lumberjack.svg"
PNG = HERE / "png"


def render(size):
    out = PNG / f"{size}.png"
    subprocess.run(["rsvg-convert", "-w", str(size), "-h", str(size), str(SVG), "-o", str(out)], check=True)
    return out


def main():
    PNG.mkdir(exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256, 512, 1024]
    files = {s: render(s) for s in sizes}

    ico = [str(files[s]) for s in [16, 24, 32, 48, 64, 128, 256]]
    subprocess.run(["convert", *ico, str(HERE / "lumberjack.ico")], check=True)

    # ICNS: a header and one PNG per entry (types per Apple's IconFamily.h).
    entries = [
        (b"icp4", 16), (b"icp5", 32), (b"icp6", 64), (b"ic07", 128), (b"ic08", 256),
        (b"ic09", 512), (b"ic10", 1024), (b"ic11", 32), (b"ic12", 64), (b"ic13", 256),
        (b"ic14", 512),
    ]
    body = b""
    for kind, size in entries:
        data = files[size].read_bytes()
        body += kind + struct.pack(">I", len(data) + 8) + data
    (HERE / "lumberjack.icns").write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)


if __name__ == "__main__":
    main()
