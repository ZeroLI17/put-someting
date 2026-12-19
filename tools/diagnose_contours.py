#!/usr/bin/env python3
"""Diagnose raster-to-outline artifacts in a single glyph image.

This is an isolated experiment: it does not modify HandNote or its renderer.
Give it a cropped glyph raster (dark ink on a light background). It exports
intermediate masks and contour overlays so the source of jagged edges can be
identified before changing the production pipeline.

Dependencies:
    pip install opencv-python numpy

Usage:
    python diagnose_contours.py path/to/glyph.png
    python diagnose_contours.py path/to/glyph.png --out contour_debug --threshold 128
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def save(path: Path, image: np.ndarray) -> None:
    if image.dtype == np.bool_:
        image = image.astype(np.uint8) * 255
    cv2.imwrite(str(path), image)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="cropped glyph raster, dark ink on light background")
    parser.add_argument("--out", type=Path, default=Path("contour_debug"))
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.9, 1.2, 1.5, 2.0])
    args = parser.parse_args()

    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error(f"cannot read image: {args.image}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Match HandNote's dark-ink thresholding convention.
    _, binary = cv2.threshold(gray, args.threshold, 255, cv2.THRESH_BINARY_INV)
    ink = (binary > 0).astype(np.uint8)
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    contours, hierarchy = cv2.findContours(
        ink.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    opened_contours, _ = cv2.findContours(
        opened.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )

    save(args.out / "00_input_gray.png", gray)
    save(args.out / "01_binary.png", binary)
    save(args.out / "02_morph_open_2x2.png", opened * 255)

    def draw_contours(source: np.ndarray, found: list, color: int = 160) -> np.ndarray:
        canvas = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(canvas, found, -1, (color, 0, 255 - color), 1)
        return canvas

    save(args.out / "03_raw_contours.png", draw_contours(gray, contours))
    save(args.out / "04_opened_contours.png", draw_contours(gray, opened_contours))

    lines = [
        f"input: {args.image}",
        f"size: {gray.shape[1]}x{gray.shape[0]}",
        f"threshold: {args.threshold}",
        f"raw contours: {len(contours)}",
        f"opened contours: {len(opened_contours)}",
        "",
        "epsilon | raw vertices before -> after | opened vertices before -> after",
    ]

    for epsilon in args.epsilons:
        raw_approx = [cv2.approxPolyDP(c, epsilon, True) for c in contours]
        open_approx = [cv2.approxPolyDP(c, epsilon, True) for c in opened_contours]

        raw_canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        open_canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for c in raw_approx:
            cv2.polylines(raw_canvas, [c], True, (0, 0, 255), 1, cv2.LINE_AA)
            for x, y in c.reshape(-1, 2):
                cv2.circle(raw_canvas, (int(x), int(y)), 1, (0, 200, 0), -1)
        for c in open_approx:
            cv2.polylines(open_canvas, [c], True, (0, 0, 255), 1, cv2.LINE_AA)
            for x, y in c.reshape(-1, 2):
                cv2.circle(open_canvas, (int(x), int(y)), 1, (0, 200, 0), -1)

        tag = str(epsilon).replace(".", "_")
        save(args.out / f"05_raw_approx_eps_{tag}.png", raw_canvas)
        save(args.out / f"06_open_approx_eps_{tag}.png", open_canvas)
        raw_before = sum(len(c) for c in contours)
        raw_after = sum(len(c) for c in raw_approx)
        open_before = sum(len(c) for c in opened_contours)
        open_after = sum(len(c) for c in open_approx)
        lines.append(
            f"{epsilon:>7g} | {raw_before:>5} -> {raw_after:<5} | "
            f"{open_before:>5} -> {open_after:<5}"
        )

    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved diagnostic images to: {args.out.resolve()}")
    print("Red lines = simplified contours; green dots = retained vertices.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
