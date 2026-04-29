"""better_grayscale CLI entry point."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    """Command-line interface for the better-grayscale PDF converter."""
    parser = argparse.ArgumentParser(
        prog="better-grayscale",
        description=(
            "Convert a full-colour academic PDF to a perceptually optimised "
            "grayscale PDF that preserves the distinguishability of isoluminant "
            "plot colours."
        ),
    )
    parser.add_argument("input", help="Input PDF file path.")
    parser.add_argument("output", help="Output (grayscale) PDF file path.")
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        metavar="N",
        help="Rasterisation DPI (default: 300).",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=10,
        metavar="K",
        help="Number of K-Means colour clusters, 2–20 (default: 10).",
    )
    parser.add_argument(
        "--monochrome-threshold",
        type=float,
        default=5.0,
        metavar="T",
        help=(
            "Colour-variance threshold below which a page is treated as "
            "already monochrome and converted via a simple L* mapping "
            "(default: 5.0)."
        ),
    )
    parser.add_argument(
        "--blend-sigma",
        type=float,
        default=3.0,
        metavar="S",
        help=(
            "Width of the Gaussian blending kernel in CIELAB units used for "
            "anti-aliasing at cluster boundaries (default: 3.0)."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print progress information.",
    )

    args = parser.parse_args()

    if args.clusters < 2 or args.clusters > 20:
        parser.error("--clusters must be between 2 and 20.")

    if args.dpi < 72:
        parser.error("--dpi must be at least 72.")

    try:
        from better_grayscale.converter import convert_pdf
    except ImportError as exc:
        sys.exit(f"Dependency not available: {exc}")

    if args.verbose:
        print(f"Converting '{args.input}' → '{args.output}'")
        print(
            f"  DPI={args.dpi}, clusters={args.clusters}, "
            f"monochrome_threshold={args.monochrome_threshold}, "
            f"blend_sigma={args.blend_sigma}"
        )

    convert_pdf(
        args.input,
        args.output,
        dpi=args.dpi,
        n_clusters=args.clusters,
        monochrome_threshold=args.monochrome_threshold,
        blend_sigma=args.blend_sigma,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
