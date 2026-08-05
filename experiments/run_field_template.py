"""Run label-free JWRNet deployment on a locally licensed field section."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from jwrnet.field import infer_field_section, load_section


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Process a NumPy field section in [samples, traces] order. Expected "
            "manuscript shapes are Kumano 400x608, Lu203 501x879, Lulia "
            "400x592, and TP 240x352."
        )
    )
    parser.add_argument("input", type=Path, help="Input .npy or .npz file")
    parser.add_argument(
        "--array-key", help="Array key when the NPZ input contains multiple arrays"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/field_result.npz")
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--target-frequency", type=float, default=50.0)
    parser.add_argument(
        "--sample-interval", type=float, default=0.002,
        help="Sampling interval in seconds; default: 0.002",
    )
    parser.add_argument(
        "--frequency-bank",
        default="20,25,30,35,40,45,50,55,60",
        help="Comma-separated initial-frequency candidates in Hz",
    )
    parser.add_argument("--bank-traces", type=int, default=32)
    args = parser.parse_args()

    frequency_bank = tuple(
        float(value.strip())
        for value in args.frequency_bank.split(",")
        if value.strip()
    )
    section = load_section(args.input, args.array_key)
    result = infer_field_section(
        section,
        initial_frequencies_hz=frequency_bank,
        bank_trace_count=args.bank_traces,
        target_frequency_hz=args.target_frequency,
        dt=args.sample_interval,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print(f"input shape: {section.shape}")
    print(f"windows: {len(result['window_start'])}")
    print(
        "mean estimated frequency: "
        f"{float(np.mean(result['estimated_peak_frequency_hz'])):.3f} Hz"
    )
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
