from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Nhu cầu H3, ma trận OD và tối ưu CMCLP")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "planning.yaml",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("h3", help="Tổng hợp nhu cầu theo ô H3")
    commands.add_parser("od", help="Lập H3 và tính ma trận thời gian đi đường")
    commands.add_parser("cmclp", help="Giải S0–S3 từ kết quả OD")
    commands.add_parser("all", help="Chạy H3, OD và CMCLP")
    distance = commands.add_parser("haversine", help="Tính cự ly đường chim bay (km)")
    for name in ("lat1", "lon1", "lat2", "lon2"):
        distance.add_argument(name, type=float)
    args = parser.parse_args()

    if args.command == "haversine":
        from src.haversine import haversine_km

        if not (
            -90 <= args.lat1 <= 90
            and -90 <= args.lat2 <= 90
            and -180 <= args.lon1 <= 180
            and -180 <= args.lon2 <= 180
        ):
            distance.error("Vĩ độ phải trong [-90, 90] và kinh độ trong [-180, 180].")
        print(f"{haversine_km((args.lat1, args.lon1), (args.lat2, args.lon2)):.6f} km")
        return

    from src.p00_config import load_config

    config = load_config(args.config)
    if args.command == "h3":
        from src.p09_scenarios import prepare_h3

        prepare_h3(config)
        return
    if args.command in {"od", "all"}:
        from src.p09_scenarios import prepare_od

        prepare_od(config)
    if args.command in {"cmclp", "all"}:
        from src.p09_scenarios import run_baseline, run_optimization

        run_optimization(config, baseline=run_baseline(config))


if __name__ == "__main__":
    main()
