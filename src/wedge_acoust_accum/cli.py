from __future__ import annotations

import argparse
import json
from typing import Sequence

from .acoustic_ver_wal.dto import AcousticRuleVersion
from .coordinator import AcousticAlignmentCoordinator
from .http_api import create_http_server
from .wedge_replay_bench.facade import WedgeReplayBenchService, generate_chamber_dataset


def _cmd_demo(args: argparse.Namespace) -> int:
    coordinator = AcousticAlignmentCoordinator(db_path=args.db)
    try:
        rule_v1 = AcousticRuleVersion("v1", cutoff_hz=100.0, target_impedance_rayl=415.0, baseline_offset_rayl=1e8, note="demo-baseline")
        rule_v2 = AcousticRuleVersion("v2", cutoff_hz=80.0, target_impedance_rayl=418.0, learning_rate=0.04, baseline_offset_rayl=1e8, note="demo-low-cutoff")
        coordinator.register_rule(rule_v1, activate=True)
        coordinator.register_rule(rule_v2, activate=False)
        dataset = generate_chamber_dataset(num_items=args.items, seed=args.seed, high_baseline_offset=1e8)
        outcome = coordinator.align_batch("demo-batch-001", dataset, reference_watermark_ts=1700000100.0, chamber_id="CH-ANECHOIC-01")
        parity = WedgeReplayBenchService().verify_five_mode_parity([c for c in dataset if c.event_ts <= 1700000100.0], rule_v1, seed=args.seed)
        state = coordinator.get_state_snapshot(chamber_id="CH-ANECHOIC-01")
        summary = {
            "command": "demo", "active_rule_version": outcome.rule_version,
            "active_count": outcome.active_count, "masked_count": outcome.masked_count,
            "future_leaked_count": outcome.future_leaked_count, "watermark_ts": outcome.watermark_ts,
            "checkpoint_digest": outcome.accumulator_digest, "quarantined_walls": list(outcome.quarantined_walls),
            "weights": list(outcome.weights), "top_wedges": list(outcome.top_wedges),
            "batch_parity_max_weight_delta": parity.max_weight_delta,
            "batch_parity_max_metric_delta": parity.max_metric_delta,
            "batch_parity_passed": parity.all_passed, "latest_checkpoint_id": state["latest_checkpoint_id"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if parity.all_passed else 1
    finally:
        coordinator.close()


def _cmd_bench(args: argparse.Namespace) -> int:
    report = WedgeReplayBenchService().run_memory_throughput_bench(items=args.items, batches=args.batches, seed=args.seed)
    print(json.dumps({"command": "bench", **report.to_dict()}, ensure_ascii=False, indent=2))
    return 0 if report.linear_memory_ok else 1


def _cmd_fault_replay(args: argparse.Namespace) -> int:
    report = WedgeReplayBenchService().run_fault_replay(num_items=args.items, seed=args.seed)
    print(json.dumps({"command": "fault-replay", **report.to_dict()}, ensure_ascii=False, indent=2))
    return 0 if report.overall_passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    coordinator = AcousticAlignmentCoordinator(db_path=args.db)
    server = create_http_server(host=args.host, port=args.port, coordinator=coordinator)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
        coordinator.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wedge-acoust-accum", description="Anechoic chamber acoustic wedge ranking alignment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run synthetic chamber alignment pipeline and parity check")
    p_demo.add_argument("--items", type=int, default=64)
    p_demo.add_argument("--seed", type=int, default=9925)
    p_demo.add_argument("--db", type=str, default=":memory:")
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("bench", help="Run streaming throughput and tracemalloc memory benchmark")
    p_bench.add_argument("--items", type=int, default=600)
    p_bench.add_argument("--batches", type=int, default=12)
    p_bench.add_argument("--seed", type=int, default=9925)
    p_bench.set_defaults(func=_cmd_bench)

    p_fault = sub.add_parser("fault-replay", help="Verify 5-mode parity, retraction, and version isolation")
    p_fault.add_argument("--items", type=int, default=96)
    p_fault.add_argument("--seed", type=int, default=9925)
    p_fault.set_defaults(func=_cmd_fault_replay)

    p_serve = sub.add_parser("serve", help="Start pure-stdlib acoustic alignment HTTP API server")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--db", type=str, default=":memory:")
    p_serve.set_defaults(func=_cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
