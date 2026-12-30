#!/usr/bin/env python3
"""MEAS-B gated cwen A/B runner with an OpenMP placement preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spec_e2e import SPEC_STATS, Case, Server, build_corpus

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("old", "new")
MODES = ("serial", "mtp", "dflash2")
CLAIM_THRESHOLD_PCT = 10.0
MEMORY_KEYS = ("MemTotal", "MemAvailable")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def clean_engine_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("CWEN_") or key.startswith("OMP_") or key == "GOMP_SPINCOUNT":
            del env[key]
    return env


def placement_env(threads: int, complete: bool) -> dict[str, str]:
    env = clean_engine_env()
    env.update(
        {
            "OMP_NUM_THREADS": str(threads),
            "OMP_PROC_BIND": "close",
            "OMP_PLACES": "cores",
            "OMP_DYNAMIC": "false",
        }
    )
    if complete:
        env.update({"OMP_WAIT_POLICY": "passive", "GOMP_SPINCOUNT": "100"})
    return env


def probe_placement(binary: Path, threads: int, complete: bool) -> dict[str, Any]:
    env = placement_env(threads, complete)
    proc = subprocess.run(
        [str(binary), "--check-omp"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=ROOT,
        timeout=30,
    )
    if proc.returncode:
        raise RuntimeError(
            f"{binary}: --check-omp failed rc={proc.returncode}\n{proc.stderr}\n{proc.stdout}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"{binary}: expected one placement JSON line, got {proc.stdout!r}")
    report = json.loads(lines[0])
    thread_cpus = report.get("thread_cpus")
    if not isinstance(thread_cpus, list):
        raise RuntimeError(f"{binary}: placement JSON has no thread_cpus list")
    report["unique_thread_cpus"] = len(set(thread_cpus))
    report["placement_ok"] = (
        report.get("requested_threads") == threads
        and report.get("team_threads") == threads
        and report["unique_thread_cpus"] >= threads
    )
    report["stderr"] = proc.stderr
    return report


def affinity_report(binary: Path, threads: int, regression: bool = True) -> dict[str, Any]:
    binary = binary.resolve()
    report: dict[str, Any] = {
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "parent_cpus": sorted(os.sched_getaffinity(0)),
        "requested_threads": threads,
        "measurement": probe_placement(binary, threads, complete=True),
    }
    if regression:
        report["preset_regression"] = probe_placement(binary, threads, complete=False)
        default = clean_engine_env()
        proc = subprocess.run(
            [str(binary), "--check-omp"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=default,
            cwd=ROOT,
            timeout=30,
        )
        if proc.returncode:
            raise RuntimeError(f"{binary}: default --check-omp failed\n{proc.stderr}")
        report["production_default"] = json.loads(proc.stdout.strip())
        report["production_default"]["stderr"] = proc.stderr
    checks = [report["measurement"]]
    if regression:
        checks.extend((report["preset_regression"], report["production_default"]))
    for check in checks:
        if "placement_ok" not in check:
            cpus = check.get("thread_cpus", [])
            check["unique_thread_cpus"] = len(set(cpus))
            check["placement_ok"] = check.get("team_threads") == check.get(
                "requested_threads"
            ) and check["unique_thread_cpus"] >= check.get("requested_threads", 0)
    report["production_reexec_preserved"] = (
        report["production_default"].get("reexec") is True if regression else None
    )
    report["passed"] = (
        all(check["placement_ok"] for check in checks)
        and report["production_reexec_preserved"] is not False
    )
    return report


def sw_power_cap_admitted(value: dict[str, Any]) -> bool:
    if value.get("sw_power_cap_asserted") is False:
        return True
    if value.get("sw_power_cap_exception") != "meas-b-high-power-v1":
        return False
    samples = value.get("load_samples")
    if not isinstance(samples, list) or not samples:
        return False
    try:
        reasons = [int(sample["clocks_event_reasons"], 16) for sample in samples]
        powers = [float(sample["power_draw_w"]) for sample in samples]
        sm_clocks = [int(sample["sm_clock_mhz"]) for sample in samples]
        memory_clocks = [int(sample["memory_clock_mhz"]) for sample in samples]
    except (KeyError, TypeError, ValueError):
        return False
    return (
        all(not reason & ~(0x4 | 0x400) for reason in reasons)
        and all(power >= 80.0 for power in powers)
        and all(2750 <= clock <= 2780 for clock in sm_clocks)
        and len(set(memory_clocks)) == 1
    )


def validate_admission(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("MEAS-B admission must be a JSON object")
    checks = {
        "passed": value.get("passed") is True,
        "ac_connected": value.get("ac_connected") is True,
        "tuned_pinned": value.get("tuned_pinned") is True,
        "sustained_watts": isinstance(value.get("sustained_watts"), (int, float))
        and value["sustained_watts"] >= 80,
        "triad_gb_s": isinstance(value.get("triad_gb_s"), (int, float))
        and value["triad_gb_s"] >= 320,
        "sw_power_cap_admitted": sw_power_cap_admitted(value),
        "clocks_event_reasons_clear": value.get("clocks_event_reasons_clear") is True,
    }
    value["admission_checks"] = checks
    value["admitted"] = all(checks.values())
    if not value["admitted"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError("MEAS-B admission failed: " + ", ".join(failed))
    return value


def load_corpus(path: Path | None) -> dict[str, Case]:
    if path is None:
        corpus = build_corpus()
        corpus["long-repeat"] = (corpus["repeat"][0] * 4, True)
        corpus["long-code"] = (corpus["code"][0] * 12, False)
        return corpus
    raw = load_json(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("corpus JSON must be a non-empty object")
    corpus: dict[str, Case] = {}
    for name, value in raw.items():
        if not isinstance(value, dict) or not isinstance(value.get("prompt_ids"), list):
            raise ValueError(f"corpus case {name!r} needs a prompt_ids list")
        ids = value["prompt_ids"]
        if not ids or not all(isinstance(token, int) for token in ids):
            raise ValueError(f"corpus case {name!r} has invalid prompt_ids")
        corpus[name] = (ids, bool(value.get("drafting_expected", False)))
    return corpus


def serializable_corpus(corpus: dict[str, Case]) -> dict[str, Any]:
    return {
        name: {"prompt_ids": ids, "drafting_expected": expect_draft}
        for name, (ids, expect_draft) in corpus.items()
    }


def thermal_state() -> dict[str, float]:
    result: dict[str, float] = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            kind = (zone / "type").read_text(encoding="utf-8").strip()
            raw = float((zone / "temp").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        result[f"{zone.name}:{kind}"] = raw / 1000.0 if raw > 1000 else raw
    return result


def memory_state() -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        fields = line.split()
        if fields and fields[0].rstrip(":") in MEMORY_KEYS and len(fields) >= 2:
            result[fields[0].rstrip(":")] = int(fields[1])
    return result


def process_memory(pid: int) -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        lines = Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        fields = line.split()
        if fields and fields[0].rstrip(":") in ("VmRSS", "VmHWM") and len(fields) >= 2:
            result[fields[0].rstrip(":")] = int(fields[1])
    return result


def machine_state() -> dict[str, Any]:
    return {
        "utc": utc_now(),
        "loadavg": list(os.getloadavg()),
        "memory_kib": memory_state(),
        "temperatures_c": thermal_state(),
    }


def machine_metadata() -> dict[str, Any]:
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "system": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
    }


def mode_env(mode: str, dflash: Path) -> dict[str, str]:
    env = placement_env(16, complete=True)
    env.update(
        {
            "CWEN_CTX": "4096",
            "CWEN_SPEC_MAX_DRAFT": "8",
            "CWEN_SPEC_MIN_DRAFT": "2",
            "CWEN_SPEC_COOLDOWN": "8",
        }
    )
    if mode == "serial":
        env.update({"CWEN_SPEC": "0", "CWEN_MTP": "0"})
    elif mode == "mtp":
        env.update({"CWEN_SPEC": "1", "CWEN_MTP": "1"})
    else:
        env.update(
            {
                "CWEN_SPEC": "1",
                "CWEN_MTP": "0",
                "CWEN_DFLASH": str(dflash.resolve()),
            }
        )
    return env


def parse_acceptance(stderr: str, names: list[str], mode: str) -> dict[str, Any]:
    matches = list(SPEC_STATS.finditer(stderr))
    if mode == "serial":
        return {}
    if len(matches) != len(names):
        raise RuntimeError(
            f"{mode}: got {len(matches)} acceptance summaries for {len(names)} frames"
        )
    return {
        name: {
            "cycles": int(match.group(1)),
            "drafted": int(match.group(2)),
            "full_accept": int(match.group(3)),
            "short": int(match.group(4)),
            "avg_kept": float(match.group(5)),
        }
        for name, match in zip(names, matches, strict=True)
    }


def measure_arm(
    arm: str,
    binary: Path,
    commit: str,
    mode: str,
    repetition: int,
    corpus: dict[str, Case],
    args: argparse.Namespace,
) -> dict[str, Any]:
    env = mode_env(mode, args.dflash)
    env["OMP_NUM_THREADS"] = str(args.threads)
    started = machine_state()
    t0 = time.perf_counter()
    server = Server(
        binary.resolve(),
        args.model.resolve(),
        f"{mode}-{arm}-r{repetition}",
        env,
        timeout=args.timeout,
        env_base=env,
    )
    load_s = time.perf_counter() - t0
    frames: dict[str, Any] = {}
    try:
        for name, (ids, _expect_draft) in corpus.items():
            tokens, wall_s = server.frame(ids, args.n_gen)
            if len(tokens) != args.n_gen:
                raise RuntimeError(
                    f"{mode}/{arm}/{name}: got {len(tokens)} tokens, want {args.n_gen}"
                )
            frames[name] = {"tokens": tokens, "wall_s": wall_s}
            print(f"[{mode} r{repetition} {arm}] {name}: {wall_s:.3f}s", flush=True)
        resident_kib = process_memory(server.proc.pid)
    finally:
        stderr = server.close()
    ended = machine_state()
    return {
        "arm": arm,
        "binary": str(binary.resolve()),
        "binary_sha256": sha256_file(binary),
        "commit": commit,
        "mode": mode,
        "repetition": repetition,
        "load_s": load_s,
        "resident_memory_kib": resident_kib,
        "started": started,
        "ended": ended,
        "environment": {
            key: value
            for key, value in env.items()
            if key.startswith("CWEN_") or key.startswith("OMP_") or key == "GOMP_SPINCOUNT"
        },
        "frames": frames,
        "acceptance": parse_acceptance(stderr, list(corpus), mode),
        "stderr_tail": stderr[-4000:],
    }


def first_difference(old: list[int], new: list[int]) -> int | None:
    for index, (left, right) in enumerate(zip(old, new, strict=False)):
        if left != right:
            return index
    return None if len(old) == len(new) else min(len(old), len(new))


def update_summary(report: dict[str, Any]) -> None:
    runs = report["runs"]
    lookup = {(r["mode"], r["repetition"], r["arm"]): r for r in runs}
    comparisons = []
    for mode, repetition, arm in sorted(lookup):
        if arm != "old" or (mode, repetition, "new") not in lookup:
            continue
        new = lookup[(mode, repetition, "new")]
        for name, old_frame in lookup[(mode, repetition, "old")]["frames"].items():
            new_frame = new["frames"][name]
            old_tokens, new_tokens = old_frame["tokens"], new_frame["tokens"]
            comparisons.append(
                {
                    "mode": mode,
                    "repetition": repetition,
                    "workload": name,
                    "identical": old_tokens == new_tokens,
                    "first_difference": first_difference(old_tokens, new_tokens),
                }
            )
    report["stream_comparisons"] = comparisons
    summary: dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in runs}):
        mode_runs = [r for r in runs if r["mode"] == mode]
        workloads = sorted({name for r in mode_runs for name in r["frames"]})
        per_workload: dict[str, Any] = {}
        for name in workloads:
            arms: dict[str, Any] = {}
            for arm in ARMS:
                walls = [r["frames"][name]["wall_s"] for r in mode_runs if r["arm"] == arm]
                if walls:
                    arms[arm] = {
                        "raw_wall_s": walls,
                        "min_wall_s": min(walls),
                        "median_wall_s": statistics.median(walls),
                        "max_wall_s": max(walls),
                    }
            if set(arms) == set(ARMS):
                old_med = arms["old"]["median_wall_s"]
                new_med = arms["new"]["median_wall_s"]
                arms["median_reduction_pct"] = 100.0 * (old_med - new_med) / old_med
            per_workload[name] = arms
        reductions = []
        for repetition in sorted({r["repetition"] for r in mode_runs}):
            old_run = lookup.get((mode, repetition, "old"))
            new_run = lookup.get((mode, repetition, "new"))
            if old_run is None or new_run is None:
                continue
            old_total = sum(f["wall_s"] for f in old_run["frames"].values())
            new_total = sum(f["wall_s"] for f in new_run["frames"].values())
            reductions.append(100.0 * (old_total - new_total) / old_total)
        summary[mode] = {
            "per_workload": per_workload,
            "paired_total_reduction_pct": reductions,
            "median_paired_total_reduction_pct": statistics.median(reductions)
            if reductions
            else None,
        }
    report["summary"] = summary
    dflash = summary.get("dflash2")
    median_reduction = dflash["median_paired_total_reduction_pct"] if dflash else None
    comparisons_ok = all(item["identical"] for item in comparisons)
    report["correctness_passed"] = comparisons_ok
    report["primary_claim_met"] = (
        median_reduction is not None
        and median_reduction >= CLAIM_THRESHOLD_PCT
        and all(item["identical"] for item in comparisons if item["mode"] == "dflash2")
        if dflash
        else None
    )


def binary_config(path: Path, commit: str, source_patch: Path | None = None) -> dict[str, str]:
    result = {"binary": str(path.resolve()), "commit": commit, "sha256": sha256_file(path)}
    if source_patch is not None:
        result["source_patch"] = str(source_patch.resolve())
        result["source_patch_sha256"] = sha256_file(source_patch)
    return result


def run_ab(args: argparse.Namespace) -> int:
    for arm in ARMS:
        binary = getattr(args, arm)
        if not binary.is_file():
            raise ValueError(f"missing {arm} binary: {binary}")
        commit = getattr(args, f"{arm}_commit")
        if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
            raise ValueError(f"--{arm}-commit must be a Git commit hash")
    if args.old_source_patch is not None and not args.old_source_patch.is_file():
        raise ValueError(f"missing old source patch: {args.old_source_patch}")
    if args.repetitions < 1 or args.n_gen < 1 or args.threads < 1:
        raise ValueError("repetitions, n-gen, and threads must be positive")
    if args.output.exists() and not args.force:
        raise ValueError(f"output exists: {args.output}; choose another path or use --force")
    admission = validate_admission(load_json(args.admission))
    corpus = load_corpus(args.corpus_json)
    modes = [name.strip() for name in args.modes.split(",") if name.strip()]
    unknown_modes = sorted(set(modes) - set(MODES))
    if unknown_modes:
        raise ValueError(f"unknown modes: {unknown_modes}; choose from {MODES}")
    selected = [name.strip() for name in args.workloads.split(",") if name.strip()]
    if selected:
        unknown = sorted(set(selected) - set(corpus))
        if unknown:
            raise ValueError(f"unknown workloads: {unknown}; have {sorted(corpus)}")
        corpus = {name: corpus[name] for name in selected}

    print("Checking old/new OpenMP placement before model load", flush=True)
    old_affinity = affinity_report(args.old, args.threads, regression=False)
    new_affinity = affinity_report(args.new, args.threads, regression=True)
    if not old_affinity["passed"] or not new_affinity["passed"]:
        raise ValueError("OpenMP placement preflight failed; no model measurement started")

    report: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "status": "running",
        "claim": {
            "mode": "dflash2",
            "metric": "median paired whole-corpus frame-wall reduction",
            "minimum_reduction_pct": CLAIM_THRESHOLD_PCT,
            "token_streams": "identical",
        },
        "admission": admission,
        "binaries": {
            "old": binary_config(args.old, args.old_commit, args.old_source_patch),
            "new": binary_config(args.new, args.new_commit),
        },
        "config": {
            "model": str(args.model.resolve()),
            "dflash": str(args.dflash.resolve()),
            "modes": modes,
            "repetitions": args.repetitions,
            "n_gen": args.n_gen,
            "threads": args.threads,
        },
        "machine": machine_metadata(),
        "affinity": {"old": old_affinity, "new": new_affinity},
        "corpus": serializable_corpus(corpus),
        "runs": [],
        "errors": [],
    }
    update_summary(report)
    save_json(args.output, report)
    commits = {"old": args.old_commit, "new": args.new_commit}
    binaries = {"old": args.old, "new": args.new}
    try:
        for mode in modes:
            for repetition in range(1, args.repetitions + 1):
                order = ARMS if repetition % 2 else tuple(reversed(ARMS))
                for arm in order:
                    record = measure_arm(
                        arm, binaries[arm], commits[arm], mode, repetition, corpus, args
                    )
                    report["runs"].append(record)
                    update_summary(report)
                    save_json(args.output, report)
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "failed"
        report["errors"].append({"utc": utc_now(), "error": repr(exc)})
        raise
    finally:
        update_summary(report)
        save_json(args.output, report)
    print(
        json.dumps(
            {"summary": report["summary"], "claim_met": report["primary_claim_met"]}, indent=2
        )
    )
    return 0 if report["correctness_passed"] else 1


def run_affinity(args: argparse.Namespace) -> int:
    report = affinity_report(args.run, args.threads)
    if args.output:
        save_json(args.output, report)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    affinity = sub.add_parser("affinity", help="verify preset and production OpenMP placement")
    affinity.add_argument("--run", type=Path, default=Path("./cwen"))
    affinity.add_argument("--threads", type=int, default=16)
    affinity.add_argument("--output", type=Path)
    affinity.set_defaults(handler=run_affinity)

    run = sub.add_parser("run", help="run interleaved old/new whole-model A/B measurements")
    run.add_argument("--old", type=Path, required=True)
    run.add_argument("--new", type=Path, required=True)
    run.add_argument("--old-commit", required=True)
    run.add_argument("--old-source-patch", type=Path)
    run.add_argument("--new-commit", required=True)
    run.add_argument("--admission", type=Path, required=True, help="MEAS-B admission JSON")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", type=Path, default=ROOT / "model/Qwen3.8-27B-Q4_0.gguf")
    run.add_argument("--dflash", type=Path, default=ROOT / "model/dflash2.spec")
    run.add_argument("--modes", default="dflash2", help="comma list: serial,mtp,dflash2")
    run.add_argument("--workloads", default="", help="comma list; default all corpus cases")
    run.add_argument("--corpus-json", type=Path, help="explicit prompt-id corpus for reproduction")
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--n-gen", type=int, default=64)
    run.add_argument("--threads", type=int, default=16)
    run.add_argument("--timeout", type=float, default=900.0)
    run.add_argument("--force", action="store_true")
    run.set_defaults(handler=run_ab)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.handler(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        json.JSONDecodeError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"flagship_ab: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
