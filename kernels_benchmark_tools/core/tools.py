import json, sys, time, collections as C
from typing import List, Dict, Any, Optional


def load_jsonl(paths: List[str]) -> List[Dict[str, Any]]:
    return [json.loads(l) for p in paths for l in open(p)]


def summarize(jsonl_files: List[str]):
    rows = load_jsonl(jsonl_files)
    g = C.defaultdict(list)
    failed = C.defaultdict(list)

    for r in rows:
        key = (r["impl"], r["wl"]["name"])
        if r.get("lat_ms"):
            g[key].append(r)
        else:
            failed[key].append(r)

    keys = sorted(set(g.keys()) | set(failed.keys()))
    print(f"{'impl':24} {'wl':18}  p50(ms)  ok")

    for k in keys:
        impl, wl = k
        if k in g:
            rs = g[k]
            p50 = sum(r["lat_ms"]["p50"] for r in rs) / len(rs)
            ok = all(r.get("ok", False) for r in rs)
            print(f"{impl:24} {wl:18}  {p50:7.2f}  {str(ok):>3}")
        elif k in failed:
            rs = failed[k]
            err_msg = rs[0].get("err", {}).get("msg", "Unknown error")
            print(f"{impl:24} {wl:18}    FAIL  False")
            print(f"  Error: {err_msg}")


def outliers(jsonl_files: List[str], top_n: int = 3):
    rows = load_jsonl(jsonl_files)

    outliers = []
    for r in rows:
        if r.get("lat_ms") and r.get("ok"):
            p50 = r["lat_ms"]["p50"]
            p90 = r["lat_ms"]["p90"]
            outlier_score = p90 / p50 if p50 > 0 else 0
            outliers.append((outlier_score, r))

    outliers.sort(key=lambda x: x[0], reverse=True)

    print(f"Top {top_n} outlier runs (p90/p50 ratio):")
    print(f"{'ratio':>6} {'impl':20} {'wl':15} {'p50':>8} {'p90':>8}")

    for score, r in outliers[:top_n]:
        impl = r["impl"]
        wl = r["wl"]["name"]
        p50 = r["lat_ms"]["p50"]
        p90 = r["lat_ms"]["p90"]
        print(f"{score:6.2f} {impl:20} {wl:15} {p50:8.2f} {p90:8.2f}")


def get_gpu_power() -> Optional[float]:
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        return power_mw / 1000.0
    except (ImportError, Exception):
        return None


def power():
    power = get_gpu_power()
    if power:
        print(f"Current GPU power: {power:.1f}W")
    else:
        print("GPU power monitoring not available (need nvidia-ml-py + NVIDIA GPU)")


def plot_latency(records: List[Dict[str, Any]], save_path: str = "latency.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required")

    valid_records = [r for r in records if r.get("ok") and r.get("lat_ms")]
    if not valid_records:
        print("No valid records found")
        return

    impls = {}
    for record in valid_records:
        impl = record["impl"]
        wl_name = record["wl"]["name"]
        p50 = record["lat_ms"]["p50"]

        if impl not in impls:
            impls[impl] = {"workloads": [], "p50": []}
        impls[impl]["workloads"].append(wl_name)
        impls[impl]["p50"].append(p50)

    plt.figure(figsize=(12, 8))
    for impl, data in impls.items():
        plt.plot(data["workloads"], data["p50"], marker="o", label=impl)

    plt.xlabel("Workload")
    plt.ylabel("Latency P50 (ms)")
    plt.title("Attention Implementation Latency")
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved {save_path}")


def viz(jsonl_files: List[str]):
    records = load_jsonl(jsonl_files)
    print(f"Loaded {len(records)} records")
    plot_latency(records)


def main():
    if len(sys.argv) < 2:
        print("Usage: python tools.py <command> [files...]")
        print("Commands: summarize, outliers, power, viz")
        return

    cmd = sys.argv[1]
    files = sys.argv[2:] if len(sys.argv) > 2 else ["attn.jsonl"]

    if cmd == "summarize":
        summarize(files)
    elif cmd == "outliers":
        outliers(files)
    elif cmd == "power":
        power()
    elif cmd == "viz":
        viz(files)
    else:
        print(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
