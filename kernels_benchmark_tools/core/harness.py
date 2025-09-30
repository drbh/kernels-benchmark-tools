from __future__ import annotations
import json, os, time, uuid, statistics as stats, platform
from typing import Any, Callable, Dict, Iterable, List, Sequence
import torch

IMPLS: Dict[str, Callable] = {}


def add(name: str, fn: Callable, tags: Dict[str, str] | None = None):
    IMPLS[name] = fn
    IMPLS[name]._tags = tags or {}
    return fn


def _env_block() -> dict:
    cuda = torch.version.cuda or ""
    gpu, sm = "", ""
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu, sm = p.name, f"{p.major}.{p.minor}"
    return {
        "torch": torch.__version__,
        "cuda": cuda,
        "gpu": gpu,
        "sm": sm,
        "py": platform.python_version(),
        "plat": platform.platform(),
    }


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak():
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return None


def _event_pair():
    if torch.cuda.is_available():
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
    return None


def _elapsed_ms(ev_pair, t0=None):
    if ev_pair is not None:
        start, end = ev_pair
        end.record()
        _sync()
        return float(start.elapsed_time(end))
    return (time.perf_counter() - t0) * 1e3


def _quantiles(xs: List[float], qs=(0.10, 0.50, 0.90)) -> tuple[float, ...]:
    if not xs:
        return tuple(float("nan") for _ in qs)
    xs = sorted(xs)
    n = len(xs) - 1
    return tuple(float(xs[max(0, min(n, int(q * n)))]) for q in qs)


def run(
    workloads: Iterable[dict],
    *,
    jsonl: str = "bench.jsonl",
    reps: int = 10,
    warmup: int = 3,
    gen: Callable[[dict], Sequence[Any]],
    ref: Callable[[Sequence[Any]], Any],
    cmp: Callable[[Any, Any], dict],
    include: List[str] | None = None,
    exclude: List[str] | None = None,
):
    os.makedirs(os.path.dirname(jsonl) or ".", exist_ok=True)
    run_id = uuid.uuid4().hex
    names = list(IMPLS.keys())
    if include:
        names = [n for n in names if n in set(include)]
    if exclude:
        names = [n for n in names if n not in set(exclude)]
    env = _env_block()
    now = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    for wl in workloads:
        inputs = gen(wl)
        ref_out = ref(inputs)
        for name in names:
            fn = IMPLS[name]
            try:
                _reset_peak()
                # first call (compile)
                ev = _event_pair()
                if ev:
                    ev[0].record()
                else:
                    t0 = time.perf_counter()
                fn(*inputs)
                _sync()
                compile_ms = _elapsed_ms(ev, t0 if ev is None else None)
                # warmup
                for _ in range(max(0, warmup - 1)):
                    fn(*inputs)
                    _sync()
                # reps
                times = []
                for _ in range(reps):
                    ev = _event_pair()
                    if ev:
                        ev[0].record()
                    else:
                        t0 = time.perf_counter()
                    fn(*inputs)
                    _sync()
                    times.append(_elapsed_ms(ev, t0 if ev is None else None))
                out = fn(*inputs)
                _sync()
                corr = cmp(out, ref_out)
                p10, p50, p90 = _quantiles(times, (0.10, 0.50, 0.90))
                rec = {
                    "ts": now(),
                    "run": run_id,
                    "impl": name,
                    "tags": getattr(fn, "_tags", {}),
                    "wl": wl,
                    "env": env,
                    "lat_ms": {
                        "p10": p10,
                        "p50": p50,
                        "p90": p90,
                        "mean": float(stats.fmean(times)),
                        "reps": reps,
                        "warmup": warmup,
                    },
                    "compile_ms": compile_ms,
                    "peak_bytes": _peak(),
                    "ok": bool(corr.get("ok", False)),
                    "absmax": corr.get("absmax"),
                    "corr": corr,
                    "err": None,
                }
            except Exception as e:
                rec = {
                    "ts": now(),
                    "run": run_id,
                    "impl": name,
                    "tags": getattr(fn, "_tags", {}),
                    "wl": wl,
                    "env": env,
                    "lat_ms": None,
                    "compile_ms": None,
                    "peak_bytes": None,
                    "ok": False,
                    "absmax": None,
                    "corr": {},
                    "err": {"type": type(e).__name__, "msg": str(e)},
                }
            with open(jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
