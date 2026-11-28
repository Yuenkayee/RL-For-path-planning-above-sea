"""Rebuild thesis figures/tables from per-flight records without loading a batch into RAM."""

import csv
import json
from collections import Counter, defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODES = ("kinematic", "closed")
OUTCOMES = ("success", "storm_collision", "out_of_bounds", "timeout", "ship_exit")


def quantile(values, level=0.5):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, level)) if len(values) else np.nan


def table(folder, name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metrics(data, cfg):
    def get(names):
        return np.column_stack([data[key] for key in names.split()]).astype(float)

    pos = get("n e d")
    vel = get("vn ve vd")
    cmd = get("cmd_n cmd_e cmd_d")
    raw = get("raw_n raw_e raw_d")
    ref = get("ref_n ref_e ref_d")
    ship = get("ship_n ship_e")
    times = data["time"].astype(float)
    dt = np.diff(times)
    course = data["course"]
    action = data["action"]
    moving = action != 0
    err = vel - cmd
    offset = pos - ref
    tangent = np.column_stack((np.cos(course), np.sin(course)))
    along = np.sum(offset[:, :2] * tangent, axis=1)
    cross = offset[:, 1] * tangent[:, 0] - offset[:, 0] * tangent[:, 1]
    speed = np.linalg.norm(vel[:, :2], axis=1)
    good = (speed >= cfg["course_threshold_mps"]) & (
        np.linalg.norm(cmd[:, :2], axis=1) >= cfg["course_threshold_mps"]
    )
    angle = np.angle(
        np.exp(1j * (np.arctan2(vel[:, 1], vel[:, 0]) - np.arctan2(cmd[:, 1], cmd[:, 0]))), deg=True
    )
    rmse = np.sqrt(np.average(err[1:] ** 2, weights=dt, axis=0))
    clearance = data["clearance"]
    drift = np.linalg.norm(offset[:, :2], axis=1)
    stable = []
    events = []
    starts = np.r_[0, np.flatnonzero(np.diff(action) != 0) + 1]
    ends = np.r_[starts[1:], len(action)]
    for start, end in zip(starts, ends, strict=True):
        if not moving[start]:
            begin = None
            settled = np.nan
            for index in range(start, end):
                if speed[index] > cfg["wait_speed_band_mps"]:
                    begin = None
                    continue
                if begin is None:
                    begin = times[index]
                if times[index] - begin >= cfg["wait_dwell_s"]:
                    settled = begin - times[start]
                    break
            stable.append(settled)
        if start:
            duration = times[end - 1] - times[start]
            grid = np.arange(0, 6.01, 0.2)
            segment = slice(start, end)
            kind = "wait" if not moving[start] else "resume" if not moving[start - 1] else "turn"
            channels = [
                np.linalg.norm(raw[segment, :2], axis=1),
                np.linalg.norm(cmd[segment, :2], axis=1),
                speed[segment],
                offset[segment, 2],
            ]
            event = np.vstack(
                [np.interp(grid, times[segment] - times[start], channel) for channel in channels]
            )
            event[:, grid > duration] = np.nan
            events.append((kind, event))
    result = dict(
        length_nm=np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum() / 1852,
        duration_min=times[-1] / 60,
        clear_nm=quantile(clearance, 0),
        edge_nm=quantile(clearance[data["edge"] == 1], 0),
        cross_m=quantile(np.abs(cross[moving]), 0.95),
        along_m=quantile(np.abs(along[moving]), 0.95),
        drift_m=quantile(drift[~moving], 1),
        rmse_n=rmse[0],
        rmse_e=rmse[1],
        rmse_d=rmse[2],
        height_peak_m=quantile(abs(offset[:, 2]), 1),
        course_mae_deg=np.average(abs(angle[1:][good[1:]]), weights=dt[good[1:]])
        if good[1:].any()
        else np.nan,
        terminal_height_error_m=offset[-1, 2],
        horiz_error_p95=quantile(np.linalg.norm(err[:, :2], axis=1), 0.95),
        clip_fraction=np.average(np.linalg.norm(raw[1:] - cmd[1:], axis=1) > 1e-5, weights=dt),
        settled_s=quantile(stable),
        wait_events=len(stable),
        unsettled=sum(not np.isfinite(value) for value in stable),
        terminal_distance_nm=np.linalg.norm(pos[-1, :2] - ship[-1]) / 1852,
        terminal_rel_mps=np.linalg.norm(
            vel[-1, :2] - (ship[-1] - ship[0]) / (times[-1] - times[0])
        ),
    )
    return result, events


def report(out):
    manifest = json.loads((out / "manifest.json").read_text())
    cfg = manifest["config"]
    source = out / "formal"
    folder = out / "reports"
    folder.mkdir(exist_ok=True)
    groups = defaultdict(list)
    responses = defaultdict(list)
    complete = []
    metrics_rows = []
    integrity = []
    terminations = []
    paths = []
    guidance = []
    pairs = []
    attempts = (
        Counter(
            tuple(value)
            for value in map(json.loads, (out / "attempts.jsonl").read_text().splitlines())
        )
        if (out / "attempts.jsonl").exists()
        else Counter()
    )

    def save(fig, number):
        fig.tight_layout()
        fig.savefig(folder / f"fig4-{number}.png", dpi=140)
        plt.close(fig)

    for case in manifest["cases"]:
        groups[case["area"], case["count"], case["speed"]].append(case)
    for group, cases in groups.items():
        common = dict(zip(("area", "count", "speed"), group, strict=True))
        runs = {mode: [] for mode in MODES}
        paired = []
        for case in cases:
            pair = []
            for mode in MODES:
                path = source / f"{case['seed']}-{mode}.json"
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                if row["outcome"] not in OUTCOMES:
                    continue
                with np.load(path.with_suffix(".npz")) as data:
                    summary, events = metrics(data, cfg)
                if mode == "closed":
                    for kind, event in events:
                        responses[kind].append(event)
                row = {**row, **summary}
                runs[mode].append(row)
                pair.append(row)
                metrics_rows.append({key: val for key, val in row.items() if key != "initial"})
            if len(pair) == 2:
                if pair[0]["initial"] != pair[1]["initial"]:
                    raise ValueError(f"Unpaired inputs: {case['seed']}")
                paired.append(pair)
                complete.append(pair)
        integ = dict(**common, planned_pairs=len(cases), paired=len(paired))
        for mode in MODES:
            records = runs[mode]
            n = len(records)
            counts = Counter(row["outcome"] for row in records)
            success = [row for row in records if row["outcome"] == "success"]
            integ[mode] = n
            integ[mode + "_attempts"] = sum(
                attempts["formal", case["seed"], mode] for case in cases
            )
            integ[mode + "_unresolved"] = len(cases) - n
            agg = dict(
                **common,
                mode=mode,
                n=n,
                **{key: counts[key] for key in OUTCOMES},
                success_lower=counts["success"] / len(cases),
                success_upper=(counts["success"] + len(cases) - n) / len(cases),
            )
            agg.update(
                {
                    key: quantile([row[key] for row in success])
                    for key in (
                        "terminal_distance_nm",
                        "terminal_rel_mps",
                        "terminal_height_error_m",
                    )
                }
            )
            terminations.append(agg)
            keys = (
                "clear_nm",
                "edge_nm",
                "cross_m",
                "along_m",
                "drift_m",
                "rmse_n",
                "rmse_e",
                "rmse_d",
                "height_peak_m",
                "course_mae_deg",
                "horiz_error_p95",
                "clip_fraction",
                "settled_s",
            )
            guide = dict(**common, mode=mode)
            for key in keys:
                values = [row[key] for row in records]
                guide[key] = quantile(values, 0.05 if key in ("clear_nm", "edge_nm") else 0.5)
                guide["n_" + key] = int(np.isfinite(values).sum())
            guide["unsettled"] = sum(row["unsettled"] for row in records)
            guidance.append(guide)
        integrity.append(integ)
        both = [(a, b) for a, b in paired if a["outcome"] == b["outcome"] == "success"]
        delta = np.array(
            [int(b["outcome"] == "success") - int(a["outcome"] == "success") for a, b in paired]
        )
        pairs.append(delta)
        row = dict(
            **common,
            paired=len(paired),
            both_success=len(both),
            closed_only=int((delta == 1).sum()),
            ideal_only=int((delta == -1).sum()),
            both_failed=len(paired) - len(both) - int(abs(delta).sum()),
        )
        for key in ("length_nm", "duration_min"):
            values = [b[key] - a[key] for a, b in both]
            row[key + "_difference"] = quantile(values)
            row[key + "_left95"], row[key + "_right95"] = (
                np.quantile(
                    np.random.default_rng(43).choice(values, (10000, len(values))).mean(axis=1),
                    [0.025, 0.975],
                )
                if values
                else (np.nan, np.nan)
            )
            row[key + "_mean"] = np.mean(values) if values else np.nan
        for mode in MODES:
            row[mode + "_clear_p05"] = quantile([r["clear_nm"] for r in runs[mode]], 0.05)
        paths.append(row)
    table(folder, "table4-7", integrity)
    table(folder, "table4-8", terminations)
    table(folder, "table4-9", paths)
    table(folder, "table4-10", guidance)
    table(folder, "flight_metrics", metrics_rows)
    names = list(groups)
    idx = np.arange(len(names))
    lab = [f"{a}/{b}/{c}" for a, b, c in names]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for mode, axrow in zip(MODES, axes, strict=True):
        for wind, ax in zip((0, 16, 32), axrow, strict=True):
            rows = [r for r in terminations if r["mode"] == mode and r["speed"] == wind]
            matrix = np.array([r["success"] / r["n"] if r["n"] else np.nan for r in rows]).reshape(
                3, 3
            )
            ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            ax.set(
                title=f"{mode}: {wind} kn",
                xticks=range(3),
                xticklabels=[8, 12, 16],
                yticks=range(3),
                yticklabels=[1, 1.25, 1.5],
            )
            for cell, r in enumerate(rows):
                ax.text(
                    cell % 3, cell // 3, f"{r['success']}/{r['n']}", ha="center", color="darkorange"
                )
    save(fig, 18)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axhline(0, color="gray")
    ax.scatter(idx, [100 * np.mean(d) if len(d) else np.nan for d in pairs])
    ax.set_xticks(idx, lab, rotation=90)
    ax.set_ylabel("Closed - kinematic (percentage points)")
    if all(len(d) == 9 for d in pairs):
        rng = np.random.default_rng(43)
        boot = np.mean([rng.choice(d, (10000, len(d))).mean(axis=1) for d in pairs], axis=0) * 100
        ax.set_title(
            f"Equal-weight paired difference: {np.mean(pairs) * 100:.1f} pp; stratified 95% CI {np.quantile(boot, [0.025, 0.975]).round(1)}"
        )
    else:
        ax.set_title("Incomplete pairs: no confirmatory overall estimate")
    save(fig, 19)
    fig, ax = plt.subplots()
    selected = [
        r
        for r in terminations
        if (r["area"], r["count"], r["speed"]) in [(1.0, 12, 16), (1.5, 16, 32)]
    ]
    bottom = np.zeros(len(selected))
    for key in OUTCOMES:
        height = [100 * r[key] / r["n"] if r["n"] else np.nan for r in selected]
        ax.bar(range(len(selected)), height, bottom=bottom, label=key)
        bottom += height
    ax.set_xticks(
        range(len(selected)), [f"{r['mode']}\n{r['speed']} kn n={r['n']}" for r in selected]
    )
    ax.legend(fontsize=7)
    ax.set_ylabel("% of valid flights")
    save(fig, 20)
    fig, axes = plt.subplots(1, 2)
    both = [(a, b) for a, b in complete if a["outcome"] == b["outcome"] == "success"]
    for ax, key in zip(axes, ("length_nm", "duration_min"), strict=True):
        ax.scatter(range(len(both)), [b[key] - a[key] for a, b in both], s=7)
        ax.axhline(0, color="gray")
        ax.set(title=f"{key}: closed - ideal", xlabel=f"Paired success (n={len(both)})")
    save(fig, 21)
    fig, ax = plt.subplots()
    for mode in MODES:
        rr = [r for r in metrics_rows if r["mode"] == mode]
        ax.scatter([r["edge_nm"] for r in rr], [r["clear_nm"] for r in rr], s=10, label=mode)
    ax.set(xlabel="Decision-end clearance (nm)", ylabel="Sampled path clearance (nm)")
    ax.legend()
    save(fig, 22)
    for number, keys in [
        (23, ("cross_m", "along_m", "drift_m")),
        (24, ("rmse_n", "rmse_e", "rmse_d", "clip_fraction")),
    ]:
        fig, axes = plt.subplots(1, len(keys), figsize=(10, 4))
        rr = [r for r in metrics_rows if r["mode"] == "closed"]
        for ax, key in zip(axes, keys, strict=True):
            values = [r[key] for r in rr if np.isfinite(r[key])]
            ax.hist(values)
            ax.set(title=key, ylabel="Flights")
        save(fig, number)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for col, kind in enumerate(("turn", "wait", "resume")):
        for channel, label in enumerate(("raw", "command", "actual", "height error")):
            ax = axes[int(channel == 3), col]
            events = responses[kind]
            ax.set_title(f"{kind}, n={len(events)}")
            ax.set_xlabel("s from change")
            ax.set_ylabel("m" if channel == 3 else "m/s")
            if events:
                values = np.array([e[channel] for e in events])
                q = np.array(
                    [
                        [quantile(values[:, i], p) for i in range(values.shape[1])]
                        for p in (0.1, 0.5, 0.9)
                    ]
                )
                t = np.arange(31) * 0.2
                ax.plot(t, q[1], label=label)
                ax.fill_between(t, q[0], q[2], alpha=0.15)
                ax.legend(fontsize=7)
    save(fig, 25)
    cases = []
    for pred in (
        lambda a, b: (
            a["outcome"] == b["outcome"] == "success"
            and (a["area"], a["count"], a["speed"]) == (1.0, 12, 16)
        ),
        lambda a, b: a["outcome"] == "success" and b["outcome"] != "success",
        lambda a, b: a["outcome"] != "success" and b["outcome"] == "success",
    ):
        candidates = [p for p in complete if pred(*p)]
        if candidates:
            cases.append(min(candidates, key=lambda p: p[0]["seed"]))
    for number in (26, 27):
        fig, axes = plt.subplots(
            1 if number == 26 else 4,
            max(1, len(cases)),
            squeeze=False,
            figsize=(max(5, len(cases) * 5), 4 if number == 26 else 10),
        )
        if not cases:
            axes[0, 0].text(0.1, 0.5, "No qualifying paired case")
        for col, pair in enumerate(cases):
            seed = pair[0]["seed"]
            with (
                np.load(source / f"{seed}-kinematic.npz") as ideal,
                np.load(source / f"{seed}-closed.npz") as actual,
            ):
                overlap = actual["time"] <= ideal["time"][-1]
                clock = actual["time"][overlap]
                separation = np.hypot(
                    actual["n"][overlap] - np.interp(clock, ideal["time"], ideal["n"]),
                    actual["e"][overlap] - np.interp(clock, ideal["time"], ideal["e"]),
                )
                diverged = np.flatnonzero(separation > 1.0)
                first_split = float(clock[diverged[0]]) if len(diverged) else None
            for r in pair:
                with np.load(source / f"{r['seed']}-{r['mode']}.npz") as data:
                    ax = axes[0, col]
                    label = r["mode"]
                    t = data["time"]
                    ax.set_title(f"seed {r['seed']}")
                    if number == 26:
                        if label == "closed":
                            marked = [("end", len(t) - 1, "black")]
                            if first_split is not None:
                                marked.append(
                                    ("split", int(np.searchsorted(t, first_split)), "tab:orange")
                                )
                            if np.isfinite(data["clearance"]).any():
                                marked.append(
                                    ("closest", int(np.nanargmin(data["clearance"])), "tab:purple")
                                )
                            for tag, index, color in marked:
                                frame = int(data["frame"][index])
                                grid = np.unpackbits(
                                    data["weather"][frame], count=int(np.prod(data["shape"]))
                                ).reshape(data["shape"])
                                if grid.min() != grid.max():
                                    ax.contour(
                                        grid,
                                        levels=[0.5],
                                        extent=(0, 80, 0, 80),
                                        colors=[color],
                                        linewidths=0.5,
                                        origin="lower",
                                    )
                                ax.scatter(
                                    data["e"][index] / 1852,
                                    data["n"][index] / 1852,
                                    color=color,
                                    s=12,
                                    label=f"{tag} {t[index]:.1f}s; weather {60 * frame}s",
                                )
                            ax.plot(
                                data["ref_e"] / 1852,
                                data["ref_n"] / 1852,
                                ":",
                                label="active reference",
                            )
                            ax.plot(
                                data["ship_e"] / 1852, data["ship_n"] / 1852, "--", label="ship"
                            )
                            ax.set_title(
                                f"seed {r['seed']}, weather frame {int(data['frame'][-1])}"
                            )
                        ax.plot(data["e"] / 1852, data["n"] / 1852, label=label)
                        ax.set(xlabel="East (nm)", ylabel="North (nm)")
                        ax.legend()
                    else:
                        for axis, values, unit in zip(
                            axes[:, col],
                            [
                                np.hypot(data["e"] - data["ship_e"], data["n"] - data["ship_n"])
                                / 1852,
                                data["clearance"],
                                np.hypot(data["vn"], data["ve"]),
                                data["action"],
                            ],
                            ["range (nm)", "clearance (nm)", "speed (m/s)", "action"],
                            strict=True,
                        ):
                            axis.plot(t, values, label=label)
                            axis.set(xlabel="t (s)", ylabel=unit)
                            axis.legend()
                        axes[2, col].plot(
                            t, np.hypot(data["cmd_n"], data["cmd_e"]), ":", label=f"{label} cmd"
                        )
                        axes[2, col].legend(fontsize=7)
                        for axis in axes[:, col]:
                            axis.axvline(t[-1], alpha=0.3, linestyle=":")
                            if first_split is not None:
                                axis.axvline(first_split, alpha=0.3, color="orange")
        save(fig, number)
    print(f"Report: {folder}; {len(complete)}/{len(manifest['cases'])} complete pairs", flush=True)
