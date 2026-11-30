"""Rebuild thesis figures/tables from per-flight records without loading a batch into RAM."""

import csv
import json
from collections import Counter, defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

MODES = ("kinematic", "closed")
MPS_TO_KNOTS = 3600 / 1852
OUTCOMES = ("success", "storm_collision", "out_of_bounds", "timeout", "ship_exit")
MODE_LABEL = {"kinematic": "运动学组", "closed": "闭环组"}
OUTCOME_LABEL = dict(zip(OUTCOMES, ("进场成功", "侵入雷暴区", "直升机越界", "仿真超时", "舰船驶出区域"), strict=True))
METRIC_LABEL = {
    "length_nm": "航程（海里）", "duration_min": "飞行时间（分钟）",
    "cross_m": "横向偏差绝对值的95%分位数（米）", "along_m": "沿航迹偏差绝对值的95%分位数（米）",
    "drift_m": "等待期间最大水平漂移（米）", "clip_fraction": "指令受限时间占比",
    **{f"rmse_{key}": f"{direction}速度均方根误差（米/秒）" for key, direction in zip("ned", ("北向", "东向", "地向"), strict=True)},
}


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


@matplotlib.rc_context({"font.family": ["sans-serif"], "font.sans-serif": ["PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Zen Hei", "Heiti SC", "DejaVu Sans"]})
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
        if "curriculum_stage" not in case:
            raise ValueError("Legacy parameter-sweep manifest: use its original reporting version")
        groups[case["curriculum_stage"], case["minimum_route_conflicts"]].append(case)
    for group, cases in groups.items():
        common = dict(zip(("curriculum_stage", "minimum_route_conflicts"), group, strict=True))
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
    lab = [f"完整动态雷暴\n最少航路冲突数：{required}" for stage, required in names]
    fig, ax = plt.subplots(figsize=(12, 4))
    for offset, mode in enumerate(MODES):
        rows = [row for row in terminations if row["mode"] == mode]
        ax.bar(
            idx + (offset - 0.5) * 0.4,
            [row["success"] / row["n"] if row["n"] else np.nan for row in rows],
            0.4,
            label=MODE_LABEL[mode],
        )
    ax.set_xticks(idx, lab)
    ax.set_ylabel("进场成功率")
    ax.legend()
    save(fig, 18)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axhline(0, color="gray")
    ax.scatter(idx, [100 * np.mean(d) if len(d) else np.nan for d in pairs])
    ax.set_xticks(idx, lab)
    ax.set_ylabel("成功率差：闭环组减运动学组（百分点）")
    if len(complete) == len(manifest["cases"]):
        rng = np.random.default_rng(43)
        boot = (
            sum(rng.choice(delta, (10000, len(delta))).sum(axis=1) for delta in pairs)
            * 100
            / len(complete)
        )
        lower, upper = np.quantile(boot, [0.025, 0.975])
        ax.set_title(f"总体配对成功率差：{np.concatenate(pairs).mean() * 100:.1f} 个百分点（分层自助法 95% 置信区间：{lower:.1f} 至 {upper:.1f} 个百分点）")
    else:
        ax.set_title("场景配对不完整，未估计总体成功率差")
    save(fig, 19)
    fig, ax = plt.subplots()
    selected = sorted(
        (r for r in terminations if r["curriculum_stage"] == "full_dynamic_weather"),
        key=lambda row: (row["minimum_route_conflicts"], MODES.index(row["mode"])),
    )
    bottom = np.zeros(len(selected))
    for key in OUTCOMES:
        height = [100 * r[key] / r["n"] if r["n"] else np.nan for r in selected]
        ax.bar(range(len(selected)), height, bottom=bottom, label=OUTCOME_LABEL[key])
        bottom += height
    labels = []
    for row in selected:
        minimum = row["minimum_route_conflicts"]
        constraint = "不强制冲突" if minimum == 0 else f"要求至少 {minimum} 处"
        labels.append(f"{MODE_LABEL[row['mode']]}\n{constraint}")
    ax.set_xticks(range(len(selected)), labels, fontsize=8)
    ax.set_xlabel("场景生成时的名义航路冲突约束")
    ax.legend(fontsize=7)
    ax.set_ylabel("各终止结果占比（%）")
    save(fig, 20)
    fig, axes = plt.subplots(1, 2)
    both = [(a, b) for a, b in complete if a["outcome"] == b["outcome"] == "success"]
    for ax, key in zip(axes, ("length_nm", "duration_min"), strict=True):
        ax.scatter(range(len(both)), [b[key] - a[key] for a, b in both], s=7)
        ax.axhline(0, color="gray")
        ax.set(title="闭环组减运动学组", ylabel=METRIC_LABEL[key].replace("（", "差（"), xlabel=f"两组均成功的场景序号（共 {len(both)} 对）")
    save(fig, 21)
    fig, ax = plt.subplots()
    for mode in MODES:
        rr = [r for r in metrics_rows if r["mode"] == mode]
        ax.scatter([r["edge_nm"] for r in rr], [r["clear_nm"] for r in rr], s=10, label=MODE_LABEL[mode])
    ax.set(xlabel="决策步末最小雷暴净距（海里）", ylabel="沿航迹采样的最小雷暴净距（海里）")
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
            ax.set(xlabel=METRIC_LABEL[key], ylabel="架次数")
            ax.xaxis.label.set_fontsize(9)
        save(fig, number)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for col, kind in enumerate(("turn", "wait", "resume")):
        for channel, label in enumerate(("原始速度指令", "受限后速度指令", "实际水平速度", "地向位置误差")):
            ax = axes[int(channel == 3), col]
            events = responses[kind]
            kind_label = {"turn": "转向", "wait": "进入等待", "resume": "恢复飞行"}[kind]
            ax.set_title(f"{kind_label}（{len(events)} 次）")
            ax.set_xlabel("动作切换后的时间（秒）")
            ax.set_ylabel("地向位置误差（米）" if channel == 3 else "水平速度（米/秒）")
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
    candidates = sorted(
        (pair for pair in complete if all(
            row["outcome"] == "success" and row["initial"]["route_conflict_regions"] == 2
            for row in pair
        )), key=lambda pair: pair[0]["seed"],
    )
    selected_cases = []
    headings, starts = set(), set()
    for pair in candidates:
        initial = pair[0]["initial"]
        heading = initial["frigate_heading_deg"] % 360
        start = tuple(initial["frigate_initial_nm"])
        if heading not in headings and start not in starts:
            selected_cases.append(pair)
            headings.add(heading)
            starts.add(start)
            if len(selected_cases) == 3:
                break
    for number in (26, 27):
        fig, axes = plt.subplots(
            1 if number == 26 else 4,
            max(1, len(selected_cases)),
            squeeze=False,
            figsize=(max(5, len(selected_cases) * 5), 7 if number == 26 else 10),
        )
        if not selected_cases:
            axes[0, 0].text(0.1, 0.5, "无符合条件的配对场景")
        for col, pair in enumerate(selected_cases):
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
                    label = MODE_LABEL[r["mode"]]
                    t = data["time"]
                    ax.set_title(f"场景种子：{r['seed']}")
                    if number == 26:
                        if r["mode"] == "closed":
                            width, height = data["map_size_nm"]
                            grid_spacing_nm = 10.0
                            mesh = [((east, 0), (east, height)) for east in np.r_[np.arange(0, width, grid_spacing_nm), width]]
                            mesh += [((0, north), (width, north)) for north in np.r_[np.arange(0, height, grid_spacing_nm), height]]
                            ax.add_collection(LineCollection(mesh, colors="#cecece", linewidths=0.32, zorder=0))
                            ax.set(xlim=(0, width), ylim=(0, height))
                            marked = [("共同起点", 0, "#00745d", "^", "-")]
                            if np.isfinite(data["clearance"]).any():
                                marked.append(
                                    ("闭环组距雷暴最近点", int(np.nanargmin(data["clearance"])), "#b74d00", "o", "--")
                                )
                            marked.append(("闭环组终点", len(t) - 1, "#862880", "s", ":"))
                            weather_handles = []
                            for tag, index, color, marker, style in marked:
                                frame = int(data["frame"][index])
                                grid = np.unpackbits(
                                    data["weather"][frame], count=int(np.prod(data["shape"]))
                                ).reshape(data["shape"])
                                if grid.min() != grid.max():
                                    ax.contour(
                                        grid,
                                        levels=[0.5],
                                        extent=(0, width, 0, height),
                                        colors=[color],
                                        linewidths=1.2, linestyles=style,
                                        origin="lower",
                                    )
                                    first = int(np.searchsorted(data["frame"], frame))
                                    minute = t[max(0, first - 1)] / 60
                                    weather_handles.append(Line2D([], [], color=color, linestyle=style,
                                                                 label=f"{minute:g} 分钟"))
                                ax.scatter(
                                    data["e"][index] / 1852,
                                    data["n"][index] / 1852,
                                    color=color,
                                    marker=marker, s=44, zorder=5, label=tag,
                                )
                            ax.legend(handles=weather_handles, title="雷暴区域边界（仿真时刻）", loc="upper center",
                                      bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8, title_fontsize=9, frameon=False)
                            ax.scatter(data['ship_e'][0]/1852, data['ship_n'][0]/1852, marker='D',
                                       color='#202020', s=40, zorder=5, label='舰船起点')
                            ax.plot(
                                data["ship_e"] / 1852, data["ship_n"] / 1852, "--", color='#202020', label="舰船航迹"
                            )
                            ax.set_title(f"场景种子：{seed}　舰船航向：{r['initial']['frigate_heading_deg']:g}°")
                        else:
                            ax.scatter(data['e'][-1]/1852, data['n'][-1]/1852, marker='o', facecolors='none',
                                       edgecolors='#005ca9', linewidths=1.6, s=100, zorder=6, label='运动学组终点')
                        ax.plot(data["e"] / 1852, data["n"] / 1852, label=label,
                                color='#005ca9' if r['mode']=='kinematic' else '#c22f24',
                                linestyle="-" if r["mode"] == "kinematic" else "-.")
                        ax.set(xlabel="东向位置（海里）", ylabel="北向位置（海里）")
                        ax.set_aspect("equal", adjustable="box")
                    else:
                        for axis, values, unit in zip(
                            axes[:, col],
                            [
                                np.hypot(data["e"] - data["ship_e"], data["n"] - data["ship_n"])
                                / 1852,
                                data["clearance"],
                                np.hypot(data["vn"], data["ve"]) * MPS_TO_KNOTS,
                                data["action"],
                            ],
                            ["机舰水平距离（海里）", "雷暴净距（海里）", "规划层等效水平地速（节）", "动作编号"],
                            strict=True,
                        ):
                            axis.plot(t, values, label=label)
                            axis.set(xlabel="仿真时间（秒）", ylabel=unit)
                            axis.legend()
                        axes[2, col].plot(
                            t, np.hypot(data["cmd_n"], data["cmd_e"]) * MPS_TO_KNOTS, ":", label=f"{label}速度指令"
                        )
                        axes[2, col].legend(fontsize=7)
                        for axis in axes[:, col]:
                            axis.axvline(t[-1], alpha=0.3, linestyle=":")
                            if first_split is not None:
                                axis.axvline(first_split, alpha=0.3, color="orange")
        if number == 26 and selected_cases:
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False)
            fig.suptitle("名义直飞航路存在两处雷暴冲突时，两组均成功进场的轨迹对比")
            fig.subplots_adjust(left=0.05, right=0.985, bottom=0.29, top=0.89, wspace=0.23)
            fig.savefig(folder / "fig4-26.png", dpi=140)
            plt.close(fig)
        else:
            save(fig, number)
    print(f"Report: {folder}; {len(complete)}/{len(manifest['cases'])} complete pairs", flush=True)
