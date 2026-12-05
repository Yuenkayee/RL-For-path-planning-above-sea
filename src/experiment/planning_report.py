"""按场景配对统计；原始逐步日志按需读取，不把天气栅格装入统计样本。"""

import csv
import json
from collections import Counter, defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages

from .planning_batch import FACTORS, METHODS, OUTCOMES, REFERENCE, folder_for


def chinese_font():
    from pathlib import Path

    for path in Path("/usr/share/fonts/opentype/noto").glob("NotoSansCJK-Regular.ttc"):
        font_manager.fontManager.addfont(path)
    names = {font.name for font in font_manager.fontManager.ttflist}
    for name in (
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Source Han Sans SC",
        "PingFang SC",
        "Heiti SC",
        "SimHei",
        "WenQuanYi Zen Hei",
    ):
        if name in names:
            plt.rcParams.update({"font.family": [name], "axes.unicode_minus": False})
            return name
    raise RuntimeError("未找到中文字体；请安装 fonts-noto-cjk 并刷新字体缓存。")


def csv_table(out, name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(values, rng):
    if not len(values):
        return (np.nan,) * 3
    values = np.asarray(values)
    means = rng.choice(values, size=(10000, len(values))).mean(axis=1)
    return (float(values.mean()), *np.quantile(means, [0.025, 0.975]))


def finite_percentile(values, level):
    return np.percentile(values, level) if len(values) else np.nan


def report(folder, manifest):
    chinese_font()
    out = folder / "报告"
    out.mkdir(exist_ok=True)
    trial = manifest["模式"] == "试运行"
    note = "试运行（不作正式估计）" if trial else "正式测试"
    rows = defaultdict(dict)
    counts, weather, timings = defaultdict(list), {}, defaultdict(list)
    duplicates = Counter()
    for condition, seed in manifest["场景"]:
        counts[condition].append(seed)
        base = folder_for(folder, condition, seed)
        duplicates[condition] += len(
            set(path.name for path in base.glob("*.npz"))
            - {"共同天气.npz", *(method + ".npz" for method in METHODS)}
        )
        for method in METHODS:
            path = base / f"{method}.npz"
            if not path.exists():
                continue
            with np.load(path) as archive:
                row = json.loads(archive["摘要"].item())
                trace = archive["逐步记录"]
            if (
                (row["工况"], row["种子"], row["算法"]) != (condition, seed, method)
                or row["步数"] != len(trace)
                or not len(trace)
            ):
                raise ValueError(f"记录身份或长度不符：{path}")
            if row["结局"] not in OUTCOMES and not (trial and row["结局"] == "试运行截断"):
                raise ValueError(f"无法识别终止原因：{path}")
            rows[condition, method][seed] = row
            if (condition, seed) not in weather:
                with np.load(base / "共同天气.npz") as archive:
                    weather[condition, seed] = (
                        float(archive["活动单体数"][:-1].mean()),
                        row["名义冲突段数"],
                        row["直升机初态"],
                        row["舰船初态"],
                    )
            if weather[condition, seed][1:] != (
                row["名义冲突段数"],
                row["直升机初态"],
                row["舰船初态"],
            ):
                raise ValueError(f"初态复核不通过：{path}")
            for flag in (False, True):
                timings[method, flag].append(trace["决策纳秒"][trace["重规划"] == flag])
    conditions = list(counts)
    integrity, outcomes, efficiency, contrasts, candidates = [], [], [], {}, []
    rates, gaps, fractions = {}, {}, {}
    rng = np.random.default_rng(4211)
    for condition, seeds in counts.items():
        area, cap, speed = FACTORS[condition - 1]
        sets = [set(rows[condition, method]) for method in METHODS]
        common = set.intersection(*sets)
        integrity.append(
            {
                "工况": condition,
                "面积倍率": area,
                "活动数上限": cap,
                "平移速度（节）": speed,
                "计划种子数": len(seeds),
                **{m: len(s) for m, s in zip(METHODS, sets, strict=True)},
                "五方齐全": len(common),
                "缺失记录数": 5 * len(seeds) - sum(map(len, sets)),
                "额外存档数": duplicates[condition],
                "复核状态": "需核查"
                if duplicates[condition] or len(common) != len(seeds)
                else "通过",
            }
        )
        for method in METHODS:
            group = rows[condition, method]
            ends = Counter(r["结局"] for r in group.values())
            valid = [r["最小间隙"] for r in group.values() if r["最小间隙"] is not None]
            gaps[condition, method] = valid
            full = len(group) == len(seeds) and not ends["试运行截断"]
            parts = [ends[k] / len(seeds) if full else np.nan for k in OUTCOMES]
            rates[condition, method] = parts[0]
            fractions[condition, method] = parts
            outcomes.append(
                {
                    "工况": condition,
                    "算法": method,
                    "计划回合": len(seeds),
                    "已有记录": len(group),
                    "缺失": len(seeds) - len(group),
                    "试运行截断": ends["试运行截断"],
                    **{k: ends[k] for k in OUTCOMES},
                    **{
                        k + "率（%）": 100 * v if full else ""
                        for k, v in zip(OUTCOMES, parts, strict=True)
                    },
                    "有效间隙数": len(valid),
                    "无可测边界数": len(group) - len(valid),
                    "最小间隙第5百分位（海里）": finite_percentile(valid, 5) if valid else "",
                }
            )
        for other in METHODS[1:]:
            left, right = rows[condition, "PPO"], rows[condition, other]
            paired = sorted(left.keys() & right.keys())
            paired = [
                s for s in paired if left[s]["结局"] in OUTCOMES and right[s]["结局"] in OUTCOMES
            ]
            diff = [
                int(left[s]["结局"] == OUTCOMES[0]) - int(right[s]["结局"] == OUTCOMES[0])
                for s in paired
            ]
            both = [s for s in paired if left[s]["结局"] == right[s]["结局"] == OUTCOMES[0]]
            contrasts[condition, other, "成功率"] = (
                interval(np.multiply(diff, 100), rng)
                if len(paired) == len(seeds)
                else (np.nan,) * 3
            )
            record = {
                "工况": condition,
                "对照算法": other,
                "有效配对数": len(paired),
                "共同成功数": len(both),
            }
            for title, val in zip(
                ("均值", "区间下限", "区间上限"), contrasts[condition, other, "成功率"], strict=True
            ):
                record[f"会合率差{title}（百分点）"] = val if np.isfinite(val) else ""
            for metric, unit in (("航程", "海里"), ("用时", "分钟"), ("等待", "分钟")):
                estimates = interval([left[s][metric] - right[s][metric] for s in both], rng)
                contrasts[condition, other, metric] = estimates
                for title, val in zip(("均值", "区间下限", "区间上限"), estimates, strict=True):
                    record[f"{metric}差{title}（{unit}）"] = val if np.isfinite(val) else ""
            efficiency.append(record)
            for direction, sign in (("仅PPO成功", 1), ("仅对照成功", -1)):
                eligible = [s for s, delta in zip(paired, diff, strict=True) if delta == sign]
                candidates.append(
                    {
                        "工况": condition,
                        "对照算法": other,
                        "方向": direction,
                        "候选数": len(eligible),
                        "候选种子": "、".join(map(str, eligible)),
                        "回放种子": min(eligible) if eligible else "",
                    }
                )
    for name, data in (
        ("表4-4.csv", integrity),
        ("表4-5.csv", outcomes),
        ("表4-6.csv", efficiency),
        ("分歧回放索引.csv", candidates),
    ):
        csv_table(out, name, data)

    def save(fig, number, title):
        fig.suptitle(f"{note}：{title}")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"图4-{number}.png", dpi=150)
        plt.close(fig)

    fig = plt.figure(figsize=(max(8, 0.78 * len(conditions)), 7))
    layout = fig.add_gridspec(5, 2, width_ratios=(45, 1))
    axes = [fig.add_subplot(layout[index, 0]) for index in range(5)]
    for ax, method in zip(axes, METHODS, strict=True):
        values = [rates[c, method] for c in conditions]
        heatmap = ax.imshow([values], aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
        for col, (condition, val) in enumerate(zip(conditions, values, strict=True)):
            label = (
                ("未完成" if trial else "缺测")
                if not np.isfinite(val)
                else f"{round(val * len(counts[condition]))}/{len(counts[condition])}"
            )
            ax.text(
                col,
                0,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if val > 0.65 else "black",
            )
        ax.set(
            yticks=[0],
            yticklabels=[method],
            xticks=range(len(conditions)),
            xticklabels=[f"{c:02d}" + ("＊" if c == REFERENCE else "") for c in conditions],
        )
    axes[-1].set_xlabel("工况编号（＊为参照；格内为成功数／回合数，色标范围为0至1）")
    fig.colorbar(heatmap, cax=fig.add_subplot(layout[:, 1]), label="安全会合率")
    save(fig, 6, "各工况安全会合率")

    def differences(number, metrics, units):
        fig, axes = plt.subplots(
            len(metrics),
            4,
            squeeze=False,
            figsize=(15, max(4, 0.30 * len(conditions)) * len(metrics)),
        )
        for col, other in enumerate(METHODS[1:]):
            for ax, metric, unit in zip(axes[:, col], metrics, units, strict=True):
                ax.axvline(0, color="0.65", lw=1)
                labels = []
                for index, c in enumerate(conditions):
                    mean, low, high = contrasts[c, other, metric]
                    row = next(r for r in efficiency if r["工况"] == c and r["对照算法"] == other)
                    count = row["有效配对数" if number == 7 else "共同成功数"]
                    labels.append(f"{c:02d}（{count}）")
                    if np.isfinite(mean):
                        ax.hlines(index, low, high)
                        ax.plot(mean, index, "o", ms=3)
                    else:
                        ax.text(
                            0.5,
                            index,
                            "不可估计",
                            ha="center",
                            transform=ax.get_yaxis_transform(),
                            fontsize=7,
                        )
                ax.set(
                    yticks=range(len(labels)),
                    yticklabels=labels,
                    xlabel=f"{metric}差（{unit}）",
                    title=f"PPO 减 {other}",
                )
                ax.invert_yaxis()
        save(fig, number, "按种子配对的均值差及95%区间；纵轴为工况（配对数）")

    differences(7, ["成功率"], ["百分点"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for dim, (ax, label) in enumerate(
        zip(axes, ("面积倍率", "活动单体数上限", "名义平移速度（节）"), strict=True)
    ):
        reference = FACTORS[REFERENCE - 1]
        subset = [
            c
            for c in conditions
            if all(v == reference[k] for k, v in enumerate(FACTORS[c - 1]) if k != dim)
        ]
        for method in METHODS:
            ax.plot(
                [FACTORS[c - 1][dim] for c in subset],
                [rates[c, method] for c in subset],
                marker="o",
                label=method,
            )
        ax.set(xlabel=label, ylabel="安全会合率", ylim=(-0.03, 1.03))
        ax.legend(fontsize=8)
    save(fig, 8, "参照工况附近的单因素比较")
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    for dim, (ax, label) in enumerate(
        zip(axes, ("时间平均活动单体数", "名义直飞航路冲突段数"), strict=True)
    ):
        ax.boxplot(
            [[weather[c, s][dim] for s in counts[c] if (c, s) in weather] for c in conditions]
        )
        ax.set(
            xticks=range(1, len(conditions) + 1),
            xticklabels=conditions,
            xlabel="工况编号",
            ylabel=label,
        )
    save(fig, 9, "统一120分钟天气记录的场景分布")
    fig, axes = plt.subplots(
        (len(conditions) + 2) // 3,
        3,
        squeeze=False,
        figsize=(14, 2.8 * ((len(conditions) + 2) // 3)),
    )
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, c in zip(axes.flat, conditions, strict=False):
        ax.set_visible(True)
        bottom = np.zeros(5)
        for index, end in enumerate(OUTCOMES):
            height = np.array([fractions[c, m][index] for m in METHODS]) * 100
            ax.bar(METHODS, height, bottom=bottom, label=end)
            bottom += height
        ax.set(title=f"工况{c:02d}", ylabel="比例（%）", ylim=(0, 100))
    axes.flat[0].legend(fontsize=7, ncol=2)
    save(fig, 10, "全部测试回合的终止原因")
    fig, axes = plt.subplots(5, 1, figsize=(14, 12))
    for ax, m in zip(axes, METHODS, strict=True):
        samples = [gaps[c, m] for c in conditions]
        ax.boxplot(samples)
        ax.plot(
            range(1, len(samples) + 1),
            [finite_percentile(v, 5) for v in samples],
            "r.",
            label="第5百分位",
        )
        ax.set(
            xticks=range(1, len(samples) + 1),
            xticklabels=conditions,
            ylabel="间隙（海里）",
            title=m,
        )
        ax.legend()
    axes[-1].set_xlabel("工况编号（无可测边界的回合数见表4-5）")
    save(fig, 11, "步末最小雷暴间隙")
    differences(12, ["航程", "用时", "等待"], ["海里", "分钟", "分钟"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    timing_rows = []
    for ax, category in zip(axes, ("全部", "重规划", "其余"), strict=True):
        for index, m in enumerate(METHODS):
            values = [
                a
                for flag in (False, True)
                if category == "全部" or flag == (category == "重规划")
                for a in timings[m, flag]
            ]
            times = np.concatenate(values) / 1e6 if values else []
            timing_rows.append(
                {
                    "算法": m,
                    "决策步分类": category,
                    "步数": len(times),
                    "中位数（毫秒）": finite_percentile(times, 50) if len(times) else "",
                    "第95百分位（毫秒）": finite_percentile(times, 95) if len(times) else "",
                }
            )
            for offset, level, color in ((-0.18, 50, "#2878aa"), (0.18, 95, "#c75822")):
                ax.bar(
                    index + offset,
                    finite_percentile(times, level),
                    0.35,
                    color=color,
                    label=f"第{level}百分位" if index == 0 else None,
                )
            ax.text(
                index,
                -0.12,
                str(len(times)) if len(times) else "无样本",
                ha="center",
                transform=ax.get_xaxis_transform(),
                fontsize=8,
            )
        ax.set(
            xticks=range(5),
            xticklabels=METHODS,
            title=category + "决策步",
            ylabel="墙钟时间（毫秒）",
        )
        ax.legend()
    save(fig, 13, f"逐步决策耗时（横轴下方为步数）；{manifest['处理器']}，{manifest['进程数']}进程")
    csv_table(out, "决策耗时明细.csv", timing_rows)
    case_figures(folder, out, candidates, note)


def case_figures(folder, out, candidates, note):
    eligible = sorted((r for r in candidates if r["候选数"]), key=lambda r: r["工况"] != REFERENCE)
    with (
        PdfPages(out / "图4-14全部回放.pdf") as spatial,
        PdfPages(out / "图4-15全部回放.pdf") as temporal,
    ):
        for index, case in enumerate(eligible or [None]):
            fig, ax = plt.subplots(figsize=(7, 6))
            timeline, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
            if case is None:
                for axis in (ax, *axes):
                    axis.text(
                        0.5, 0.5, "未观察到可回放的配对分歧", ha="center", transform=axis.transAxes
                    )
                title = note
            else:
                seed, condition, other = case["回放种子"], case["工况"], case["对照算法"]
                base = folder_for(folder, condition, seed)
                paths = []
                for method in ("PPO", other):
                    with np.load(base / f"{method}.npz") as data:
                        paths.append((json.loads(data["摘要"].item()), data["逐步记录"]))
                left, right = (trace for _, trace in paths)
                common = min(len(left), len(right))
                split = np.flatnonzero(
                    np.hypot(
                        left["直升机东"][:common] - right["直升机东"][:common],
                        left["直升机北"][:common] - right["直升机北"][:common],
                    )
                    > 1e-5
                )
                moment = int(split[0]) if len(split) else common - 1
                frame = left["天气帧"][moment]
                with np.load(base / "共同天气.npz") as data:
                    width, height = data["地图海里"]
                    shape = data["网格形状"]
                    grid = np.unpackbits(
                        data["天气占据"][frame], count=int(np.prod(shape))
                    ).reshape(shape)
                if grid.min() != grid.max():
                    ax.contour(
                        grid,
                        levels=[0.5],
                        colors="tab:purple",
                        origin="lower",
                        extent=(0, width, 0, height),
                    )
                longrow, longest = max(paths, key=lambda pair: len(pair[1]))
                ax.plot(
                    np.r_[longrow["舰船初态"][0], longest["舰船东"]],
                    np.r_[longrow["舰船初态"][1], longest["舰船北"]],
                    "k--",
                    label="舰船",
                )
                for (row, trace), color in zip(paths, ("tab:blue", "tab:orange"), strict=True):
                    label = row["算法"]
                    time = trace["仿真秒"] / 60
                    ax.plot(
                        np.r_[row["直升机初态"][0], trace["直升机东"]],
                        np.r_[row["直升机初态"][1], trace["直升机北"]],
                        color=color,
                        label=label,
                    )
                    ax.scatter(
                        trace["直升机东"][-1],
                        trace["直升机北"][-1],
                        color=color,
                        label=f"{label}：{row['结局']}",
                    )
                    if len(split):
                        ax.scatter(
                            trace["直升机东"][moment],
                            trace["直升机北"][moment],
                            marker="x",
                            color=color,
                        )
                    for axis, val in zip(
                        axes,
                        [
                            np.hypot(
                                trace["舰船东"] - trace["直升机东"],
                                trace["舰船北"] - trace["直升机北"],
                            ),
                            trace["步末间隙"],
                            trace["动作"],
                        ],
                        strict=True,
                    ):
                        axis.plot(
                            time,
                            val,
                            color=color,
                            label=label,
                            drawstyle="steps-pre" if axis is axes[-1] else "default",
                        )
                        blocked = np.flatnonzero((trace["决策前掩码"] & 62) != 62)
                        if len(blocked):
                            axis.axvline(time[blocked[0]] - 0.1, color=color, ls=":", alpha=0.8)
                        axis.axvline(time[-1], color=color, ls="--")
                title = f"{note}：工况{condition:02d}，种子{seed}，{case['方向']}"
                ax.set(
                    xlim=(0, width),
                    ylim=(0, height),
                    aspect="equal",
                    xlabel="东向位置（海里）",
                    ylabel="北向位置（海里）",
                    title=f"{'首次空间分离' if len(split) else '共同记录末时刻'}：{left['仿真秒'][moment]}秒；紫线：第{frame}分钟雷暴边界",
                )
                ax.legend()
                for axis, label in zip(
                    axes, ("机舰距离（海里）", "雷暴间隙（海里）", "动作编号"), strict=True
                ):
                    axis.set_ylabel(label)
                    axis.legend()
                axes[-1].set_xlabel("仿真时间（分钟）；点线为首次飞行动作受限，虚线为终止")
            for figure, number, pdf in ((fig, 14, spatial), (timeline, 15, temporal)):
                figure.suptitle(title)
                figure.tight_layout()
                pdf.savefig(figure)
                if index == 0:
                    figure.savefig(out / f"图4-{number}.png", dpi=150)
                plt.close(figure)
