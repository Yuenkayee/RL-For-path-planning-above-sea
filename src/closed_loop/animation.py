"""Render both recorded flights on one simulation clock, without rerunning the model."""

import json

import numpy as np
from PIL import Image, ImageDraw


def render_pair(folder, seed):
    modes = ("kinematic", "closed")
    colors = ("#1764a0", "#aa4025")
    tracks = []
    for mode in modes:
        stem = folder / f"{seed}-{mode}"
        with np.load(stem.with_suffix(".npz")) as record:
            columns = (
                "time",
                "e",
                "n",
                "ship_e",
                "ship_n",
                "weather",
                "shape",
                "frame",
                "map_size_nm",
            )
            track = {name: record[name] for name in columns}
        track["result"] = json.loads(stem.with_suffix(".json").read_text())["outcome"]
        tracks.append(track)

    ends = [track["time"][-1] for track in tracks]
    clock = np.unique(np.r_[np.linspace(0, max(ends), min(150, int(max(ends)) + 2)), ends])
    side = 320
    history = [[], []]
    cursors = [0, 0]
    frames = []
    for now in clock:
        canvas = Image.new("RGB", (2 * (side + 16), side + 60), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (8, 3),
            f"Seed {seed}   {now / 60:.1f} min   |   storm: gray   ship: green   North up / East right",
            fill="black",
        )
        for panel, (mode, color, track) in enumerate(zip(modes, colors, tracks, strict=True)):
            index = int(np.searchsorted(track["time"], now, side="right") - 1)
            size = track["map_size_nm"] * 1852
            left, top = 8 + panel * (side + 16), 43
            grid = np.unpackbits(
                track["weather"][int(track["frame"][index])], count=int(np.prod(track["shape"]))
            ).reshape(track["shape"])
            background = Image.fromarray(np.where(grid[::-1], 150, 245).astype("uint8"))
            canvas.paste(background.resize((side, side), Image.Resampling.NEAREST), (left, top))

            def pixels(east, north, left=left, top=top, size=size):
                return (
                    left + round(float(east / size[0]) * (side - 1)),
                    top + side - 1 - round(float(north / size[1]) * (side - 1)),
                )

            path = history[panel]
            for sample in range(cursors[panel], index + 1):
                point = pixels(track["e"][sample], track["n"][sample])
                if not path or point != path[-1]:
                    path.append(point)
            cursors[panel] = index + 1
            if len(path) > 1:
                draw.line(path, fill=color, width=2)
            for point, fill in (
                (pixels(track["ship_e"][index], track["ship_n"][index]), "green"),
                (path[-1], color),
            ):
                east, north = point
                draw.ellipse((east - 3, north - 3, east + 3, north + 3), fill=fill)
            status = track["result"] if now >= ends[panel] else "flying"
            draw.text(
                (left, 23), f"{mode}  {min(now, ends[panel]) / 60:.1f} min  {status}", fill=color
            )
        frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=32))
    target = folder / f"{seed}-paired.gif"
    temporary = target.with_suffix(".gif.tmp")
    frames[0].save(
        temporary, format="GIF", save_all=True, append_images=frames[1:], duration=130, loop=0
    )
    temporary.replace(target)
    return target
