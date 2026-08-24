"""Survey runs: run one study per process; see README for inputs."""

from pathlib import Path

out = Path(__file__).resolve().parent


def contact_sheet(name, frames, columns):
    import cv2
    import numpy as np

    if not frames or len(frames) % columns:
        raise ValueError(f"{name} needs complete rows of {columns} frames")
    image = np.vstack(
        [np.hstack(frames[i : i + columns]) for i in range(0, len(frames), columns)]
    )
    path = out / f"{name}.jpg"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def road_crops(name, times, region, columns, label, scale, thickness):
    import cv2

    capture = cv2.VideoCapture("artifacts/originals/Multi_Road_Merged.MP4")
    x, y, right, bottom = region
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        for second in times:
            capture.set(cv2.CAP_PROP_POS_FRAMES, round(second * fps))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Missing Multi Road frame at {second}s")
            crop = frame[y:bottom, x:right].copy()
            cv2.putText(crop, str(second), label, 0, scale, (0, 255, 255), thickness)
            frames.append(crop)
    finally:
        capture.release()
    contact_sheet(name, frames, columns)


def run_arms():
    import numpy as np, cv2

    lines = [
        ((26, 628), (485, 424)),
        ((90, 703), (566, 474)),
        ((88, 671), (556, 461)),
        ((749, 273), (1188, 4)),
        ((814, 302), (1260, 34)),
        ((844, 315), (1275, 59)),
        ((255, 12), (500, 345)),
        ((220, 29), (470, 354)),
        ((1032, 701), (736, 425)),
        ((1100, 692), (765, 409)),
    ]
    maps = []
    for p, q in lines:
        d = np.subtract(q, p)
        v = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        maps.append(np.linspace(p, q, 230)[None] + np.arange(-6, 7)[:, None, None] * v)
    xy = np.float32(np.hstack(maps))
    a = []
    for path in sorted((out / "I").glob("*.jpg"), key=lambda p: int(p.stem)):
        a.append(
            cv2.remap(cv2.imread(str(path)), xy, None, cv2.INTER_LINEAR).mean(axis=0)
        )
    for key, z in zip(
        ["road", "side"], [np.uint8(a)[:, :1380].copy(), np.uint8(a)[:, 1380:].copy()]
    ):
        for i in range(0, len(a), 40):
            cv2.putText(
                z, str(round(i * 0.5005)), (0, i + 12), 0, 0.4, (0, 255, 255), 1
            )
        for j in range(230, z.shape[1], 230):
            z[:, j] = 0
        cv2.imwrite(str(out / (key + ".jpg")), z)


def run_detail():
    import cv2, sys

    key, area, start, step, n = sys.argv[1:]
    areas = {
        "far": (50, 177, 750, 240),
        "bend": (650, 170, 970, 312),
        "main": (400, 270, 800, 720),
        "NW": (710, 0, 1280, 370),
        "SE": (0, 295, 620, 720),
        "cross": (320, 150, 920, 600),
    }
    x, y, r, b = areas[area]
    a = []
    for i in range(int(n)):
        t = float(start) + float(step) * i
        im = cv2.imread(str(out / key / f"{round(t * 2) * 15}.jpg"))[y:b, x:r].copy()
        cv2.putText(im, str(t), (1, 17), 0, 0.48, (0, 255, 255), 1, 16)
        a.append(im)
    cols = 1 if area == "far" else 3
    contact_sheet("detail", a, cols)


def run_fine():
    times = (
        0,
        3,
        6,
        9,
        42,
        58,
        68,
        78,
        143,
        148,
        153,
        158,
        190,
        195,
        200,
        205,
        222,
        225,
        228,
        231,
        288,
        292,
        298,
        304,
    )
    road_crops("fine", times, (2660, 510, 2840, 678), 4, (1, 16), 0.45, 1)


def run_reel():
    import numpy as np, cv2, subprocess, json

    cv2.setNumThreads(2)
    shots = json.loads((out / "shots.json").read_text())
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x800",
        "-r",
        "15",
        "-i",
        "-",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "survey.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for key, start, duration, x, y, w, title in shots:
            name = "Intersection" if key == "I" else "Multi_Road"
            c = cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
            fps = c.get(5)
            c.set(1, round(start * fps))
            for i in range(15 * duration):
                ok, a = c.read()
                assert ok
                t = (c.get(1) - 1) / fps
                c.grab()
                b = np.full((800, 1280, 3), 20, np.uint8)
                b[80:] = cv2.resize(
                    a[3 * y : 3 * y + round(w * 27 / 16), 3 * x : 3 * (x + w)],
                    (1280, 720),
                )
                cv2.putText(b, title, (24, 32), 0, 0.78, (240, 245, 245), 2, 16)
                cv2.putText(
                    b,
                    f"{name}   /   source {int(t // 60):02}:{t % 60:04.1f}   /   raw crop",
                    (24, 64),
                    0,
                    0.61,
                    (160, 230, 210),
                    1,
                    16,
                )
                proc.stdin.write(b.tobytes())
            c.release()
        proc.stdin.close()
        assert proc.wait() == 0


def run_strips():
    import numpy as np, cv2, sys

    key = sys.argv[1]

    def sample(im, line):
        a, b = np.array(line)
        d = b - a
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        xy = np.linspace(a, b, 300)[None] + np.arange(-3, 4)[:, None, None] * n
        return cv2.remap(im, xy.astype("float32"), None, cv2.INTER_LINEAR).mean(0)

    lines = {
        "M": [
            ((533, 710), (685, 342)),
            ((591, 710), (709, 342)),
            ((20, 220), (558, 201)),
            ((40, 230), (558, 209)),
            ((911, 221), (930, 177)),
        ],
        "I": [
            ((0, 638), (493, 425)),
            ((78, 706), (562, 495)),
            ((780, 267), (1179, 0)),
            ((871, 306), (1279, 46)),
            ((340, 75), (538, 330)),
        ],
    }
    rows = []
    for f in sorted((out / key).glob("*.jpg"), key=lambda p: int(p.stem)):
        im = cv2.imread(str(f))
        rows.append(np.vstack([sample(im, l) for l in lines[key]]))
    img = np.uint8(rows)
    for i in range(0, len(rows), 40):
        cv2.putText(img, str(round(i * 0.5005)), (0, i + 12), 0, 0.4, (0, 255, 255), 1)
    for j in range(300, 1500, 300):
        img[:, j] = 0
    cv2.imwrite(str(out / (key + "strip.jpg")), img)


def run_survey():
    import cv2, numpy as np

    cv2.setNumThreads(2)
    for key, name in [("M", "Multi_Road"), ("I", "Intersection")]:
        c = cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
        fps = c.get(5)
        n = int(c.get(7))
        (out / key).mkdir(exist_ok=True)
        sheet = []
        total = np.zeros((225, 400, 3), np.float32)
        count = 0
        for i in range(n):
            ok, a = c.read()
            if not ok:
                raise EOFError(i)
            if i % 15 == 0 or i == n - 1:
                cv2.imwrite(
                    str(out / key / f"{i}.jpg"),
                    cv2.resize(a, (1280, 720), interpolation=cv2.INTER_AREA),
                )
            total += cv2.resize(a, (400, 225))
            count += 1
            if (i + 1) % 150 == 0 or i == n - 1:
                b = np.uint8(total / count)
                cv2.putText(
                    b,
                    str(round((i - count + 1) / fps)),
                    (3, 18),
                    0,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                sheet.append(b)
                count = 0
                total.fill(0)
                if len(sheet) == 16 or i == n - 1:
                    sheet.extend([np.zeros_like(b)] * (16 - len(sheet)))
                    cv2.imwrite(
                        str(out / f"{key}{i // 2400}.jpg"),
                        np.vstack(
                            [np.hstack(sheet[j : j + 4]) for j in range(0, 16, 4)]
                        ),
                    )
                    print(key, i, flush=True)
                    sheet = []
        print(key, n, fps, c.read()[0], flush=True)
        c.release()


def run_tiles():
    import cv2, sys

    start, step, n = map(int, sys.argv[1:4])
    x, y, w = map(int, sys.argv[4:])
    z = []
    for t in range(start, start + step * n, step):
        a = cv2.imread(str(out / "I" / f"{t * 30}.jpg"))
        b = cv2.resize(
            a[y : y + round(w * 0.6), x : x + w],
            (320, 192),
            interpolation=cv2.INTER_AREA,
        )
        cv2.putText(b, str(t), (5, 16), 0, 0.5, (0, 255, 255), 1)
        z.append(b)
    contact_sheet("tiles", z, 4)


def run_timelapse():
    import cv2, numpy as np, subprocess

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x772",
        "-r",
        "10",
        "-i",
        "-",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "complete-5x.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for key, name, count in [
            ("M", "Multi_Road", 9140),
            ("I", "Intersection", 11971),
        ]:
            files = sorted((out / key).glob("*.jpg"), key=lambda p: int(p.stem))
            assert [int(p.stem) for p in files] == sorted(
                set(range(0, count, 15)) | {count - 1}
            )
            for p in files:
                t = int(p.stem) * 1001 / 30000
                b = np.zeros((772, 1280, 3), np.uint8)
                b[52:] = cv2.imread(str(p))
                cv2.putText(
                    b,
                    f"{name}   /   {int(t // 60):02}:{t % 60:04.1f}     |     5x survey     |     frame {p.stem}",
                    (20, 35),
                    0,
                    0.8,
                    (255, 255, 255),
                    2,
                    16,
                )
                proc.stdin.write(b.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0


def run_zoom():
    times = (0, 30, 85, 108, 142, 160, 185, 220, 300)
    road_crops("zoom", times, (2480, 435, 2980, 735), 3, (12, 26), 0.7, 2)


if __name__ == "__main__":
    import argparse
    import sys

    studies = {
        "arms": run_arms,
        "detail": run_detail,
        "fine": run_fine,
        "reel": run_reel,
        "strips": run_strips,
        "survey": run_survey,
        "tiles": run_tiles,
        "timelapse": run_timelapse,
        "zoom": run_zoom,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    choice = parser.parse_args(sys.argv[1:2]).study
    del sys.argv[1]
    studies[choice]()
