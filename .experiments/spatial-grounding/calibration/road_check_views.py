"""Frozen visual checks. No detector output, movement or queue labels drawn here."""
from road_strips import np, cv2, out, stabilization, strip_matrix, T, capfile, cal


def patches():
    camera = cv2.VideoCapture(str(capfile))
    mats = stabilization()
    road_to_strip, _, height = strip_matrix(16)
    frames = [cal['reference_frame'] + n * 6 for n in (14, 69, 132)]
    try:
        for frame in frames:
            crop = []
            camera.set(1, frame-36)
            for index in range(frame-36, frame+31):
                if index not in (frame-36, frame, frame+30):
                    if not camera.grab():
                        raise IOError(index)
                    continue
                ok, image = camera.read()
                if not ok:
                    raise IOError(index)
                topdown = cv2.warpPerspective(image, road_to_strip @ T @ mats[index], (1536, height))
                crop.append(topdown[:256, :])
            sheet = np.vstack(crop)
            for i, stamp in enumerate([frame-36, frame, frame+30]):
                y = i * 256
                for x in range(0, 1536, 50):
                    cv2.line(sheet, (x, y+230), (x, y+239), (25, 25, 25), 1)
                    if x % 100 == 0:
                        cv2.putText(sheet, str(x), (x-11, y+252), 0, .45, (0, 0, 0), 1, 16)
                cv2.putText(sheet, str(stamp), (15, y+40), 0, .72, (255, 255, 255), 2, 16)
            if not cv2.imwrite(str(out / f'check-{frame}.jpg'), sheet):
                raise IOError(frame)
    finally:
        camera.release()


if __name__ == '__main__':
    cv2.setNumThreads(3)
    patches()
