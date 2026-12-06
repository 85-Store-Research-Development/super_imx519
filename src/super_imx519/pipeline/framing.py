"""服（とハンガー・フック）を見つけ、商品画像の構図（縦 2:3）で切り出す範囲を決める。

構図は 85-store の商品画像に合わせる: 壁のフックが上の端に少し掛かり、服はフックの真下で左右の
中央。枠は壁面座標（mm）で決まった四角で、ふだんは服の大きさでは変えない。どの商品も同じ位置から
同じ画角で撮ったように揃い、小さい服は小さく、大きい服は大きく写る。服が枠からはみ出すとき
（ロングコートなど）だけ、フックの位置の割合を保ったまま、収まるところまで引く。

服の見つけ方: 壁を Lab の滑らかな面（2 次曲面）で当てはめ、そこからの差で前景を決める。
服が壁に落とす影は「少し暗く、色はほぼ同じ」なので、次のどれかに当たるものだけを前景にする。
- 色が違う（Δa*b* が大きい）: 色のある服
- 壁より明るい: 白い服、金属のフックの光ったところ
- 壁よりはっきり暗い（影より暗い）: 黒・紺の服

「壁より明るいだけ」の所は、服とは限らない: 壁に当たった日差しや、写真の端に写り込んだ隣の白い壁も
そうなる（2026-12-06、端の白い帯を服と取り違えてフック探しが落ち、日差しとつながったベストは
枠からはみ出すとみなして引きすぎた）。フックの位置（anchor。較正値）が分かっていれば、服は
その下に掛かっているので、次の 2 つで見分ける。
- 明るいだけの塊で、写っている範囲の端に届き、フックの下（hang_zone）に掛かっていないものは捨てる
- 服は「一番大きい塊」ではなく、フックの下に掛かっている塊のうち一番大きいもの
"""

from dataclasses import dataclass

import cv2
import numpy as np

CHROMA_DE = 10.0  # 色の差（Δa*b*）がこれより大きければ前景
BRIGHTER_L = 8.0  # 壁よりこれだけ明るければ前景（ΔL*）
DARKER_L = 25.0  # 壁よりこれだけ暗ければ前景（影はこれより明るい）
FIT_STEP = 8  # 壁の面を当てはめるときの間引き
# フックの下で、服が必ず通る範囲（フックの上端から下へ・左右へ）。ハンガーの首と服の襟が入る
HANG_DOWN_MM = 600.0
HANG_HALF_MM = 100.0


@dataclass
class Layout:
    # 既存の商品画像（2026-10-18 にユーザーが示したもの）の引き具合に合わせた。ハンガーの首の輪の
    # 大きさで縮尺を、輪の上端と壁のフックの見え方で上の端を測った
    width_mm: float = 980.0  # 切り出す幅（実寸）。どの商品も同じ
    aspect: float = 3 / 2  # 高さ / 幅
    hook_cut_mm: float = 78.0  # フックの上端から、上の端までを下げる量（フックが端に掛かる）
    margin: float = 0.03  # はみ出して引くとき、服の裾の下と左右に空ける割合（高さ・幅に対して）
    side: int = 2048  # 書き出す長辺の上限


def _design(x: np.ndarray, y: np.ndarray, w: int, h: int) -> np.ndarray:
    u, v = x / w - 0.5, y / h - 0.5
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)


def hang_zone(shape: tuple, anchor: tuple[float, float], mm_per_px: float) -> np.ndarray:
    """フック（anchor = x, y。画素）の下で、服が必ず通る範囲。"""
    h, w = shape[:2]
    px = 1 / mm_per_px
    x0, x1 = int(max(anchor[0] - HANG_HALF_MM * px, 0)), int(min(anchor[0] + HANG_HALF_MM * px, w))
    y0, y1 = int(max(anchor[1], 0)), int(min(anchor[1] + HANG_DOWN_MM * px, h))
    zone = np.zeros((h, w), bool)
    zone[y0:y1, x0:x1] = True
    return zone


def drop_stray_light(bright: np.ndarray, valid: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """明るいだけの塊のうち、写っている範囲の端に届き、フックの下に掛かっていないものを除く。"""
    # 写っている範囲の縁。画像の端も縁にする（OpenCV の既定では、端の外を「写っている」とみなす）
    inner = cv2.erode(
        valid.astype(np.uint8),
        np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    border = valid & (inner == 0)
    n, labels = cv2.connectedComponents(bright.astype(np.uint8))
    stray = np.setdiff1d(np.unique(labels[border]), np.unique(labels[zone]))
    return bright & ~np.isin(labels, stray[stray > 0])


def foreground_mask(
    bgr: np.ndarray,
    valid: np.ndarray,
    exclude: np.ndarray | None = None,
    zone: np.ndarray | None = None,
) -> np.ndarray:
    """壁ではない画素（服・ハンガー・フック・影）。exclude（マーカーやカード）は前景にしない。

    zone（hang_zone）を渡すと、日差しや端の写り込み（明るいだけで、端に届く塊）を前景にしない。
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(np.clip(bgr / 255, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    usable = valid if exclude is None else valid & ~exclude
    ys, xs = np.mgrid[0:h:FIT_STEP, 0:w:FIT_STEP]
    keep = usable[ys, xs]
    samples = lab[ys, xs][keep]
    a = _design(xs[keep].astype(np.float64), ys[keep].astype(np.float64), w, h)
    # 服が大きく写っていても壁に合うよう、外れた画素を除いて当てはめ直す。最初は、写っている範囲の
    # 縁の近く（ほぼ壁）の色に近い画素だけを使う（暗い服に引っ張られないように）
    rim_px = max(w // 8, 3)
    inner = cv2.erode(usable.astype(np.uint8), np.ones((rim_px, rim_px), np.uint8))
    rim = (usable & (inner == 0))[ys, xs][keep]
    wall_color = np.median(samples[rim] if rim.sum() > 100 else samples, axis=0)
    inliers = np.linalg.norm(samples - wall_color, axis=1) < 20
    if inliers.sum() < 100:
        inliers[:] = True
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(a[inliers], samples[inliers], rcond=None)
        resid = np.linalg.norm(a @ coef - samples, axis=1)
        inliers = resid < max(3.0 * np.median(resid[inliers]), 2.0)
    # 面は滑らかなので、間引いた格子で求めて引き伸ばす
    grid = _design(xs.astype(np.float64), ys.astype(np.float64), w, h) @ coef
    background = cv2.resize(grid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    diff = cv2.GaussianBlur(lab, (0, 0), 2) - background
    chroma = np.hypot(diff[..., 1], diff[..., 2])
    usable_px = valid if exclude is None else valid & ~exclude
    strong = ((chroma > CHROMA_DE) | (diff[..., 0] < -DARKER_L)) & usable_px
    bright = (diff[..., 0] > BRIGHTER_L) & usable_px & ~strong
    if zone is not None:
        bright = drop_stray_light(bright, valid, zone)
    mask = strong | bright
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return mask > 0


def garment_component(foreground: np.ndarray, zone: np.ndarray | None = None) -> np.ndarray:
    """前景のうち一番大きいもの（服）。中の穴（明るいところで拾えなかった部分）は埋める。

    zone（hang_zone）を渡すと、フックの下に掛かっている塊の中から選ぶ（掛かっている塊が無ければ、
    今までどおり全体で一番大きいもの）。
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    if n < 2:
        raise ValueError("服が見つかりません（壁との差が小さすぎます）")
    area = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    area[0] = 0
    if zone is not None:
        hanging = np.unique(labels[zone])
        if (hanging > 0).any():
            area[np.setdiff1d(np.arange(n), hanging)] = 0
    largest = int(np.argmax(area))
    garment = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(garment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(garment, contours, -1, 1, thickness=cv2.FILLED)
    return garment > 0


def find_hook(
    foreground: np.ndarray, garment: np.ndarray, mm_per_px: float, edges: np.ndarray | None = None
) -> tuple[float, float]:
    """壁のフックの上端 (x, y)。

    服の上端の中心から上 250 mm・左右 60 mm の範囲で、一番上にある塊（ある程度の大きさのもの）を
    フックとみなす。ハンガーの針金は細くて拾えないことがあるので、服とつながっていなくてよい。
    edges（輪郭のくっきりした画素）を渡すと、それも塊に含める。見つからなければ服の上端を返す。
    """
    px = 1 / mm_per_px
    ys, xs = np.nonzero(garment)
    top = int(ys.min())
    cx = float(np.median(xs[ys < top + 30 * px]))
    x0, x1 = int(max(cx - 60 * px, 0)), int(min(cx + 60 * px, foreground.shape[1]))
    y0 = int(max(top - 250 * px, 0))
    if top <= y0 or x1 <= x0:  # 服が上の端まで届いていて、上を探す範囲が無い
        return cx, float(top)
    window = (foreground[y0:top, x0:x1] & ~garment[y0:top, x0:x1]).astype(np.uint8)
    if edges is not None:  # 金具の灰色の部分は壁と色が近いので、輪郭でも拾う
        window |= cv2.dilate(edges[y0:top, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(window)
    blobs = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 40 * px]
    if not blobs:
        return cx, float(top)
    hook = min(blobs, key=lambda i: stats[i, cv2.CC_STAT_TOP])
    top_row = stats[hook, cv2.CC_STAT_TOP]
    # 横の位置は上端の 15 mm だけで決める（下はハンガーの曲がった首につながっていることがある）
    band = labels[top_row : top_row + int(15 * px)] == hook
    hx = x0 + float(np.median(np.nonzero(band)[1]))
    return hx, float(y0 + top_row)


def crop_box(
    hook: tuple[float, float],
    mm_per_px: float,
    layout: Layout,
    garment: tuple[int, int, int, int] | None = None,
) -> tuple[tuple[int, int, int, int], float]:
    """((x0, y0, 幅, 高さ), 引いた倍率)。正面図の画素。画像の外に出ることもある（呼ぶ側で埋める）。

    フックを左右の中央・上の端に置いた、決まった大きさの枠（倍率 1）。服（garment = x0, y0, x1, y1）
    がはみ出すときだけ、フックの位置の割合を保ったまま、裾と左右に margin を空けて収まるまで引く。
    """
    px = 1 / mm_per_px
    width = layout.width_mm * px
    height = width * layout.aspect
    cut = layout.hook_cut_mm * px

    def box(s: float) -> tuple[int, int, int, int]:
        w, h = width * s, height * s
        return (
            int(round(hook[0] - w / 2)),
            int(round(hook[1] + cut * s)),
            int(round(w)),
            int(round(h)),
        )

    scale = 1.0
    if garment is not None and overflow(box(1.0), garment):
        gx0, _, gx1, gy1 = garment
        # 裾: 下の端（フック + (cut + 高さ)·s）が、裾 + 余白（高さ·s·margin）より下に来る倍率
        down = (gy1 - hook[1]) / (cut + height * (1 - layout.margin))
        # 左右: フックから遠いほうの端 + 余白が 幅·s の半分に収まる倍率
        reach = max(hook[0] - gx0, gx1 - hook[0])
        side = reach / (width * (0.5 - layout.margin))
        scale = max(1.0, down, side)
    return box(scale), scale


def overflow(box: tuple[int, int, int, int], garment: tuple[int, int, int, int]) -> list[str]:
    """服（x0, y0, x1, y1）が枠からはみ出している向き（"左"・"右"・"下"）。"""
    x0, y0, w, h = box
    gx0, _, gx1, gy1 = garment
    sides = []
    if gx0 < x0:
        sides.append("左")
    if gx1 >= x0 + w:
        sides.append("右")
    if gy1 >= y0 + h:
        sides.append("下")
    return sides


def sharp_edges(bgr: np.ndarray, mm_per_px: float, threshold: float = 30.0) -> np.ndarray:
    """輪郭のくっきりした物（フックやハンガーの金具）の画素。

    スマホの JPEG は輪郭が強調されていて、壁の細かい凹凸も強い輪郭になる。そこで、ある程度の長さ
    （20 mm 以上）につながった輪郭だけを残す。
    """
    gray = cv2.GaussianBlur(bgr.mean(axis=2).astype(np.float32), (0, 0), 1.5)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edges = (grad > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(edges)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = span >= 20 / mm_per_px
    keep[0] = False
    return keep[labels]
