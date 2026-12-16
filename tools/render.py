"""A small renderer for the README's figures: shaded, z-buffered, outlined, orthographic. numpy and PIL: no viewer.

Copied from SnapShroom (tools/render.py, Dec 16, 2026).

    view = fit(View(direction=(-1, 1, -1)), shapes)     the camera looks along `direction`; the shapes fill the image
    im = render([(shape, color, cut_color)], view, cut=[(point, normal)])
    annotate(im, view, [("tooth", (x, y, z))])        labels with leader lines, on the side their point is on

Slow but simple: about 2 to 10 s for a picture. Used by figures.py.
"""

import numpy as np
from build123d import Edge, Face
from PIL import Image, ImageDraw, ImageFilter, ImageFont


class View:
    """An orthographic camera. direction: from the camera into the scene. scale: pixels per mm. ss: supersampling."""

    def __init__(self, direction, up=(0, 0, 1), scale=40.0, center=(0, 0, 0), size=(1200, 800), ss=3):
        d = np.array(direction, float)
        self.d = d / np.linalg.norm(d)
        r = np.cross(self.d, np.array(up, float))
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.d)
        self.scale, self.c, self.size, self.ss = scale, np.array(center, float), size, ss
        self.w, self.h = size[0] * ss, size[1] * ss

    def project(self, pts):
        """N x 3 -> N x 3: pixel x, pixel y (supersampled), depth (bigger = farther)."""
        p = np.asarray(pts, float) - self.c
        k = self.scale * self.ss
        return np.column_stack((self.w / 2 + k * (p @ self.r), self.h / 2 - k * (p @ self.u), p @ self.d))

    def px(self, pt):
        """One 3D point -> its pixel in the final image."""
        x, y, _ = self.project([pt])[0]
        return x / self.ss, y / self.ss


def fit(view, shapes, margin=0.03, pad=(0, 0, 0, 0)):
    """Scale and center the view so the shapes' bounding boxes fill the image, less pad (left, top, right, bottom) in px."""
    pts = []
    for s in shapes:
        bb = s.bounding_box()
        pts += [(x, y, z) for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y) for z in (bb.min.Z, bb.max.Z)]
    p = np.array(pts)
    a, b = p @ view.r, p @ view.u
    w, h = view.size[0] - pad[0] - pad[2], view.size[1] - pad[1] - pad[3]
    view.scale = (1 - 2 * margin) * min(w / (a.max() - a.min()), h / (b.max() - b.min()))
    ca = (a.max() + a.min()) / 2 + (pad[2] - pad[0]) / 2 / view.scale  # the box's middle in the padded area's middle
    cb = (b.max() + b.min()) / 2 + (pad[1] - pad[3]) / 2 / view.scale
    view.c = view.r * ca + view.u * cb
    return view


def _mesh(shape, tol):
    verts, tris = shape.tessellate(tol, 0.2)
    return np.array([(p.X, p.Y, p.Z) for p in verts], float), np.array(tris, int)


def _sharp(shape, angle=10.0):
    """The edges where two faces meet at more than `angle` degrees: not the seams, not between tangent faces."""
    from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS

    faces = Map()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, faces)
    for i in range(1, faces.Extent() + 1):
        e, around = Edge(TopoDS.Edge(faces.FindKey(i))), list(faces.FindFromIndex(i))
        if len(around) != 2 or around[0].IsSame(around[1]):
            continue
        at = e.position_at(0.5)
        a, b = (Face(TopoDS.Face(f)).normal_at(at) for f in around)
        if abs(a.get_angle(b)) > angle:
            yield e


def _edges(shape, per_mm=8, smooth=True):
    for e in shape.edges() if smooth else _sharp(shape):
        n = max(2, min(200, int(e.length * per_mm) + 2))
        yield np.array([(p.X, p.Y, p.Z) for p in e.positions(list(np.linspace(0, 1, n)))])


def render(scene, view, cut=(), background=(255, 255, 255), outline=(40, 40, 50), tol=0.01, smooth=True):
    """scene: [(shape, rgb, cut_rgb)]. cut: [(point, normal)], the planes the shapes were cut with: faces lying in
    them get cut_rgb. Light comes from behind the viewer's left shoulder. smooth=False: no lines between tangent
    faces (rounded edges), only the sharp edges and the outlines."""
    W, H = view.w, view.h
    zbuf = np.full((H, W), np.inf)
    ids = np.full((H, W), -1, int)
    img = np.empty((H, W, 3), float)
    img[:] = background
    light = -0.75 * view.d + 0.5 * view.u - 0.45 * view.r
    light /= np.linalg.norm(light)
    planes = [(np.asarray(pt, float), np.asarray(nm, float) / np.linalg.norm(nm)) for pt, nm in cut]
    ys, xs = np.mgrid[0:H, 0:W]
    for sid, (shape, rgb, cut_rgb) in enumerate(scene):
        v, tris = _mesh(shape, tol)
        if len(tris) == 0:
            continue
        P = view.project(v)
        rgb, cut_rgb = np.array(rgb, float), np.array(cut_rgb if cut_rgb is not None else rgb, float)
        for t in tris:
            a, b, c = v[t]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            if n @ view.d > 0:  # turned away: a closed solid hides it anyway
                n = -n
            on_cut = any(abs(abs(n @ cn) - 1) < 1e-4 and abs((a + b + c) / 3 @ cn - cp @ cn) < 1e-3 for cp, cn in planes)
            col = np.clip((cut_rgb if on_cut else rgb) * (0.5 + 0.5 * max(0.0, n @ light)), 0, 255)
            pa, pb, pc = P[t]
            x0, x1 = int(max(0, np.floor(min(pa[0], pb[0], pc[0])))), int(min(W - 1, np.ceil(max(pa[0], pb[0], pc[0]))))
            y0, y1 = int(max(0, np.floor(min(pa[1], pb[1], pc[1])))), int(min(H - 1, np.ceil(max(pa[1], pb[1], pc[1]))))
            den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
            if x1 < x0 or y1 < y0 or abs(den) < 1e-12:
                continue
            X, Y = xs[y0:y1 + 1, x0:x1 + 1] + 0.5, ys[y0:y1 + 1, x0:x1 + 1] + 0.5
            w0 = ((pb[1] - pc[1]) * (X - pc[0]) + (pc[0] - pb[0]) * (Y - pc[1])) / den
            w1 = ((pc[1] - pa[1]) * (X - pc[0]) + (pa[0] - pc[0]) * (Y - pc[1])) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            z = w0 * pa[2] + w1 * pb[2] + w2 * pc[2]
            zb = zbuf[y0:y1 + 1, x0:x1 + 1]
            m = inside & (z < zb)
            zb[m] = z[m]
            ids[y0:y1 + 1, x0:x1 + 1][m] = sid
            img[y0:y1 + 1, x0:x1 + 1][m] = col

    # outlines: where the body changes or the depth jumps (silhouettes), then the model's own edges where seen
    edge = np.zeros((H, W), bool)
    zf = np.where(np.isinf(zbuf), 1e9, zbuf)
    for dy, dx in ((0, 1), (1, 0)):
        jump = (ids[: H - dy, : W - dx] != ids[dy:, dx:]) | (np.abs(zf[: H - dy, : W - dx] - zf[dy:, dx:]) > 0.25)
        edge[: H - dy, : W - dx] |= jump
    im = Image.fromarray(img.astype(np.uint8))
    mask = Image.fromarray((edge * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    im.paste(Image.new("RGB", im.size, outline), mask=mask)
    draw, width = ImageDraw.Draw(im), view.ss
    slack = 0.03 + 4 / (view.scale * view.ss)  # depth: a face seen at a grazing angle changes fast between pixels
    for shape, _, _ in scene:
        for pts in _edges(shape, smooth=smooth):
            P = view.project(pts)
            xi, yi = np.clip(P[:, 0].astype(int), 0, W - 1), np.clip(P[:, 1].astype(int), 0, H - 1)
            near = np.minimum.reduce([zbuf[np.clip(yi + dy, 0, H - 1), np.clip(xi + dx, 0, W - 1)] for dy in (-2, 0, 2) for dx in (-2, 0, 2)])
            seen = P[:, 2] <= near + slack
            for i in range(len(P) - 1):
                if seen[i] and seen[i + 1]:
                    draw.line([tuple(P[i, :2]), tuple(P[i + 1, :2])], fill=outline, width=width)
    return im.resize(view.size, Image.LANCZOS)


def font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def text(im, xy, s, size=24, anchor="la", fill=(15, 15, 15)):
    ImageDraw.Draw(im).multiline_text(xy, s, font=font(size), fill=fill, anchor=anchor, spacing=4, align="center" if anchor[0] == "m" else "left")
    return im


def arrow(im, start, end, color=(30, 30, 30), width=4, head=16):
    """A 2D arrow, in pixels."""
    s, e = np.array(start, float), np.array(end, float)
    d = (e - s) / np.linalg.norm(e - s)
    n = np.array((-d[1], d[0]))
    draw = ImageDraw.Draw(im)
    draw.line([tuple(s), tuple(e - d * head * 0.8)], fill=color, width=width)
    draw.polygon([tuple(e), tuple(e - d * head + n * head * 0.5), tuple(e - d * head - n * head * 0.5)], fill=color)
    return im


def annotate(im, view, labels, size=22, gap=10, ink=(40, 40, 40), margin=24):
    """labels: [(text, 3D point)]. Each label goes to the side its point is on, the labels spread so they don't
    overlap, with a leader line to the point."""
    draw, f, W = ImageDraw.Draw(im), font(size), im.size[0]
    sides = {"L": [], "R": []}
    for s, at in labels:
        x, y = view.px(at)
        box = draw.multiline_textbbox((0, 0), s, font=f, spacing=2)
        sides["L" if x < W / 2 else "R"].append((s, x, y, box[2] - box[0], box[3] - box[1]))
    for side, rows in sides.items():
        rows.sort(key=lambda r: r[2])
        tops = _spread([r[2] for r in rows], [r[4] for r in rows], gap, 8, im.size[1] - 8)
        for (s, x, y, w, h), top in zip(rows, tops):
            tx = margin if side == "L" else W - margin - w
            draw.multiline_text((tx, top), s, font=f, fill=(15, 15, 15), spacing=2)
            mid = top + h / 2 + 3
            start = tx + w + 8 if side == "L" else tx - 8
            knee = start + (14 if side == "L" else -14)
            draw.line([(start, mid), (knee, mid), (x, y)], fill=ink, width=2, joint="curve")
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=ink)
    return im


def _spread(centers, heights, gap, low, high):
    """Tops for labels that want to be centered at `centers` (sorted): labels that would overlap form a block,
    centered where its labels want to be, inside low and high."""
    blocks = []  # [first, last, top]
    span = lambda i, j: sum(heights[i:j + 1]) + gap * (j - i)
    for i, (c, h) in enumerate(zip(centers, heights)):
        blocks.append([i, i, c - h / 2])
        while len(blocks) > 1 and blocks[-2][2] + span(*blocks[-2][:2]) + gap > blocks[-1][2]:
            i0, i1 = blocks[-2][0], blocks[-1][1]
            blocks[-2:] = [[i0, i1, sum(centers[i0:i1 + 1]) / (i1 - i0 + 1) - span(i0, i1) / 2]]
    tops = []
    for i0, i1, top in blocks:
        top = min(max(top, low), high - span(i0, i1))
        for i in range(i0, i1 + 1):
            tops.append(top)
            top += heights[i] + gap
    return tops
