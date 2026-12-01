import sys, os
import numpy as np
from PIL import Image
from scipy import ndimage as nd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
DPI = 300
cm = lambda v: int(round(v / 2.54 * DPI))

src = np.array(Image.open(SRC).convert("RGBA"))
H, W = src.shape[:2]

# Component map at source res to isolate elements (alpha >= 128 = design)
lab, n = nd.label(src[..., 3] >= 128, structure=np.ones((3, 3)))
sizes = nd.sum(np.ones_like(lab), lab, range(1, n + 1))


def comp_at(y, x):
    return lab[y, x]


def bbox(mask):
    ys, xs = np.where(mask)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def build(src_rgba, keep_mask, width_px, name):
    """Crop to kept elements, upscale with premultiplied alpha, binarize alpha,
    clean specks/pinholes, return clean RGBA PIL image."""
    a = src_rgba.copy()
    # grow keep mask by 2px so anti-aliased edge pixels of kept elements survive
    km = nd.binary_dilation(keep_mask, iterations=2)
    a[..., 3] = np.where(km, a[..., 3], 0)
    y0, y1, x0, x1 = bbox(a[..., 3] >= 128)
    pad = 3
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(H, y1 + pad), min(W, x1 + pad)
    crop = Image.fromarray(a[y0:y1, x0:x1])
    w, h = crop.size
    height_px = int(round(h * width_px / w))
    up = crop.convert("RGBa").resize((width_px, height_px), Image.LANCZOS).convert("RGBA")
    u = np.array(up)
    alpha = u[..., 3] >= 128
    # remove isolated specks (< 0.5 mm^2)
    min_area = int((0.05 / 2.54 * DPI) ** 2 * 50)  # ~ 0.5 mm^2 in px
    l, k = nd.label(alpha, structure=np.ones((3, 3)))
    if k:
        s = nd.sum(alpha, l, range(1, k + 1))
        small = np.isin(l, np.where(s < min_area)[0] + 1)
        alpha[small] = False
    # fill pinholes (enclosed transparent areas < ~0.15 mm^2) that cannot print anyway
    bgl, kb = nd.label(~alpha)
    border = set(np.unique(np.concatenate([bgl[0], bgl[-1], bgl[:, 0], bgl[:, -1]])))
    bs = nd.sum(~alpha, bgl, range(1, kb + 1))
    pin_thr = int((0.05 / 2.54 * DPI) ** 2 * 15)
    pins = [i + 1 for i in range(kb) if (i + 1) not in border and bs[i] < pin_thr]
    pinmask = np.isin(bgl, pins)
    alpha |= pinmask
    # colours: for every opaque pixel whose source alpha was weak, take nearest solid colour
    solid = u[..., 3] >= 200
    _, (iy, ix) = nd.distance_transform_edt(~solid, return_indices=True)
    rgb = u[..., :3].copy()
    weak = alpha & ~solid
    rgb[weak] = u[..., :3][iy[weak], ix[weak]]
    out = np.zeros_like(u)
    out[..., :3] = np.where(alpha[..., None], rgb, 0)
    out[..., 3] = np.where(alpha, 255, 0)
    print(f"{name}: {width_px}x{height_px}px = {width_px/DPI*2.54:.2f} x {height_px/DPI*2.54:.2f} cm, "
          f"specks removed={int(small.sum()) if k else 0}px, pinholes filled={len(pins)}")
    return Image.fromarray(out)


# ---- Design 1: back, full design, 28 cm wide
all_mask = src[..., 3] >= 128
back = build(src, all_mask, cm(28), "ESPALDA")

# ---- Design 2: front chest, title (“PIÑAS LA JAROCHITA”) + centre pineapple, 10 cm wide
title_main = int(np.argmax(sizes)) + 1  # title + centre pineapple
objs = nd.find_objects(lab)
# component holding the opening quote + "LA"
la = [i + 1 for i, o in enumerate(objs) if o[1].start < 20 and o[0].stop < 450][0]
front_mask = (lab == title_main) | (lab == la)
front = build(src, front_mask, cm(10), "FRENTE")

for img, fn in [(back, "PINAS-JAROCHITA_ESPALDA_28cm_300dpi.png"),
                (front, "PINAS-JAROCHITA_FRENTE-PECHO-IZQ_10cm_300dpi.png")]:
    img.save(os.path.join(OUT, fn), dpi=(DPI, DPI), optimize=True)

# ---- Gang sheet 58 x 100 cm
SW, SH = cm(58), cm(100)
margin, gap = cm(1), cm(2)
pos_back = (margin, margin)
pos_front = (margin + back.width + gap, margin)
assert pos_front[0] + front.width <= SW - margin
sheet = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
sheet.paste(back, pos_back)
sheet.paste(front, pos_front)
sheet.save(os.path.join(OUT, "PINAS-JAROCHITA_HOJA-DTF_58x100cm_300dpi.png"), dpi=(DPI, DPI), optimize=True)
print("sheet", SW, SH, "back@", pos_back, "front@", pos_front)

# ---- PSD with one layer per design
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
psd = PSDImage.new("RGBA", (SW, SH))
PixelLayer.frompil(back, psd, "ESPALDA 28cm", top=pos_back[1], left=pos_back[0])
PixelLayer.frompil(front, psd, "FRENTE pecho izq 10cm", top=pos_front[1], left=pos_front[0])
psd.save(os.path.join(OUT, "PINAS-JAROCHITA_HOJA-DTF_58x100cm_300dpi.psd"))
print("psd ok")
