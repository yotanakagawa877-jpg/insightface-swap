"""本人専用の「仕上げ AI」（CPU で鍛える小さな AI）

考え方:
- 本人の写真・動画のコマ Y（本物の顔）を、いったん別人の顔にしてから（入れ替え）、もう一度本人に戻す（入れ替え）。
  戻した顔 X は「入れ替えモデルが本人の顔を作るときの癖・間違い」を含む（目の形・まつげ・黒目・ほくろ・化粧の残り方など）。
- X → Y を学ばせると、入れ替えモデルが本人のどこを間違えるかを覚えた「仕上げ AI」ができる。
- 本番では、入れ替えた直後の顔（256px）にかけて本人の細部に寄せる。
"""
import io
import time

import cv2
import numpy as np

import swap

SIZE = 256
EYE_BOX = (int(SIZE * 0.28), int(SIZE * 0.55), int(SIZE * 0.12), int(SIZE * 0.88))  # 目元（行の始め・終わり、列の始め・終わり）


def _norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def face_crops(eng, imgs, with_idx=False):
    """本人の画像から、顔の切り抜き（256px）と特徴を集める（with_idx: 元の画像の番号も）"""
    out = []
    for n, im in enumerate(imgs):
        fs = eng.detect(im)
        if not fs:
            continue
        b, _, k = max(fs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
        if min(b[2] - b[0], b[3] - b[1]) < 80:
            continue
        crop, _ = swap.align(im, k, "arcface", SIZE)
        out.append((crop, eng.embed(im, k), n) if with_idx else (crop, eng.embed(im, k)))
    return out


def make_pairs(eng, crops, person_emb, others, rng, per=2, log=print):
    """（戻した顔 X, 本物 Y）の組を作る。別人の特徴は入れ替え先のコマ・ランダムから"""
    pairs = []
    t0 = time.time()
    for n, (y, _) in enumerate(crops):
        for _ in range(per):
            if others and rng.random() < 0.7:
                eo = others[rng.integers(len(others))]
            else:
                eo = _norm(person_emb * 0.2 + _norm(rng.standard_normal(512).astype(np.float32)))
            mid = np.clip(eng.swap_crop(y, eo, 1), 0, 255).astype(np.uint8)
            x = np.clip(eng.swap_crop(mid, person_emb, 1), 0, 255).astype(np.uint8)
            pairs.append((x, y))
        if n % 20 == 0:
            log(f"学習用の組を作成中 {n + 1}/{len(crops)}（{time.time() - t0:.0f}秒）")
    return pairs


def build_net():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.2))

    class Net(nn.Module):
        """小さな U-Net。入力との差（直す分）だけを出す"""
        def __init__(self, c=24):
            super().__init__()
            self.e1, self.e2, self.e3 = blk(3, c), blk(c, c * 2), blk(c * 2, c * 4)
            self.m = blk(c * 4, c * 4)
            self.d3, self.d2, self.d1 = blk(c * 8, c * 2), blk(c * 4, c), blk(c * 2, c)
            self.out = nn.Conv2d(c, 3, 1)
            self.pool = nn.AvgPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

        def forward(self, x):
            import torch
            a = self.e1(x); b = self.e2(self.pool(a)); c = self.e3(self.pool(b))
            m = self.m(self.pool(c))
            u = self.d3(torch.cat([self.up(m), c], 1))
            u = self.d2(torch.cat([self.up(u), b], 1))
            u = self.d1(torch.cat([self.up(u), a], 1))
            return x + torch.tanh(self.out(u)) * 0.5

    return Net()


def _to_t(img):
    return ((img[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def _id_grid():
    """256px（arcface_128 の並べ方）→ 顔認証 AI 用の 112px（標準の並べ方）へ切り出す位置（固定）"""
    from insightface.utils import face_align
    src = (swap.TPL["arcface"] * SIZE).astype(np.float32)
    M = cv2.estimateAffinePartial2D(src, face_align.arcface_dst.astype(np.float32))[0]
    Mi = cv2.invertAffineTransform(M)
    v, u = np.mgrid[0:112, 0:112].astype(np.float32)
    x = Mi[0, 0] * u + Mi[0, 1] * v + Mi[0, 2]
    y = Mi[1, 0] * u + Mi[1, 1] * v + Mi[1, 2]
    g = np.stack([x / (SIZE - 1) * 2 - 1, y / (SIZE - 1) * 2 - 1], -1)[None]
    return g.astype(np.float32)


def augment(x, y, rng):
    """入力と正解に同じ変化をかける（直す内容は変えずに、写り方だけ変える）"""
    x = x.astype(np.float32); y = y.astype(np.float32)
    gain = rng.uniform(0.8, 1.2) * rng.uniform(0.92, 1.08, 3)   # 明るさ・色温度
    gamma = rng.uniform(0.8, 1.25)                              # 暗い所・明るい所の出方
    shift = rng.uniform(-12, 12)

    def tone(im):
        im = np.clip(im * gain + shift, 0, 255) / 255.0
        return np.clip(im ** gamma * 255.0, 0, 255)
    x, y = tone(x), tone(y)
    if rng.random() < 0.3:  # ピントの甘さ・動きのぼけ
        sg = rng.uniform(0.5, 1.6)
        x = cv2.GaussianBlur(x, (0, 0), sg); y = cv2.GaussianBlur(y, (0, 0), sg)
    if rng.random() < 0.2:  # 暗い所のざらつき（同じ粒を両方に）
        nz = rng.normal(0, rng.uniform(2, 6), x.shape).astype(np.float32)
        x = x + nz; y = y + nz
    x = np.clip(x, 0, 255).astype(np.uint8); y = np.clip(y, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:  # 動画の圧縮
        qq = int(rng.integers(45, 90))
        enc = lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, qq])[1], cv2.IMREAD_COLOR)
        x, y = enc(x), enc(y)
    return x, y


def train(pairs, steps=2500, budget_sec=4 * 3600, log=print, seed=0, person_emb=None, arc_path=None, id_weight=0.5):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 2))
    rng = np.random.default_rng(seed)
    net = build_net()
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    w = np.ones((1, SIZE, SIZE), np.float32)
    r0, r1, c0, c1 = EYE_BOX
    w[:, r0:r1, c0:c1] = 3.0  # 目元を重く
    W = torch.from_numpy(w)
    arc = None
    if person_emb is not None and arc_path:
        # 顔認証 AI を「先生」にする: 仕上げた顔が本人と判定されるほど良い（細部をぼかすだけの学習を防ぐ）
        import onnx2torch
        import torch.nn.functional as F
        arc = onnx2torch.convert(arc_path).eval()
        for prm in arc.parameters():
            prm.requires_grad_(False)
        grid = torch.from_numpy(_id_grid())
        pe_t = torch.from_numpy(_norm(np.asarray(person_emb, np.float32)))
    t0 = time.time()
    for step in range(steps):
        idx = rng.integers(len(pairs), size=4)
        xs, ys = [], []
        for i in idx:
            x, y = pairs[i]
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            x, y = augment(x, y, rng)  # 照明・色・ぼけ・圧縮を変えて、本番の入れ替え先の条件に強く
            xs.append(_to_t(np.ascontiguousarray(x))); ys.append(_to_t(np.ascontiguousarray(y)))
        X, Y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
        P = net(X)
        l1 = (torch.abs(P - Y) * W).mean()
        gx = lambda t: t[:, :, :, 1:] - t[:, :, :, :-1]
        gy = lambda t: t[:, :, 1:, :] - t[:, :, :-1, :]
        lg = torch.abs(gx(P) - gx(Y)).mean() + torch.abs(gy(P) - gy(Y)).mean()
        loss = l1 + 0.5 * lg
        lid = None
        if arc is not None:
            f = arc(F.grid_sample(P, grid.expand(P.shape[0], -1, -1, -1), align_corners=True))
            lid = (1 - (F.normalize(f, dim=1) @ pe_t)).mean()
            loss = loss + id_weight * lid
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            log(f"学習 {step}/{steps}  誤差 {float(l1.detach()):.4f}" + (f" 本人らしさの損失 {float(lid.detach()):.3f}" if lid is not None else "") +
                f"（{time.time() - t0:.0f}秒）")
        if time.time() - t0 > budget_sec:
            break
    return net


def export_onnx(net):
    import torch
    net.eval()
    buf = io.BytesIO()
    torch.onnx.export(net, torch.zeros(1, 3, SIZE, SIZE), buf, input_names=["input"], output_names=["output"],
                      opset_version=17, dynamo=False)
    return buf.getvalue()


class Refiner:
    """本番用（onnxruntime だけで動く）"""
    def __init__(self, onnx_bytes):
        import onnxruntime as ort
        self.s = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])

    def delta(self, crop):
        """直す分（入力と同じ大きさ）。強さはかける側で決める"""
        h = crop.shape[0]
        small = crop if h == SIZE else cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        small = np.clip(small, 0, 255).astype(np.uint8)
        x = _to_t(small)[None]
        y = self.s.run(None, {"input": x})[0][0]
        y = (y.transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)[:, :, ::-1] * 255
        d = y - small.astype(np.float32)
        if h != SIZE:
            d = cv2.resize(d, (h, h), interpolation=cv2.INTER_CUBIC)
        return d

    def __call__(self, crop, strength=1.0):
        return np.clip(crop.astype(np.float32) + self.delta(crop) * strength, 0, 255)
