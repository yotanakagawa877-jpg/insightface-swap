"""髪型ごと入れ替え（試験中）: 頭全体（髪型・頭の形）を本人のものに作り直す。

中身:
- 画像 AI: FLUX.2 [klein] 4B（Apache-2.0。GGUF に縮めたものを CPU で動かす）
- 頭の入れ替え用の追加学習: BFS Head Swap V1（MIT, Alissonerdx/BFS-Best-Face-Swap）
- 動かす道具: stable-diffusion.cpp（MIT）。コンテナには作っておいたもの（/opt/sd）を使う

写真: 頭のまわりだけを切り出して作り直し、頭（髪・顔・耳）の所だけを元の写真に戻す（体・背景は元のまま）。
動画: 1 コマ（正面に近いコマ）だけを作り直し、その髪を顔の動きに合わせて全コマに貼る（HeadLayer）。
      顔そのものは今まで通り HyperSwap などで毎コマ入れ替える。
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HS_DIR = os.environ.get("FS_HEAD_DIR", os.path.join(os.environ.get("FS_MODEL_DIR", os.path.expanduser("~/fs_models")), "headswap"))
SD_COMMIT = "400a530"  # 動作を確かめた版（新しい版は使い方が変わることがあるので固定）
BFS_REPO = "Alissonerdx/BFS-Best-Face-Swap"
BFS_LORA = "bfs_head_v1_flux-klein_4b.safetensors"
# 候補は上から順に試す（置き場所が変わっても動くように）
DIT_CANDS = [("leejet/FLUX.2-klein-4B-GGUF", r"q8_0\.gguf$"), ("unsloth/FLUX.2-klein-4B-GGUF", r"q8_0\.gguf$"),
             ("leejet/FLUX.2-klein-4B-GGUF", r"q4_k.*\.gguf$"), ("unsloth/FLUX.2-klein-4B-GGUF", r"q4_k_m\.gguf$")]
LLM_CANDS = [("unsloth/Qwen3-4B-GGUF", r"qwen3-4b-q8_0\.gguf$"), ("unsloth/Qwen3-4B-GGUF", r"qwen3-4b-q4_k_m\.gguf$")]
VAE_CANDS = [("Comfy-Org/flux2-klein-4B", r"vae.*\.safetensors$"),
             ("Comfy-Org/vae-text-encorder-for-flux-klein-4b", r"vae.*\.safetensors$"),
             ("Comfy-Org/flux2-dev", r"vae.*\.safetensors$")]
# BFS の説明書（docs/flux-2-klein.md）の文を使う。読めない時の予備（同じ内容を短くしたもの）
FALLBACK_PROMPT = ("head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. "
                   "Remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving "
                   "the hair, eye color, and nose structure of Picture 2. Copy the eye direction, head rotation, and "
                   "micro-expressions from Picture 1. Keep the body, clothing, pose, framing, and background of Picture 1 "
                   "exactly the same.")
HEAD_CLS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18]  # BiSeNet: 肌・眉・目・眼鏡・耳・鼻・口・唇・髪・帽子
HAIR_CLS = [17, 18]


def log(*a):
    print("[髪型ごと]", *a, flush=True)


# ---------------------------------------------------------------- 準備（道具とモデル）
def sd_binary():
    """stable-diffusion.cpp の sd-cli。コンテナにあればそれ、なければその場で作る（5〜15分）"""
    for p in ["/opt/sd/sd-cli", os.path.join(HS_DIR, "sd", "sd-cli")]:
        if os.path.exists(p):
            return p
    src = os.path.join(tempfile.gettempdir(), "sdcpp")
    log("道具（stable-diffusion.cpp）を作ります")
    if not os.path.exists(src):
        subprocess.run(["git", "clone", "-q", "https://github.com/leejet/stable-diffusion.cpp", src], check=True)
        subprocess.run(["git", "-C", src, "checkout", "-q", SD_COMMIT], check=True)
        subprocess.run(["git", "-C", src, "submodule", "update", "--init", "--depth", "1", "ggml"], check=True)
    b = os.path.join(src, "build")
    subprocess.run(["cmake", "-S", src, "-B", b, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON",
                    "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DSD_OPENSSL=OFF", "-DSD_WEBP=OFF", "-DSD_WEBM=OFF"], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", b, "-j", str(os.cpu_count() or 2), "--target", "sd-cli"], check=True,
                   stdout=subprocess.DEVNULL)
    out = os.path.join(HS_DIR, "sd")
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(b, "bin", "sd-cli"), os.path.join(out, "sd-cli"))
    return os.path.join(out, "sd-cli")


def _hf():
    try:
        import huggingface_hub
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
        import huggingface_hub
    return huggingface_hub


def _fetch(cands):
    hf = _hf()
    for repo, pat in cands:
        try:
            files = [f for f in hf.list_repo_files(repo) if re.search(pat, f.lower())]
        except Exception as e:
            log("見つからない:", repo, str(e)[:80])
            continue
        if files:
            f = sorted(files, key=len)[0]
            t = time.time()
            p = hf.hf_hub_download(repo, f, cache_dir=os.path.join(HS_DIR, "hf"))
            log(f"読み込み {repo}/{f} {os.path.getsize(p) / 1e9:.1f}GB {time.time() - t:.0f}秒")
            return p
    raise RuntimeError("髪型ごと入れ替えのモデルを読み込めませんでした")


def _prompt():
    try:
        p = _hf().hf_hub_download(BFS_REPO, "docs/flux-2-klein.md", cache_dir=os.path.join(HS_DIR, "hf"))
        txt = open(p, encoding="utf-8").read()
        for block in re.findall(r"```[a-zA-Z]*\n(.*?)```", txt, re.S):
            if "head_swap" in block:
                return " ".join(block.split())
    except Exception as e:
        log("説明書を読めないので予備の指示文を使います:", str(e)[:80])
    return FALLBACK_PROMPT


_MODELS = {}


def models():
    if not _MODELS:
        os.makedirs(HS_DIR, exist_ok=True)
        _MODELS["sd"] = sd_binary()
        _MODELS["dit"] = _fetch(DIT_CANDS)
        _MODELS["llm"] = _fetch(LLM_CANDS)
        _MODELS["vae"] = _fetch(VAE_CANDS)
        lora = _fetch([(BFS_REPO, re.escape(BFS_LORA.lower()) + "$")])
        ld = os.path.join(HS_DIR, "lora")
        os.makedirs(ld, exist_ok=True)
        dst = os.path.join(ld, "bfs_head.safetensors")
        if not os.path.exists(dst):
            shutil.copy(lora, dst)
        _MODELS["lora_dir"] = ld
        _MODELS["prompt"] = _prompt()
    return _MODELS


# ---------------------------------------------------------------- 切り出し
def head_box(shape, bbox, scale=3.0, up=0.15):
    """顔の枠から、頭と肩まわりが入る正方形（画像の中に収める）"""
    h, w = shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    fs = max(x2 - x1, y2 - y1)
    s = int(min(max(fs * scale, 64), h, w))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - fs * up
    x = int(np.clip(round(cx - s / 2), 0, w - s))
    y = int(np.clip(round(cy - s / 2), 0, h - s))
    return x, y, s


def pick_face(eng, img, ref=None):
    dets = eng.detect(img)
    if not dets:
        return None
    if ref is not None:
        sims = [float(eng.embed(img, k) @ ref) for _, _, k in dets]
        i = int(np.argmax(sims))
        if sims[i] > 0.25:
            return dets[i]
    return max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))


def pick_reference(eng, images):
    """本人写真のうち、頭（髪）がよく写っている正面の写真を 1 枚"""
    from swap import yaw_of
    best, bs = None, -1.0
    for im in images[:16]:
        if im is None:
            continue
        d = pick_face(eng, im)
        if d is None:
            continue
        b, sc, k = d
        fs = max(b[2] - b[0], b[3] - b[1])
        room = min(b[1] / max(fs, 1), 1.0)  # 顔の上に髪が入る余白があるか
        score = min(fs, 400) * (1.0 - min(yaw_of(k), 1.0)) * (0.5 + 0.5 * room) * float(sc)
        if score > bs:
            best, bs = im, score
    if best is None:
        raise ValueError("髪型ごと入れ替え: 本人の写真から顔が見つかりませんでした")
    d = pick_face(eng, best)
    x, y, s = head_box(best.shape, d[0], scale=2.6, up=0.2)
    return best[y:y + s, x:x + s]


# ---------------------------------------------------------------- 作り直し
def generate(body, ref, size=512, steps=4, seed=42):
    """body（正方形の切り出し）の頭を ref の頭にした画像（size×size）"""
    m = models()
    size = int(size) // 16 * 16
    tmp = tempfile.mkdtemp()
    pb, pr, po = [os.path.join(tmp, n) for n in ("body.png", "ref.png", "out.png")]
    cv2.imwrite(pb, cv2.resize(body, (size, size), interpolation=cv2.INTER_AREA))
    cv2.imwrite(pr, cv2.resize(ref, (size, size), interpolation=cv2.INTER_AREA if ref.shape[0] > size else cv2.INTER_CUBIC))
    cmd = [m["sd"], "--diffusion-model", m["dit"], "--llm", m["llm"], "--vae", m["vae"],
           "--lora-model-dir", m["lora_dir"], "-r", pb, "-r", pr,
           "-p", "<lora:bfs_head:1.0> " + m["prompt"], "--cfg-scale", "1.0", "--steps", str(steps),
           "-W", str(size), "-H", str(size), "-s", str(seed), "-t", str(os.cpu_count() or 4),
           "--attn-type", "off,diffusion=flash", "-o", po]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    log(f"作り直し {time.time() - t:.0f}秒（{size}px・{steps}回）")
    if r.returncode != 0 or not os.path.exists(po):
        print((r.stdout or "")[-3000:], (r.stderr or "")[-3000:], flush=True)
        raise RuntimeError("髪型ごと入れ替えの画像 AI が止まりました")
    out = cv2.imread(po)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def edge_fade(shape, x, y, s):
    """切り出しのふちで元の写真へなめらかに戻す（写真の端に接している辺は戻さない）"""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    big = np.full((s, s), 1e9, np.float32)
    d = [yy if y > 0 else big, xx if x > 0 else big,
         (s - 1 - yy) if y + s < h else big, (s - 1 - xx) if x + s < w else big]
    return np.clip(np.minimum.reduce(d) / max(s * 0.04, 1.0), 0, 1)


def head_mask(eng, img):
    seg = eng.parts(img)
    return np.isin(seg, HEAD_CLS), seg


def swap_head(eng, img, ref, size=512, steps=4):
    """写真 1 枚: 頭（髪型）を本人に。体・背景は元のまま。戻り値は同じ大きさの画像と情報"""
    d = pick_face(eng, img)
    if d is None:
        raise ValueError("入れ替え先の写真から顔が見つかりませんでした")
    x, y, s = head_box(img.shape, d[0])
    body = img[y:y + s, x:x + s]
    t = time.time()
    gen = cv2.resize(generate(body, ref, size, steps), (s, s), interpolation=cv2.INTER_CUBIC)
    hm_o, _ = head_mask(eng, body)
    hm_g, _ = head_mask(eng, gen)
    m = (hm_o | hm_g).astype(np.uint8)
    k = max(3, int(s * 0.02) | 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s * 0.012)[..., None]
    m = m * edge_fade(img.shape, x, y, s)[..., None]
    out = img.copy()
    out[y:y + s, x:x + s] = (gen.astype(np.float32) * m + body.astype(np.float32) * (1 - m)).clip(0, 255).astype(np.uint8)
    return out, {"box": [x, y, s], "seconds": round(time.time() - t)}


# ---------------------------------------------------------------- 動画: 1 コマの髪を全コマへ
def pick_key_frame(eng, conv, total, ref=None, samples=12):
    """正面に近く、顔が大きく写っているコマ"""
    from swap import yaw_of
    cap = cv2.VideoCapture(conv)
    best, bs = 0, -1.0
    for idx in np.linspace(0, max(total - 1, 0), min(samples, total)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if not ok:
            continue
        d = pick_face(eng, fr, ref)
        if d is None:
            continue
        b, sc, k = d
        fs = max(b[2] - b[0], b[3] - b[1])
        score = min(fs, 500) * (1.0 - min(yaw_of(k), 1.0)) * float(sc)
        if score > bs:
            best, bs = int(idx), score
    cap.release()
    return best


def read_frame(conv, idx):
    cap = cv2.VideoCapture(conv)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def make_key(eng, conv, total, ref_img, ref_emb=None, size=512, steps=4):
    """動画の見本コマを 1 枚作り直す。戻り値: {"idx", "box", "png"}（png は切り出しの大きさ）"""
    idx = pick_key_frame(eng, conv, total, ref_emb)
    fr = read_frame(conv, idx)
    d = pick_face(eng, fr, ref_emb)
    if d is None:
        raise ValueError("動画から顔が見つかりませんでした")
    x, y, s = head_box(fr.shape, d[0])
    gen = cv2.resize(generate(fr[y:y + s, x:x + s], ref_img, size, steps), (s, s), interpolation=cv2.INTER_CUBIC)
    ok, png = cv2.imencode(".png", gen)
    return {"idx": idx, "box": [x, y, s], "png": png.tobytes()}


class HeadLayer:
    """見本コマで作り直した髪を、顔の動きに合わせて各コマに貼る（顔の中は貼らない＝毎コマの入れ替えのまま）"""

    def __init__(self, eng, conv, key, ref_emb=None):
        from swap import yaw_of
        x, y, s = key["box"]
        K = read_frame(conv, key["idx"])
        G = cv2.imdecode(np.frombuffer(key["png"], np.uint8), cv2.IMREAD_COLOR)
        d = pick_face(eng, K, ref_emb)
        if K is None or G is None or d is None:
            raise ValueError("見本コマを読み込めませんでした")
        O = K[y:y + s, x:x + s]
        _, so = head_mask(eng, O)
        _, sg = head_mask(eng, G)
        hair = np.isin(sg, HAIR_CLS) | np.isin(so, HAIR_CLS)
        shape_diff = np.isin(sg, HEAD_CLS) ^ np.isin(so, HEAD_CLS)  # 頭の形が変わった所（長い髪がなくなった所など）
        r = (hair | shape_diff).astype(np.uint8)
        kk = max(3, int(s * 0.012) | 1)
        r = cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        self.region = cv2.GaussianBlur(r.astype(np.float32), (0, 0), s * 0.008)
        self.region *= edge_fade(K.shape, x, y, s)
        self.content = G.astype(np.float32)
        self.kps = (d[2] - np.array([x, y], np.float32)).astype(np.float32)
        self.yaw = yaw_of(d[2])
        self.light = self._light(K, d[2], None)

    @staticmethod
    def _face_hull(shape, kps, lm68):
        m = np.zeros(shape[:2], np.uint8)
        if lm68 is not None:
            cv2.fillConvexPoly(m, cv2.convexHull(lm68[:27].astype(np.int32)), 1)
        else:
            iod = float(np.linalg.norm(kps[1] - kps[0]))
            c = (kps[0] + kps[1]) / 2 * 0.4 + kps[2] * 0.6
            cv2.ellipse(m, (int(c[0]), int(c[1])), (int(iod * 1.1), int(iod * 1.45)), 0, 0, 360, 1, -1)
        return m

    def _light(self, img, kps, lm68):
        m = self._face_hull(img.shape, kps, lm68).astype(bool)
        if m.sum() < 50:
            return None
        return img[m].astype(np.float32).mean(0)

    def apply(self, out, orig, kps, lm68, state, alpha=1.0):
        from swap import yaw_of
        S, _ = cv2.estimateAffinePartial2D(self.kps, kps.astype(np.float32))
        if S is None:
            return out
        iod = float(np.linalg.norm(kps[1] - kps[0])) + 1e-3
        if state is not None:  # 貼る位置をコマ間でなめらかに（小さな揺れは抑え、大きく動いた時はすぐ追いかける）
            prev = state.get("hs_S")
            if prev is not None:
                move = float(np.linalg.norm(S[:, 2] - prev[:, 2])) / iod
                w = float(np.clip(0.25 + move * 3.0, 0.25, 1.0))
                S = prev * (1 - w) + S * w
            state["hs_S"] = S
        # 顔の向きが見本コマから大きく変わると貼った髪がずれるので、その分だけ弱める
        a = alpha * float(np.clip(1.0 - (abs(yaw_of(kps) - self.yaw) - 0.15) / 0.35, 0.0, 1.0))
        if state is not None:
            a = state.get("hs_a", a) * 0.7 + a * 0.3
            state["hs_a"] = a
        if a < 0.02:
            return out
        h, w = out.shape[:2]
        W = cv2.warpAffine(self.content, S, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        R = cv2.warpAffine(self.region, S, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        face = cv2.GaussianBlur(self._face_hull(out.shape, kps, lm68).astype(np.float32), (0, 0), iod * 0.08)
        R = R * (1.0 - face) * a
        # 明るさ・色をこのコマに合わせる（見本コマとの差の分だけ。コマ間でなめらか）
        cur = self._light(orig, kps, lm68)
        if cur is not None and self.light is not None:
            g = np.clip(cur / np.maximum(self.light, 1.0), 0.75, 1.33)
            if state is not None:
                g = state.get("hs_g", g) * 0.8 + g * 0.2
                state["hs_g"] = g
            W = W * g[None, None, :]
        R = R[..., None]
        return (out.astype(np.float32) * (1 - R) + W * R).clip(0, 255).astype(np.uint8)
