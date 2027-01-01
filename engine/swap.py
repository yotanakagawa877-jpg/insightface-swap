"""InsightFace（inswapper_128）で顔を入れ替える処理の本体（v2）。

画質を上げるためにしていること
- 高精細モード: 顔を 256px で切り出し、4 つに分けて inswapper にかけてつなぐ（128px より細かい）
- 遮蔽物を残す: XSeg（2モデル）で「顔の前にある物」（食べ物・手・コップ・髪など）を見つけ、そこは元の映像のまま
- 口の中を残す: 顔パーツ分け（BiSeNet）と 68 点ランドマークで口の中を見つけ、舌・歯・食べ物は元の映像のまま
- 向きが変わってもブレない: 68 点ランドマークで目・鼻・口の位置を正確に取り、One Euro フィルタで時間方向になめらかに
- 一瞬見失っても途切れない: 顔の周りだけ感度を上げて探し直し、それでもだめなら数コマかけてなめらかに戻す
- 色合わせ: 入れ替えた顔の明るさ・色味を元の肌に寄せる
- 仕上げ: GFPGAN で顔をくっきり（ここでも遮蔽物と口の中はよける）
"""
import io
import base64
import json
import os
import struct
import subprocess
import time

import cv2
import numpy as np

MODEL_DIR = os.environ.get("FS_MODEL_DIR", os.path.expanduser("~/fs_models"))
ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download"
MODELS = {"inswapper_128.onnx": "models-3.0.0", "gfpgan_1.4.onnx": "models-3.0.0", "2dfan4.onnx": "models-3.0.0",
          "bisenet_resnet_34.onnx": "models-3.0.0", "xseg_1.onnx": "models-3.1.0", "xseg_3.onnx": "models-3.2.0",
          # 表情の合わせ直し（LivePortrait, MIT）
          "live_portrait_feature_extractor.onnx": "models-3.0.0", "live_portrait_motion_extractor.onnx": "models-3.0.0",
          "live_portrait_generator.onnx": "models-3.0.0",
          # 256px で作る新しい入れ替えモデル（試験中）
          "hyperswap_1a_256.onnx": "models-3.3.0",
          "hyperswap_1b_256.onnx": "models-3.3.0", "hyperswap_1c_256.onnx": "models-3.3.0",
          # 目・口の位置を細かく取る（2dfan4 と平均して、目の点のガタつきを減らす。MIT・軽い）
          "hrffa.onnx": "models-3.9.0",
          # 顔の補正（GFPGAN の代わりに選べる。元の顔をどれだけ保つかを調整でき、濃いまつげを描き足しにくい）
          "codeformer.onnx": "models-3.0.0", "gpen_bfr_512.onnx": "models-3.0.0",
          # 2 台目の「似ている度」判定（OpenCV の SFace。ArcFace とは別系統の顔認証 AI）
          "face_recognition_sface_2021dec.onnx":
              "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"}
ANALYSIS_VER = 6
HYPER = {"hyperswap": "hyperswap_1a_256.onnx", "hyperswap_1b": "hyperswap_1b_256.onnx", "hyperswap_1c": "hyperswap_1c_256.onnx"}
  # 本人写真の分析の中身が変わったら上げる（保存済みプロフィールを分析し直す）
# LivePortrait の表情の値の範囲（これを超えると顔が崩れる）
LP_EXP_MIN = np.array([[-2.88067125e-02, -8.12731311e-02, -1.70541159e-03], [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
    [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04], [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
    [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04], [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
    [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06], [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
    [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05], [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
    [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02], [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
    [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05], [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
    [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05], [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
    [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04], [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
    [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04], [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
    [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02]], np.float32)[None]
LP_EXP_MAX = np.array([[4.46682945e-02, 7.08772913e-02, 4.08344204e-04], [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
    [3.02363783e-02, 4.45043296e-02, 1.28298725e-05], [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
    [4.45670523e-02, 3.97259220e-02, 7.10966764e-04], [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
    [1.61131397e-02, 2.92906128e-02, 3.44733417e-06], [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
    [2.85718683e-03, 8.32320191e-03, 2.39314613e-04], [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
    [4.90833223e-02, 3.43903080e-02, 3.22353356e-02], [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
    [8.75749043e-04, 6.82212645e-03, 2.76097053e-05], [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
    [2.01714113e-02, 4.90544215e-02, 2.34028921e-05], [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
    [2.22457591e-02, 1.21796541e-02, 1.56396593e-04], [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
    [1.83460284e-02, 1.61141958e-02, 2.87440169e-04], [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
    [2.17450950e-02, 8.66811201e-02, 3.34241726e-02]], np.float32)[None]
# 選ばれた時だけ使うモデル（サーバー用イメージには入れず、必要な時に読み込む＝毎回の起動が軽い）
OPTIONAL_MODELS = {"live_portrait_feature_extractor.onnx", "live_portrait_motion_extractor.onnx",
                   "live_portrait_generator.onnx", "hyperswap_1a_256.onnx", "codeformer.onnx",
                   "hyperswap_1b_256.onnx", "hyperswap_1c_256.onnx"}
CORE_MODELS = [n for n in MODELS if n not in OPTIONAL_MODELS]
# 処理の段階ごとの時間（秒の合計）。記録するだけで処理は増えない
PROF = {}


def lap(name, t0):
    t = time.time()
    PROF[name] = PROF.get(name, 0.0) + (t - t0)
    return t


MAGIC = b"FSW1"
PBKDF2_ITER = 250_000
MAX_VIDEO_SEC = 180

TPL = {  # 顔をそろえる位置（両目・鼻・口の両端、1 辺を 1 とした比率）
    "arcface": np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                         [0.38710391, 0.72160547], [0.61507734, 0.72034453]], np.float32),
    "ffhq": np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                      [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float32),
}
# 頭全体（髪・おでこ・あご）が入る並べ方: 顔を半分の大きさにして、上に髪の余白を多めに
# （長い髪の肩あたりまで入るよう、顔を 0.42 倍にして下にも余白を取る）
TPL["head"] = TPL["arcface"] * 0.42 + np.array([0.29, 0.24], np.float32)
HEAD = 512
HEAD_IOD = float((TPL["head"][1, 0] - TPL["head"][0, 0]) * HEAD)  # 頭の切り抜きでの両目の間隔（約 70px）
HEAD_EYE_Y = float(TPL["head"][:2, 1].mean() * HEAD)
FACE_PARTS = [1, 2, 3, 4, 5, 6, 10, 12, 13]  # BiSeNet: 肌・眉・目・眼鏡・鼻・唇（11=口の中 は入れない）


# ================================================================ 暗号化と入れ物
def _key(password, salt):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return PBKDF2HMAC(hashes.SHA256(), 32, salt, PBKDF2_ITER).derive(password.encode("utf-8"))


def decrypt(data, password):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if data[:4] != MAGIC:
        raise ValueError("ファイルの形式が違います")
    try:
        return AESGCM(_key(password, data[4:20])).decrypt(data[20:32], data[32:], None)
    except Exception:
        raise ValueError("パスワードが違います（ページと Secrets の FS_PASSWORD を同じにしてください）")


def encrypt(plain, password):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    return MAGIC + salt + iv + AESGCM(_key(password, salt)).encrypt(iv, plain, None)


def unpack(plain):
    n = struct.unpack(">I", plain[:4])[0]
    head = json.loads(plain[4:4 + n].decode("utf-8"))
    pos, files = 4 + n, []
    for f in head["files"]:
        files.append((f, plain[pos:pos + f["size"]]))
        pos += f["size"]
    return head, files


def pack(head, blobs):
    head = dict(head)
    head["files"] = [dict(meta, size=len(b)) for meta, b in blobs]
    h = json.dumps(head, ensure_ascii=False).encode("utf-8")
    return struct.pack(">I", len(h)) + h + b"".join(b for _, b in blobs)


def input_parts(job_dir):
    single = os.path.join(job_dir, "input.bin")
    if os.path.exists(single):
        return [single]
    return sorted(os.path.join(job_dir, n) for n in os.listdir(job_dir) if n.startswith("input.") and n[6:].isdigit())


def load_job(job_dir, password):
    data = b"".join(open(p, "rb").read() for p in input_parts(job_dir))
    head, files = unpack(decrypt(data, password))
    opts = head.get("opts", {})
    pairs = [(read_image(b), photo_date(b), b) for m, b in files if m["role"] == "source"]
    sources = [im for im, _, _ in pairs if im is not None]
    opts["_dates"] = [d for im, d, _ in pairs if im is not None]
    opts["_raw"] = [b for im, _, b in pairs if im is not None]  # プロフィールに保存する用（元の写真）
    target = next(((m, b) for m, b in files if m["role"] == "target"), None)
    if target is None and opts.get("target_ref"):  # 保存済みの入れ替え先
        target = load_target(os.path.dirname(os.path.dirname(os.path.abspath(job_dir))), opts["target_ref"], password)
    if (not sources and not opts.get("profile")) or target is None:
        raise ValueError("本人の写真と入れ替え先の両方が必要です")
    return opts, sources, target


def target_dir(root, tid):
    if not tid or not all(c.isalnum() or c in "-_" for c in tid):
        raise ValueError("保存した入れ替え先の名前が不正です")
    return os.path.join(root, "targets", tid)


def load_target(root, tid, password):
    """保存済みの入れ替え先（暗号化して 20MB ずつに分けて保存）を読み込む"""
    d = target_dir(root, tid)
    parts = sorted(p for p in (os.listdir(d) if os.path.isdir(d) else []) if p.startswith("media."))
    if not parts:
        raise ValueError("保存した入れ替え先が見つかりません（削除されたかも）")
    data = b"".join(open(os.path.join(d, p), "rb").read() for p in parts)
    _, files = unpack(decrypt(data, password))
    return files[0]


def save_target(root, tid, target, password, chunk=20 * 1024 * 1024):
    d = target_dir(root, tid)
    os.makedirs(d, exist_ok=True)
    meta, data = target
    enc = encrypt(pack({"kind": "target"}, [(dict(meta, role="target"), data)]), password)
    for p in os.listdir(d):
        if p.startswith("media."):
            os.remove(os.path.join(d, p))
    for i in range(0, len(enc), chunk):
        with open(os.path.join(d, f"media.{i // chunk:03d}"), "wb") as f:
            f.write(enc[i:i + chunk])


def is_video(meta):
    return meta.get("type", "").startswith("video") or meta.get("name", "").lower().endswith((".mov", ".mp4", ".m4v"))


# ================================================================ 小さな道具
def ensure_model(name):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
        print("モデルをダウンロード中:", name, flush=True)
        src = MODELS[name]
        url = src if src.startswith("http") else f"{ASSETS}/{src}/{name}"
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", path, url], check=True)
    return path


class OneEuro:
    """One Euro Filter: 止まっている時は細かな揺れを強く消し、速く動く時は遅れずについていく"""
    def __init__(self, min_cutoff=1.0, beta=1.5, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _a(cutoff, dt):
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x, dt, scale):
        x = x / scale  # 顔の大きさで割ってから（大きい顔も小さい顔も同じ効き方に）
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
        else:
            dx = (x - self.x) / dt
            self.dx = self.dx + self._a(self.dc, dt) * (dx - self.dx)
            cutoff = self.mc + self.beta * np.abs(self.dx)
            self.x = self.x + self._a(cutoff, dt) * (x - self.x)
        return self.x * scale


TPL["lp"] = (TPL["ffhq"] - 0.5) * 0.72 + 0.5
TPL["arcface_out"] = (TPL["arcface"] - 0.5) * 0.78 + 0.5  # 外側用: 同じ並べ方で少し引く（おでこの上・あごの外まで入る）  # 動きを借りる方式用: 髪・頭まで入るように引いた並べ方


def align(frame, kps, tpl, size):
    M = cv2.estimateAffinePartial2D(kps.astype(np.float32), TPL[tpl] * size, method=cv2.LMEDS)[0]
    crop = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT_101)
    return crop, M


_box = {}


def box_mask(size, pad=0.06, blur=0.07):
    k = (size, pad, blur)
    if k not in _box:
        m = np.zeros((size, size), np.float32)
        p = max(int(size * pad), 1)
        m[p:size - p, p:size - p] = 1
        _box[k] = cv2.GaussianBlur(m, (0, 0), size * blur * 0.5)
    return _box[k]


def soft(m, sigma):
    """0/1 のマスクのふちを内側だけぼかす（はみ出さない）"""
    return (cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma).clip(0.5, 1) - 0.5) * 2


def paste(frame, crop, mask, M):
    """そろえた顔を元の位置に戻して合成。計算は顔の周りだけ"""
    h, w = frame.shape[:2]
    s = crop.shape[0]
    IM = cv2.invertAffineTransform(M)
    pts = cv2.transform(np.array([[[0, 0], [s, 0], [s, s], [0, s]]], np.float32), IM)[0]
    x1, y1 = np.floor(pts.min(0)).astype(int).clip(0, [w, h])
    x2, y2 = np.ceil(pts.max(0)).astype(int).clip(0, [w, h])
    if x2 <= x1 or y2 <= y1:
        return frame
    IM2 = IM.copy()
    IM2[:, 2] -= [x1, y1]
    size = (x2 - x1, y2 - y1)
    wc = cv2.warpAffine(crop.astype(np.float32), IM2, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    wm = cv2.warpAffine(mask.astype(np.float32), IM2, size, flags=cv2.INTER_LINEAR).clip(0, 1)[..., None]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (roi * (1 - wm) + wc * wm).clip(0, 255).astype(np.uint8)
    return frame


def paste_delta(frame, delta, mask, M):
    """そろえた顔の上で求めた「直す分」（delta）だけを元の位置に戻して足す。
    顔全体を貼り直さないので、縮小・拡大を往復した分のぼやけが出ない（ドアップで大事）"""
    h, w = frame.shape[:2]
    s = delta.shape[0]
    IM = cv2.invertAffineTransform(M)
    pts = cv2.transform(np.array([[[0, 0], [s, 0], [s, s], [0, s]]], np.float32), IM)[0]
    x1, y1 = np.floor(pts.min(0)).astype(int).clip(0, [w, h])
    x2, y2 = np.ceil(pts.max(0)).astype(int).clip(0, [w, h])
    if x2 <= x1 or y2 <= y1:
        return frame
    IM2 = IM.copy()
    IM2[:, 2] -= [x1, y1]
    size = (x2 - x1, y2 - y1)
    wd = cv2.warpAffine(delta.astype(np.float32), IM2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    wm = cv2.warpAffine(mask.astype(np.float32), IM2, size, flags=cv2.INTER_LINEAR).clip(0, 1)[..., None]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (roi + wd * wm).clip(0, 255).astype(np.uint8)
    return frame


def color_match(fake, real, mask, strength=0.6, state=None):
    """入れ替えた顔の明るさ・色味を、元の顔の肌に寄せる（Lab の平均と幅）。
    state を渡すと補正量をコマ間でなめらかにする（動画で色がちらつかない）"""
    m = mask > 0.5
    if m.sum() < 200:
        return fake
    f = cv2.cvtColor(np.clip(fake, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(np.clip(real, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    prm = []
    for c in range(3):
        fm, fs = f[..., c][m].mean(), f[..., c][m].std() + 1e-3
        rm, rs = r[..., c][m].mean(), r[..., c][m].std() + 1e-3
        prm.append([fm, rm, float(np.clip(rs / fs, 0.8, 1.25)) if c == 0 else 1.0])
    prm = np.array(prm, np.float32)
    if state is not None:
        if "color" in state:
            prm = state["color"] * 0.7 + prm * 0.3
        state["color"] = prm
    for c, (fm, rm, ratio) in enumerate(prm):
        adj = (f[..., c] - fm) * ratio + rm
        f[..., c] = f[..., c] + (adj - f[..., c]) * strength
    return cv2.cvtColor(f.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


def pyr_blend(fg, bg, mask, levels=5):
    """ラプラシアンピラミッド合成: 明るさ・色の差は広くなめらかに、細部の境目はくっきり。
    輪郭・生え際・あご下に継ぎ目が出にくい"""
    ga, gb, gm = [fg.astype(np.float32)], [bg.astype(np.float32)], [mask.astype(np.float32)]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1])); gb.append(cv2.pyrDown(gb[-1])); gm.append(cv2.pyrDown(gm[-1]))
    up = lambda x, ref: cv2.pyrUp(x, dstsize=(ref.shape[1], ref.shape[0]))
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1 - gm[-1][..., None])
    for i in range(levels - 1, -1, -1):
        la, lb = ga[i] - up(ga[i + 1], ga[i]), gb[i] - up(gb[i + 1], gb[i])
        out = up(out, ga[i]) + la * gm[i][..., None] + lb * (1 - gm[i][..., None])
    return out.clip(0, 255)


def _sharpness(gray, mask):
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    m = mask > 0.5
    return float(lap[m].var()) if m.sum() > 200 else 0.0


def match_blur(fake, real, mask, state=None):
    """元の顔のボケ・ブレ具合に合わせて、入れ替えた顔をぼかす（顔だけくっきりした「貼り付け感」を消す）"""
    small = 256
    sc = small / fake.shape[0]
    fg = cv2.cvtColor(cv2.resize(np.clip(fake, 0, 255).astype(np.uint8), (small, small)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    rg = cv2.cvtColor(cv2.resize(np.clip(real, 0, 255).astype(np.uint8), (small, small)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ms = cv2.resize(mask.astype(np.float32), (small, small))
    target = _sharpness(rg, ms)
    if target <= 0:
        return fake
    best, best_d = 0.0, abs(np.log(_sharpness(fg, ms) + 1) - np.log(target + 1))
    for sg in (0.5, 0.8, 1.2, 1.7, 2.4):
        d = abs(np.log(_sharpness(cv2.GaussianBlur(fg, (0, 0), sg), ms) + 1) - np.log(target + 1))
        if d < best_d:
            best, best_d = sg, d
    if state is not None:
        best = state.get("blur", best) * 0.7 + best * 0.3
        state["blur"] = best
    sigma = best / sc
    return cv2.GaussianBlur(fake, (0, 0), sigma) if sigma > 0.4 else fake


def _noise(gray, mask):
    r = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    m = mask > 0.5
    if m.sum() < 200:
        return 0.0
    v = r[m]
    return float(np.median(np.abs(v - np.median(v))) * 1.4826)


def match_noise(out, real, mask, strength=1.0):
    """暗い動画のザラつき・圧縮ノイズを、入れ替えた顔にも同じだけ乗せる（顔だけきれいすぎる違和感を消す）"""
    og = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    rg = cv2.cvtColor(np.clip(real, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    add = np.sqrt(max(_noise(rg, mask) ** 2 - _noise(og, mask) ** 2, 0.0)) * strength
    if add < 0.4:
        return out
    n = cv2.GaussianBlur(np.random.normal(0, 1, out.shape[:2]).astype(np.float32), (0, 0), 0.6)
    n *= add / (n.std() + 1e-6)
    return out + (n * mask)[..., None]


def surface_mask(real, skin, strict=False):
    """顔の肌の上に付いている物（水滴・汗・濡れたツヤ・クリーム・ソース・食べかす・塗料など）を見つける。
    肌の色から大きく外れた色の部分と、肌の上の小さな粒・筋状の明暗（水滴のハイライトなど）を拾う。
    毛穴のような細かすぎるものは拾わない。見つけた所は元の映像のままにする"""
    T = real.shape[0]
    # 肌の内側だけを見る（髪・目鼻口との境目の影を拾わない）
    m = cv2.erode((skin > 0.8).astype(np.uint8), np.ones((int(T / 40),) * 2, np.uint8)) > 0
    if m.sum() < 500:
        return np.zeros(skin.shape, np.float32)
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    # 1) 肌色から外れた色（白いクリーム・赤いソース・泥・塗料など）
    ca, cb = np.median(A[m]), np.median(B[m])
    dev = np.sqrt((A - ca) ** 2 + (B - cb) ** 2)
    d = dev[m]
    color = dev > max(20.0 if strict else 14.0, float(np.median(d) + (10 if strict else 7) * np.median(np.abs(d - np.median(d))) * 1.4826))
    # 2) 肌の上の粒・筋（水滴・汗の玉・光る濡れ跡）: 周りより急に明るい/暗い所
    res = L - cv2.GaussianBlur(L, (0, 0), T / 60)
    r = res[m]
    mad = float(np.median(np.abs(r - np.median(r))) * 1.4826) + 1e-3
    # 厳しめ: ほくろ・ひげ・しわ・照明の明暗の境目まで「付いた物」と見なして元に戻していたので、はっきりした物だけに
    blob = np.abs(res) > (max(14.0, 9.0 * mad) if strict else max(9.0, 6.0 * mad))
    # 3) 白っぽく光る所（水・汗・油のツヤ）: 肌の明るさの上位からさらに飛び出た所
    shine = (L > np.percentile(L[m], 99.5) + 8) & (res > 4 * mad)
    cand = ((color | blob | shine) & m).astype(np.uint8)
    k = max(int(T / 170), 2)  # 毛穴・細かなきめは消す
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((k * 2, k * 2), np.uint8))
    if cand.mean() > (0.12 if strict else 0.35):  # 顔の大半が引っかかる時は照明のせいなので使わない
        return np.zeros(skin.shape, np.float32)
    out = cv2.dilate(cand, np.ones((k, k), np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(out, (0, 0), max(T / 220, 1.0)).clip(0, 1)


def orig_show(orig, out, lm):
    """元の映像のまま残っている割合（%）: おでこ（眉の上）・輪郭（あごの線のまわり）・目元。
    入れ替えた所は色や細部が必ず少し変わるので、差がとても小さい画素を「元のまま」とみなす"""
    h, w = orig.shape[:2]
    lm = lm.astype(np.float32)
    face_h = float(np.linalg.norm(lm[8] - lm[27])) + 1e-6
    x0, y0 = np.floor(np.maximum(lm.min(0) - face_h * 0.7, 0)).astype(int)
    x1, y1 = np.ceil(np.minimum(lm.max(0) + face_h * 0.2, [w - 1, h - 1])).astype(int)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return {}
    o = orig[y0:y1, x0:x1].astype(np.int16); q = out[y0:y1, x0:x1].astype(np.int16)
    same = (np.abs(o - q).max(2) <= 3)
    L = lm - [x0, y0]
    up = np.array([0, -face_h * 0.45], np.float32)
    fore = np.zeros(same.shape, np.uint8)
    cv2.fillPoly(fore, [np.concatenate([L[17:27], (L[17:27] + up)[::-1]]).astype(np.int32)], 1)
    jaw = np.zeros(same.shape, np.uint8)
    cv2.polylines(jaw, [L[0:17].astype(np.int32)], False, 1, max(2, int(face_h * 0.08)))
    eye = np.zeros(same.shape, np.uint8)
    for a_ in (36, 42):
        c = L[a_:a_ + 6].mean(0); r = max(2, int(np.linalg.norm(L[a_ + 3] - L[a_]) * 0.8))
        cv2.circle(eye, tuple(int(v) for v in c), r, 1, -1)
    pct = lambda m: round(100 * float(same[m > 0].mean())) if (m > 0).sum() > 20 else None
    return {k: v for k, v in (("keep_fore", pct(fore)), ("keep_jaw", pct(jaw)), ("keep_eye", pct(eye))) if v is not None}


def eye_open_ratio(pts):
    """目の開き具合（縦÷横）。開いている 0.25〜0.35、まばたき・伏し目で 0.1 以下"""
    w = float(np.linalg.norm(pts[3] - pts[0])) + 1e-6
    return (float(np.linalg.norm(pts[1] - pts[5])) + float(np.linalg.norm(pts[2] - pts[4]))) / (2 * w)


def restore_eyes(frame, orig, lm, strength=0.85, lm_swapped=None, state=None, gaze=False, closed_style="orig"):
    """目の自然さを元の動画に合わせる。2 つのやり方を、目の開き具合ではっきり切り替える
    （半分ずつ重ねると、まぶた・黒目・二重のシワが二重に透けて見えるため）
    - 開いている時: 目の中（白目・黒目）だけ元のまま → 目線が一致。入れ替えた顔のまぶたの内側にだけ置く
    - 半目・まばたき・伏し目の時: 入れ替え AI はここが苦手なので、まぶた・二重のシワ・まつげ・目の下まで
      目元を丸ごと元の映像にする（元の目元と入れ替えた目元の両方を覆う広さで、シワが二重にならない）
    切り替えはゆるみ（ヒステリシス）をつけて、半目が続いても行ったり来たりしない。切り替わりは 3 コマで滑らかに"""
    if lm is None:
        return frame
    h, w = frame.shape[:2]
    L, R = list(range(36, 42)), list(range(42, 48))
    ears = [eye_open_ratio(lm[idx].astype(np.float32)) for idx in (L, R)]
    ear = float(np.mean(ears))  # 左右で同じ判定（片目だけ違う処理にならない）
    if state is not None:
        ear = state.get("ear", ear) * 0.5 + ear * 0.5
        state["ear"] = ear
        # その人のふだんの「しっかり開いた目」の大きさを覚えておき、それと比べて判定（目の形は人それぞれ）
        base = max(state.get("ear_base", ear) * 0.997, ear, 0.18)
        state["ear_base"] = base
        target = state.get("eye_target", 0.0)
        if ear < base * 0.78:
            target = 1.0      # 半目・まばたき・伏し目 → 目元ごと元に
        elif ear > base * 0.88:
            target = 0.0      # しっかり開いている → 目の中だけ元に
        state["eye_target"] = target
        mode = state.get("eye_mode", target)
        mode += float(np.clip(target - mode, -0.34, 0.34))
        state["eye_mode"] = mode
    else:
        mode = 1.0 if ear < 0.22 else 0.0
    if closed_style == "model":  # 閉じた目も入れ替え AI に任せる（元の人のまぶた・まつげを持ってこない）
        mode = 0.0
    for idx in (L, R):
        pts = lm[idx].astype(np.float32)
        width = float(np.linalg.norm(pts[3] - pts[0]))
        if width < 6:
            continue
        sp = lm_swapped[idx].astype(np.float32) if lm_swapped is not None else None
        allp = pts if sp is None else np.vstack([pts, sp])
        c = allp.mean(0)
        x1, y1 = np.floor(c - width * 1.3).astype(int).clip(0, [w, h])
        x2, y2 = np.ceil(c + width * 1.3).astype(int).clip(0, [w, h])
        if x2 <= x1 or y2 <= y1:
            continue
        off = np.array([x1, y1], np.float32)
        size = (y2 - y1, x2 - x1)
        m = np.zeros(size, np.float32)
        if gaze and mode < 0.999:  # （任意）目の中: 元の目の開口部 ∩ 入れ替えた顔の開口部（はみ出さない）
            inner = np.zeros(size, np.float32)
            cv2.fillPoly(inner, [np.round(pts - off).astype(np.int32)], 1.0)
            if sp is not None:
                si = np.zeros(size, np.float32)
                cv2.fillPoly(si, [np.round(sp - off).astype(np.int32)], 1.0)
                inner = inner * si
            k = max(int(width * 0.08), 1)
            inner = cv2.erode(inner, np.ones((k, k), np.uint8))
            inner = cv2.GaussianBlur(inner, (0, 0), max(width * 0.06, 0.8))
            m = np.maximum(m, inner * 0.85 * (1 - mode))
        inner = None
        if mode > 0.001:  # 目元: 元のまぶたの「形」を使う（閉じ具合・二重の線）。アイシャドウ・アイラインの濃さは持ってこない
            lid = np.zeros(size, np.float32)
            ang = float(np.degrees(np.arctan2(*(pts[3] - pts[0])[::-1])))
            for q in ([pts] if sp is None else [pts, sp]):
                cq = q.mean(0) - off
                cv2.ellipse(lid, (int(cq[0]), int(cq[1] - width * 0.12)), (int(width * 0.85), int(width * 0.62)),
                            ang, 0, 360, 1.0, -1)
            lid = np.clip(cv2.GaussianBlur(lid, (0, 0), max(width * 0.16, 1.0)) * 1.6, 0, 1)
            # 目の開き口とまつげの際（元と入れ替えの両方）だけは元の明るさをそのまま（ここが違うと二重に見える）
            inner = np.zeros(size, np.float32)
            for q in ([pts] if sp is None else [pts, sp]):
                cv2.fillPoly(inner, [np.round(q - off).astype(np.int32)], 1.0)
            k = max(int(width * 0.14), 1)
            inner = cv2.GaussianBlur(cv2.dilate(inner, np.ones((k, k), np.uint8)), (0, 0), max(width * 0.05, 0.8))
            m = np.maximum(m, lid * mode)
        if m.max() < 0.01:
            continue
        m = m[..., None] * min(1.0, strength / 0.85)
        roi = frame[y1:y2, x1:x2].astype(np.float32)
        src = orig[y1:y2, x1:x2].astype(np.float32)
        ring = (m[..., 0] > 0.05) & (m[..., 0] < 0.4)
        if ring.sum() > 30:  # 周りの肌の明るさに合わせてから（境目が出ない）
            src = src + (roi[ring].mean(0) - src[ring].mean(0)) * 0.8
        # 元から借りるのは「明るさ」（まぶたの形・閉じ具合）だけ。色（アイシャドウ・黒目の色）は入れ替えた顔のまま
        rl = cv2.cvtColor(np.clip(roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        sl = cv2.cvtColor(np.clip(src, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        if inner is not None:
            # 開き口・まつげの際: 元の明るさ。その外（まぶた・アイシャドウの所）: 入れ替えた顔の明るさ＋元の細い線（二重の線）だけ
            sig = max(width * 0.08, 0.8)
            hp = sl[..., 0] - cv2.GaussianBlur(sl[..., 0], (0, 0), sig)
            hp = np.clip(hp, -12, 12)  # 濃いアイラインの線は弱める
            lid_l = rl[..., 0] + hp * 0.7
            wi = np.clip(inner * mode, 0, 1) * (0.0 if closed_style == "lines" else 1.0)  # lines: 元からは二重・まぶたの線だけ
            want = sl[..., 0] * wi + lid_l * (1 - wi)
            rl[..., 0] = rl[..., 0] * (1 - m[..., 0]) + want * m[..., 0]
        else:
            rl[..., 0] = rl[..., 0] * (1 - m[..., 0]) + sl[..., 0] * m[..., 0]
        frame[y1:y2, x1:x2] = cv2.cvtColor(rl.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return frame


_dis = None


def dis_flow():
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    return _dis


def smooth_eyes(lm, state):
    """目と眉の点（17〜47）のコマごとの細かい揺れを消す。大きく動いた点（まばたき・目線）はそのまま使う"""
    if lm is None or state is None:
        return lm
    out = lm.astype(np.float32).copy()
    prev = state.get("lm_eye")
    if prev is not None and prev.shape == out.shape:
        iod = float(np.linalg.norm(out[36:42].mean(0) - out[42:48].mean(0))) + 1e-6
        d = np.linalg.norm(out[17:48] - prev[17:48], axis=1, keepdims=True) / iod
        a = np.clip(d / 0.05, 0.3, 1.0)
        out[17:48] = prev[17:48] + a * (out[17:48] - prev[17:48])
    state["lm_eye"] = out
    return out


def guided(I, p, r, eps):
    """ガイド付きフィルタ: マスク p のふちを、画像 I の明るさの境目（毛先など）に沿わせる"""
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mI, mp = box(I), box(p)
    cov = box(I * p) - mI * mp
    var = box(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a) * I + box(b)


def clean_eye_makeup(img, lm, strength=1.0):
    """目のまわりの濃い線（アイライン・跳ね上げ・まつ毛のメイク）を周りの肌で消す。
    入れ替え AI は元の顔のメイクを描き写すので、先に消してから入れ替える（本人の目元になりやすい）。
    目の開いた所（白目・黒目）と眉は消さない"""
    if lm is None or strength <= 0:
        return img
    out = img.copy()
    h, w_ = img.shape[:2]
    for idx, bidx in ((range(36, 42), range(17, 22)), (range(42, 48), range(22, 27))):
        pts = lm[list(idx)].astype(np.float32)
        wd = float(np.linalg.norm(pts[3] - pts[0]))
        if wd < 8:
            continue
        c = pts.mean(0)
        x0, y0 = np.floor(c - [wd * 1.9, wd * 1.3]).astype(int).clip(0, [w_, h])
        x1, y1 = np.ceil(c + [wd * 1.9, wd * 1.3]).astype(int).clip(0, [w_, h])
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        off = np.array([x0, y0], np.float32)
        roi = out[y0:y1, x0:x1]
        band = np.zeros(roi.shape[:2], np.uint8)
        cv2.ellipse(band, tuple(np.round(c - off).astype(int)), (int(wd * 1.65), int(wd * 0.95)), 0, 0, 360, 1, -1)
        brow = np.zeros_like(band)
        cv2.fillConvexPoly(brow, cv2.convexHull(np.round(lm[list(bidx)] - off).astype(np.int32)), 1)
        brow = cv2.dilate(brow, np.ones((max(3, int(wd * 0.18)) | 1,) * 2, np.uint8))
        opening = np.zeros_like(band)
        cv2.fillPoly(opening, [np.round(pts - off).astype(np.int32)], 1)
        k = max(1, int(wd * 0.06))
        opening = cv2.erode(opening, np.ones((k, k), np.uint8))
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        ks = max(5, int(wd * 0.28)) | 1
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
        sel = (band > 0) & (brow == 0) & (opening == 0)
        if sel.sum() < 20:
            continue
        thr = max(14.0, float(np.percentile(bh[sel], 70)))
        mk = (sel & (bh > thr)).astype(np.uint8)
        mk = cv2.dilate(mk, np.ones((3, 3), np.uint8))
        if mk.sum() < 5:
            continue
        fill = cv2.inpaint(roi, mk * 255, max(3, int(wd * 0.08)), cv2.INPAINT_TELEA)
        a_ = cv2.GaussianBlur(mk.astype(np.float32), (0, 0), max(0.8, wd * 0.02))[..., None] * strength
        out[y0:y1, x0:x1] = (roi * (1 - a_) + fill * a_).astype(np.uint8)
    return out


def sharpen_eyes(frame, orig, lm, alpha=1.0, state=None):
    """入れ替えた目元のくっきりさを、元の動画の目元と同じにそろえる（元よりぼやけている時だけ）"""
    if lm is None:
        return frame
    h, w = frame.shape[:2]
    for side, idx in enumerate((range(36, 42), range(42, 48))):
        pts = lm[list(idx)].astype(np.float32)
        wd = float(np.linalg.norm(pts[3] - pts[0]))
        if wd < 10:
            continue
        c = pts.mean(0)
        x1, y1 = np.floor(c - [wd * 1.1, wd * 0.9]).astype(int).clip(0, [w, h])
        x2, y2 = np.ceil(c + [wd * 1.1, wd * 0.9]).astype(int).clip(0, [w, h])
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        roi = frame[y1:y2, x1:x2].astype(np.float32)
        ref = orig[y1:y2, x1:x2].astype(np.float32)
        sig = max(wd * 0.035, 0.8)
        g = lambda a: cv2.cvtColor(a.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hf = lambda a: float((g(a) - cv2.GaussianBlur(g(a), (0, 0), sig)).std())
        mine, real = hf(roi), hf(ref)
        amt = float(np.clip(real / max(mine, 1e-6) - 1.0, 0, 1.2)) if mine > 0 and mine < real * 0.9 else 0.0
        if state is not None:  # 強さがコマごとに変わってチラつかないように
            k = f"sharp{side}"
            amt = state.get(k, amt) * 0.7 + amt * 0.3
            state[k] = amt
        if amt < 0.02:
            continue
        m = np.zeros((y2 - y1, x2 - x1), np.float32)
        cv2.ellipse(m, (int(c[0] - x1), int(c[1] - y1)), (int(wd * 0.8), int(wd * 0.55)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), wd * 0.15)[..., None] * alpha
        sharp = roi + amt * (roi - cv2.GaussianBlur(roi, (0, 0), sig))
        frame[y1:y2, x1:x2] = (roi * (1 - m) + sharp * m).clip(0, 255).astype(np.uint8)
    return frame


def keep_real_skin(fake, real, mask, detail=0.8, light=0.45):
    """AI っぽさを消す: 元の映像の「肌のきめ・毛穴・ツヤ（細かい明るさの変化）」と
    「光の当たり方・影（大きな明るさの変化）」を、入れ替えた顔の明るさに移す。色と顔立ちは入れ替えたまま"""
    size = fake.shape[0]
    f = cv2.cvtColor(np.clip(fake, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(real, cv2.COLOR_BGR2LAB).astype(np.float32)
    fl, rl = f[..., 0], r[..., 0]
    fine = max(size / 220, 1.0)  # 毛穴・きめ・細かなツヤだけ（目鼻立ちの線は含めない）
    wide = size / 6              # 光の向き・影・大きなツヤ（顔立ちの凹凸より広い範囲）
    f_fine, r_fine = cv2.GaussianBlur(fl, (0, 0), fine), cv2.GaussianBlur(rl, (0, 0), fine)
    f_wide, r_wide = cv2.GaussianBlur(fl, (0, 0), wide), cv2.GaussianBlur(rl, (0, 0), wide)
    mid = f_fine - f_wide                                   # 入れ替えた顔の立体感（目鼻立ち）はそのまま
    out = f_wide + (r_wide - f_wide) * light + mid + (rl - r_fine) * detail
    m = mask[..., None] if mask.ndim == 2 else mask
    f[..., 0] = fl + (out - fl) * m[..., 0]
    return cv2.cvtColor(f.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


def yaw_of(kps):
    """横向きの度合い（0=正面, 1 前後=真横に近い）"""
    eye_mid = (kps[0] + kps[1]) / 2
    iod = np.linalg.norm(kps[1] - kps[0]) + 1e-6
    return abs(float(np.dot(kps[2] - eye_mid, (kps[1] - kps[0]) / iod))) / iod


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6)


# ================================================================ エンジン
class Engine:
    def __init__(self, boost=2, occlusion=True, model="inswapper"):
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        from insightface.model_zoo import get_model
        ort.set_default_logger_severity(3)
        prov = ["CPUExecutionProvider"]
        S = lambda n: ort.InferenceSession(ensure_model(n), providers=prov)
        self.app = FaceAnalysis(name="buffalo_l", providers=prov,
                                allowed_modules=["detection", "recognition", "landmark_3d_68"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.5)
        self.det = self.app.models["detection"]
        self.rec = self.app.models["recognition"]
        self.lmk3d = self.app.models.get("landmark_3d_68")
        self.bank = None  # 本人写真の分析結果
        self.model = model
        if model in HYPER:  # 256px で作る（細部・本人らしさが上がる）
            self.swap_sess, self.emap, self.swap_px = S(HYPER[model]), None, 256
        else:
            sw = get_model(ensure_model("inswapper_128.onnx"), providers=prov)
            self.swap_sess, self.emap, self.swap_px = sw.session, sw.emap, 128
        self.sw_in = [i.name for i in self.swap_sess.get_inputs()]
        self._S, self._lp = S, None
        self.boost = boost
        self.lm68 = S("2dfan4.onnx")
        try:
            self.hrffa = S("hrffa.onnx")
        except Exception as e:  # 取れない時は 2dfan4 だけで
            print("hrffa skipped:", e, flush=True)
            self.hrffa = None
        self.parser = S("bisenet_resnet_34.onnx")
        self.occluders = [S("xseg_1.onnx"), S("xseg_3.onnx")] if occlusion else []
        self.gfpgan = S("gfpgan_1.4.onnx")
        self.g_in = self.gfpgan.get_inputs()[0].name

    # ---------- 見つける
    def detect(self, img, thresh=None):
        if thresh is not None:
            old, self.det.det_thresh = self.det.det_thresh, thresh
        try:
            bboxes, kpss = self.det.detect(img, max_num=0, metric="default")
        finally:
            if thresh is not None:
                self.det.det_thresh = old
        return [(b[:4].astype(np.float32), float(b[4]), k.astype(np.float32)) for b, k in zip(bboxes, kpss)]

    def detect_near(self, frame, bbox):
        """前のコマの顔の周りだけを切り出し、拡大・感度を上げて探し直す（下向き・横向き・手で一部隠れた時用）"""
        h, w = frame.shape[:2]
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        r = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.4
        x1, y1, x2, y2 = int(max(cx - r, 0)), int(max(cy - r, 0)), int(min(cx + r, w)), int(min(cy + r, h))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return []
        crop = frame[y1:y2, x1:x2]
        s = 480 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        out = []
        for b, sc, k in self.detect(crop, thresh=0.3):
            out.append((b / s + [x1, y1, x1, y1], sc, k / s + [x1, y1]))
        return out

    def embed(self, img, kps):
        from insightface.utils import face_align
        crop = face_align.norm_crop(img, landmark=kps, image_size=112)
        e = self.rec.get_feat(crop)[0]
        return e / np.linalg.norm(e)

    def landmarks68(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        scale = 195 / max(x2 - x1, y2 - y1, 1)
        tx, ty = (256 - np.array([x1 + x2, y1 + y2]) * scale) * 0.5
        M = np.array([[scale, 0, tx], [0, scale, ty]], np.float32)
        crop = cv2.warpAffine(frame, M, (256, 256), borderMode=cv2.BORDER_CONSTANT)
        if crop.mean() < 50:  # 暗い時は明るさを持ち上げてから
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(2.0).apply(lab[:, :, 0])
            crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        lm, hm = self.lm68.run(None, {"input": crop.transpose(2, 0, 1)[None].astype(np.float32) / 255.0})
        pts = cv2.transform((lm[0, :, :2] / 64 * 256)[None].astype(np.float32), cv2.invertAffineTransform(M))[0]
        score = float(np.interp(np.amax(hm, axis=(2, 3)).mean(), [0, 0.9], [0, 1]))
        if getattr(self, "hrffa", None) is not None and getattr(self, "use_hrffa", True) and score >= 0.3:
            # 2 つの AI の平均: それぞれのコマごとの細かな揺れが打ち消し合い、目の点が安定する（約 2 割）
            try:
                s2 = 256 / max(x2 - x1, y2 - y1, 1) / 1.7
                t2 = (256 - np.array([x1 + x2, y1 + y2]) * s2) * 0.5
                M2 = np.array([[s2, 0, t2[0]], [0, s2, t2[1]]], np.float32)
                c2 = cv2.warpAffine(frame, M2, (256, 256), borderMode=cv2.BORDER_CONSTANT)
                xx = ((c2[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
                p2 = self.hrffa.run(None, {"input": xx})[0].reshape(-1, 2) * 256
                p2 = cv2.transform(p2[None].astype(np.float32), cv2.invertAffineTransform(M2))[0]
                iod = float(np.linalg.norm(pts[36:42].mean(0) - pts[42:48].mean(0))) + 1e-6
                if float(np.linalg.norm(p2 - pts, axis=1).mean()) / iod < 0.08:  # 大きく食い違う時は使わない
                    pts = (pts + p2) * 0.5
            except Exception:
                pass
        return pts.astype(np.float32), score

    def landmarks3d(self, img, bbox):
        """InsightFace の 3D ランドマーク。下向き・横向きでも崩れにくい。顔の向き（上下・左右の角度）も返す"""
        if getattr(self, "lmk3d", None) is None:
            return None, None
        from insightface.app.common import Face
        f = Face(bbox=np.asarray(bbox, np.float32))
        pts = self.lmk3d.get(img, f)
        pose = f.get("pose")  # pitch(上下), yaw(左右), roll(傾き) の度
        return pts[:, :2].astype(np.float32), (None if pose is None else np.asarray(pose, np.float32))

    def best_landmarks(self, img, bbox):
        """2D（細かい）と 3D（向きに強い）を、向きと確かさで使い分ける → (68点, 確かさ, 向き)"""
        lm2, score = self.landmarks68(img, bbox)
        lm3, pose = self.landmarks3d(img, bbox)
        if lm3 is None:
            return lm2, score, None
        extreme = pose is not None and (abs(pose[1]) > 30 or pose[0] < -20)  # 大きく横・下を向いている
        if score < 0.45 or extreme:
            w = 1.0 if (score < 0.3 or extreme) else 0.5
            return (lm3 * w + lm2 * (1 - w)).astype(np.float32), max(score, 0.5), pose
        return lm2, score, pose

    @staticmethod
    def to5(p):
        return np.array([p[36:42].mean(0), p[42:48].mean(0), p[30], p[48], p[54]], np.float32)

    # ---------- 本人の顔
    def source_embedding(self, images, hair_ref=None, dates=None, extra=None):
        """本人写真を 1 枚ずつ徹底的に調べる:
        顔の大きさ・ピント（ボケ）・明るさ・顔の前の物（手・髪・マスクなど）・顔の向き・別人っぽさ を測り、
        使えない写真は外し、良い写真ほど重く使う。左右反転した顔の特徴も足して安定させる。
        向きごとの特徴も控えておき、動画の顔の向きに近い写真を重視して入れ替える"""
        items, report = [], []
        for n, img in enumerate(images, 1):
            r = self._analyze_source(img)
            r["no"] = n
            report.append(r)
            if r.get("emb") is not None:
                items.append(r)
        self.new_items = list(report)  # 今回の写真の分析（プロフィールに足す用）
        for j, d in enumerate(extra or [], len(images) + 1):  # 顔プロフィールに保存済みの写真（分析済みなので計算なし）
            r = item_from_json(d)
            if r.get("skip") == "ほかの写真と別人っぽい" or str(r.get("skip", "")).startswith("写りがとても悪い"):
                r.pop("skip")  # 別人・写りのチェックは全部の写真でやり直す（ほかの写真との比べ方なので）
            r["no"], r["saved"] = j, True
            report.append(r)
            if r.get("emb") is not None:
                items.append(r)
        if not items:
            raise ValueError("本人の写真から顔が見つかりませんでした（正面で明るい写真を選んでください）")
        E = np.array([it["emb"] for it in items])
        med = E.mean(0); med /= np.linalg.norm(med)
        for it in items:  # 別人・極端な写真を外す（2回: 平均を作り直して確認）
            it["sim"] = float(it["emb"] @ med)
        if len(items) >= 3:
            good = [it for it in items if it["sim"] >= 0.35] or items
            med = np.array([it["emb"] for it in good]).mean(0); med /= np.linalg.norm(med)
            for it in items:
                it["sim"] = float(it["emb"] @ med)
                if it["sim"] < 0.35:
                    it["skip"] = "ほかの写真と別人っぽい"
        use = [it for it in items if not it.get("skip")] or items
        if len(use) >= 4:  # 写りがとても悪い写真は外す（その向きの顔の基準を濁らせるため。ほかが十分ある時だけ）
            qm = float(np.median([it["q"] for it in use]))
            for it in use:
                if it["q"] < max(0.06, 0.3 * qm):
                    it["skip"] = "写りがとても悪い（ほかの写真で十分なので使わず）"
            use = [it for it in use if not it.get("skip")] or use
        W = np.array([it["q"] for it in use], np.float32)
        E = np.array([it["emb"] for it in use])
        g = (E * W[:, None]).sum(0); g /= np.linalg.norm(g)
        self.bank = {"global": g, "embs": E, "w": W,
                     "pose": np.array([it["pose"] if it["pose"] is not None else [0, 0, 0] for it in use], np.float32)}
        # 髪・輪郭は「おまけ」なので、ここで何かあっても入れ替え自体は止めない
        try:
            self.hair_ref = self._pick_hair(items, hair_ref, dates)
        except Exception as e:
            print("hair pick skipped:", e, flush=True)
            self.hair_ref = None
        try:
            jaws = [it["jaw"] for it in use if it.get("jaw") is not None]
            self.jaw_ref = np.median(np.array(jaws), 0).astype(np.float32) if jaws else None
        except Exception as e:
            print("contour ref skipped:", e, flush=True)
            self.jaw_ref = None
        pd = [(it["parts_d"], it["q"]) for it in use if it.get("parts_d") is not None]
        self.src_parts = (sum(d * q for d, q in pd) / sum(q for _, q in pd)) if pd else None
        l3s = [(it["lm3_n"], it["q"]) for it in use if it.get("lm3_n") is not None]
        if l3s:  # 写真ごとに向きをそろえてから平均（本人の顔の立体の形）
            ref = l3s[0][0]
            acc, wsum = np.zeros_like(ref), 0.0
            for L, q in l3s:
                s_, R_, t_ = umeyama(L[STABLE3], ref[STABLE3])
                acc += (s_ * (R_ @ L.T).T + t_) * q; wsum += q
            self.src_lm3 = (acc / wsum).astype(np.float32)
        else:
            self.src_lm3 = None
        ln = [(it["lm_n"], it["q"]) for it in use if it.get("lm_n") is not None]
        self.src_lm_n = (sum(d * q for d, q in ln) / sum(q for _, q in ln)) if ln else None
        sv = [(it["shape_v"], it["q"]) for it in use if it.get("shape_v") is not None]
        self.src_shape_v = (sum(d * q for d, q in sv) / sum(q for _, q in sv)) if sv else None
        sfs = [(it["sf"], it["q"]) for it in use if it.get("sf") is not None]
        if sfs:  # 2 台目の判定用の本人の特徴
            v = sum(f * q for f, q in sfs); self.sf_ref = v / (np.linalg.norm(v) + 1e-9)
            # 物差しの上限の目安: 本人の写真 1 枚を、ほかの写真から作った基準と比べた似ている度（本物どうしでも 100 にはならない）
            self.self_sf = None
            if len(sfs) >= 3:
                vals = []
                for i, (f, _) in enumerate(sfs):
                    rest = sum(g * q for j, (g, q) in enumerate(sfs) if j != i)
                    vals.append(float(np.asarray(f) @ (rest / (np.linalg.norm(rest) + 1e-9))) / (np.linalg.norm(f) + 1e-9))
                self.self_sf = round(100 * float(np.mean(vals)))
            es = [(np.asarray(it["emb"]), it["q"]) for it in use if it.get("emb") is not None]
            self.self_arc = None
            if len(es) >= 3:
                vals = []
                for i, (f, _) in enumerate(es):
                    rest = sum(g * q for j, (g, q) in enumerate(es) if j != i)
                    vals.append(float(f @ (rest / (np.linalg.norm(rest) + 1e-9))) / (np.linalg.norm(f) + 1e-9))
                self.self_arc = round(100 * float(np.mean(vals)))
        else:
            self.sf_ref = None
        self.source_report = [{"no": r["no"], "used": bool(r.get("emb") is not None and not r.get("skip")),
                               "saved": bool(r.get("saved")),
                               "hair": r.get("hair_note", ""),
                               "why": r.get("skip", ""), "quality": round(r.get("q", 0) * 100),
                               "yaw": None if r.get("pose") is None else round(float(r["pose"][1])),
                               "pitch": None if r.get("pose") is None else round(float(r["pose"][0]))}
                              for r in report]
        return g, len(use), len(report)

    def use_persona(self, deltas):
        """本人専用の入れ替え調整（HyperSwap 1a の「ずれ」）を足したモデルに差し替える"""
        import onnxruntime as ort
        import persona
        sess = ort.InferenceSession(persona.adjusted_model_bytes(ensure_model(persona.MODEL_FILE), deltas),
                                    providers=["CPUExecutionProvider"])
        if self.model == persona.MODEL_KEY:
            self.swap_sess = sess
        self._hyper = sess  # 目元・眉の 2 回目にも
        self.persona = True

    def outer_pass(self, frame, orig, kps, emb, k, main_m, MT, opts, state, alpha):
        """おでこの上・輪郭の外側: 少し引いた並べ方でもう一度入れ替え、
        最初の入れ替えが届かなかった「肌」の部分だけに貼る（髪・遮る物・背景には貼らない）"""
        T2 = 512
        oc2, M2 = align(orig, kps, "arcface_out", T2)
        c2, _ = align(orig, kps, "arcface_out", self.swap_px * k)
        hm0 = getattr(self, "_last_swap_mask", None)
        f2 = self.swap_crop(c2, emb, k)
        self._last_swap_mask = hm0
        f2 = cv2.resize(f2.astype(np.float32), (T2, T2), interpolation=cv2.INTER_CUBIC)
        seg2 = self.parts(oc2)
        skin2 = soft(np.isin(seg2, [1, 2, 3, 4, 5, 10, 12, 13]).astype(np.float32), T2 / 80)  # 肌・眉・鼻・唇（髪・耳・背景は除く）
        occ2 = self.occlusion(oc2)
        om = float(getattr(self, "_occ_min", 1.0))
        if om < 1.0:
            occ2 = np.clip(occ2 / om, 0, 1)
        hp = getattr(self, "_last_hairp", None)
        hair2 = np.zeros((T2, T2), np.float32) if hp is None else np.clip((cv2.resize(hp, (T2, T2)) - float(getattr(self, "_hair_t", 0.35))) / 0.3, 0, 1)
        # 最初の入れ替えで貼った所（ここは最初の結果を優先）を、引いた並べ方の座標に移す
        A = np.vstack([M2, [0, 0, 1]]) @ np.linalg.inv(np.vstack([MT, [0, 0, 1]]))
        main2 = cv2.warpAffine(main_m.astype(np.float32), A[:2], (T2, T2), flags=cv2.INTER_LINEAR)
        ring = skin2 * occ2 * (1 - hair2) * np.clip(1 - main2 * 1.2, 0, 1) * box_mask(T2, 0.03, 0.04)
        if state is not None:  # ふちがちらつかないように
            pr = state.get("outer_m")
            if pr is not None and pr.shape == ring.shape:
                ring = 0.5 * ring + 0.5 * pr
            state["outer_m"] = ring
        if ring.max() < 0.05:
            return frame
        plain = soft((seg2 == 1).astype(np.float32), T2 / 80) * box_mask(T2)
        f2 = color_match(f2, oc2, plain, 0.8, None)
        return paste(frame, f2, ring * alpha, M2)  # 外側の帯だけに貼る

    def id_scores(self, crop, src_emb):
        """顔の位置をそろえた切り抜き（arcface の並べ方・正方形）の「本人らしさ」→ (ArcFace, SFace)"""
        from insightface.utils import face_align
        n = crop.shape[0]
        cache = self.__dict__.setdefault("_idM", {})
        if n not in cache:
            cache[n] = cv2.estimateAffinePartial2D((TPL["arcface"] * n).astype(np.float32),
                                                   face_align.arcface_dst.astype(np.float32))[0]
        c112 = cv2.warpAffine(np.clip(crop, 0, 255).astype(np.uint8), cache[n], (112, 112), borderValue=0)
        e = self.rec.get_feat(c112)[0]
        a = float(e @ src_emb / (np.linalg.norm(e) + 1e-9))
        sf = getattr(self, "sf_ref", None)
        if sf is None:
            return a, a
        v = self.sface().feature(c112).ravel().astype(np.float32)
        return a, float(v @ sf / (np.linalg.norm(v) + 1e-9))

    REFINE_STEPS = (0.0, 0.5, 1.0)

    def guarded_refine(self, fake, src_emb, opts, state):
        """本人専用モデルを「効かせる強さ」をコマごとに選ぶ（0・半分・全部）。
        判定は別系統の SFace を重く（ArcFace は学習の先生役なので甘く出る）。下がるなら使わない。
        動画では点を少しずつ平均し、強さもゆっくり変える（ちらつかない）"""
        top = float(opts.get("refine_strength", 1.0))
        d = self.refiner.delta(fake)
        sc = []
        for k in self.REFINE_STEPS:
            a, sf = self.id_scores(fake + d * (k * top), src_emb)
            sc.append(0.35 * a + 0.65 * sf)
        st = self.__dict__.setdefault("_rstats", {"n": 0, "applied": 0.0, "gain": 0.0, "on": 0})
        if state is None:
            best = int(np.argmax(sc))
            amt = self.REFINE_STEPS[best]
        else:
            ema = state.get("r_ema")
            ema = np.array(sc) if ema is None else ema * 0.85 + np.array(sc) * 0.15
            state["r_ema"] = ema
            cur = state.get("r_pick", 0)
            best = int(np.argmax(ema))
            if best != cur and ema[best] - ema[cur] > 0.002:  # ゆるみ（行ったり来たりしない）
                cur = best
            state["r_pick"] = cur
            target = self.REFINE_STEPS[cur]
            amt = state.get("r_amt", 0.0)
            amt += float(np.clip(target - amt, -0.1, 0.1))  # 1 コマで 0.1 ずつ変える
            state["r_amt"] = amt
        st["n"] += 1
        st["applied"] += amt
        st["on"] += int(amt > 0.05)
        st["gain"] += float(np.interp(amt, self.REFINE_STEPS, sc) - sc[0])
        return np.clip(fake + d * (amt * top), 0, 255)

    def sface(self):
        if getattr(self, "_sface", None) is None:
            self._sface = cv2.FaceRecognizerSF.create(ensure_model("face_recognition_sface_2021dec.onnx"), "")
        return self._sface

    def sf_feat(self, img, kps):
        from insightface.utils import face_align
        crop = face_align.norm_crop(img, landmark=kps, image_size=112)
        v = self.sface().feature(crop).ravel().astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def _analyze_source(self, img):
        res = {"emb": None, "pose": None, "q": 0.0}
        tries = [img]
        h, w = img.shape[:2]
        p = max(h, w) // 2  # 顔のアップすぎる写真・小さい写真は余白をつけて拡大して探し直す
        pad = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if max(pad.shape[:2]) < 640:
            sc = 640 / max(pad.shape[:2])
            pad = cv2.resize(pad, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        tries.append(pad)
        for im in tries:
            fs = self.detect(im)
            if fs:
                break
        if not fs:
            res["skip"] = "顔が見つからない"
            return res
        b, det_score, k = max(fs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
        size = float(min(b[2] - b[0], b[3] - b[1]))
        from insightface.utils import face_align
        crop = face_align.norm_crop(im, landmark=k, image_size=112)
        try:  # 顔の小さな見本（プロフィールのカード用。暗号化して保存）
            fc, _ = align(im, k, "ffhq", 128)
            ok, buf = cv2.imencode(".jpg", fc, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                res["thumb"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        except Exception:
            pass
        try:
            res["sf"] = self.sf_feat(im, k)
        except Exception as e:
            print("sface skipped:", e, flush=True)
        e1 = self.embed(im, k)
        e2 = self.rec.get_feat(crop[:, ::-1].copy())[0]; e2 /= np.linalg.norm(e2)  # 左右反転も足して安定
        emb = (e1 + e2); emb /= np.linalg.norm(emb)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        bright = float(gray[20:100, 20:92].mean())
        _, pose = self.landmarks3d(im, b)
        occ = 0.0
        if getattr(self, "occluders", None):
            c256, _ = align(im, k, "arcface", 256)
            vis = self.occlusion(c256)
            occ = 1.0 - float(vis[64:224, 48:208].mean())  # 顔の中心部が隠れている割合
        # 点数（0〜1）: 大きさ・ピント・明るさ・隠れ具合・正面度・検出の確かさ
        q_size = float(np.clip((size - 60) / 140, 0, 1))
        q_sharp = float(np.clip((np.log10(sharp + 1) - 1.3) / 1.0, 0, 1))
        q_bright = float(np.clip(1 - abs(bright - 125) / 100, 0, 1))
        q_occ = float(np.clip(1 - occ / 0.4, 0, 1))
        q_front = 1.0 if pose is None else float(np.clip(1 - (abs(pose[1]) / 60) ** 2 - (abs(pose[0]) / 50) ** 2, 0.2, 1))
        q = (0.25 + 0.75 * q_size) * (0.3 + 0.7 * q_sharp) * (0.5 + 0.5 * q_bright) * q_occ * q_front * min(1.0, det_score / 0.7)
        res.update(emb=emb, pose=pose, q=float(q))
        if pose is None or (abs(pose[1]) < 30 and abs(pose[0]) < 25):  # パーツの見た目・顔の形は正面に近い写真だけ
            try:
                res["parts_d"] = part_desc(im, k)
                from insightface.app.common import Face
                lm3 = self.lmk3d.get(im, Face(bbox=np.asarray(b[:4], np.float32)))
                sf_ = shape_features(lm3)
                res["shape_v"] = np.array([sf_[n_] for n_ in SHAPE_OUTLINE], np.float32)
                l3 = lm3.astype(np.float32)
                e3 = (l3[36:42].mean(0) + l3[42:48].mean(0)) / 2
                res["lm3_n"] = (l3 - e3) / (float(np.linalg.norm(l3[36:42, :2].mean(0) - l3[42:48, :2].mean(0))) + 1e-9)
                lm2, sc2 = self.landmarks68(im, b[:4])
                if sc2 >= 0.3:
                    res["lm_n"] = norm_lm(lm2.astype(np.float32))[0]
            except Exception as e:
                print("part features skipped:", e, flush=True)
        try:
            res.update(self._analyze_head(im, k, b, pose))
        except Exception as e:
            print("hair analysis skipped:", e, flush=True)
        if size < 40:
            res["skip"] = "顔が小さすぎる"
        elif occ > 0.4:
            res["skip"] = "顔の前に物があって隠れている"
        elif q_sharp < 0.05:
            res["skip"] = "ピントが合っていない（ぼやけている）"
        elif q < 0.03:
            res["skip"] = "写りが悪い（暗い・小さい・ぼやけ）"
        return res

    # ---------- 髪・おでこ・輪郭（頭全体）
    def head_parse(self, img, kps):
        crop, M = align(img, kps, "head", HEAD)
        seg = self.parts(crop)
        self._head_hairp = self._last_hairp
        return crop, M, seg

    @staticmethod
    def hair_stats(crop, seg):
        """髪と肌の色（Lab の中央値）。髪が少ない・帽子なら None"""
        hair = cv2.erode((seg == 17).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        skin = cv2.erode((seg == 1).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        need = 0.8 * HEAD_IOD * HEAD_IOD * (crop.shape[0] / HEAD) ** 2  # 顔の大きさに対して十分な量の髪・肌が写っているか
        if hair.sum() < need or skin.sum() < need:
            return None
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        h, sk = lab[hair], lab[skin]
        return {"hair": np.median(h, 0), "hair_sd": float(h[:, 0].std()), "skin": np.median(sk, 0)}

    @staticmethod
    def hairline(seg):
        """眉から生え際までの高さ（両目の間隔を 1 とした比）。前髪・生え際が見えない時は None"""
        x1, x2 = int(HEAD / 2 - HEAD_IOD * 0.45), int(HEAD / 2 + HEAD_IOD * 0.45)
        brow_rows = np.where(np.isin(seg[:, x1:x2], [2, 3]).any(1))[0]
        brow_y = float(np.median(brow_rows)) if len(brow_rows) else HEAD_EYE_Y - HEAD_IOD * 0.33
        # 前髪がおでこにかかっている（透ける前髪も含む）時は、生え際が見えないので測らない
        band = seg[int(max(brow_y - HEAD_IOD * 0.9, 0)):int(max(brow_y - HEAD_IOD * 0.12, 1)), x1:x2]
        if band.size and (band == 17).mean() > 0.12:
            return None, brow_y
        ys = []
        for x in range(x1, x2, 3):
            col = seg[:int(brow_y), x]
            y = int(brow_y) - 1
            while y > 0 and col[y] in (1, 2, 3):
                y -= 1
            if y > 0 and col[max(y - 2, 0):y + 1].tolist().count(17) >= 1:  # 肌の上が髪（帽子・背景ではない）
                ys.append(y)
        if len(ys) < 6:
            return None, brow_y
        return (brow_y - float(np.median(ys))) / HEAD_IOD, brow_y

    def _analyze_head(self, im, k, b, pose):
        out = {}
        crop, M, seg = self.head_parse(im, k)
        st = self.hair_stats(crop, seg)
        if st is not None:
            L = max(float(st["skin"][0]), 1.0)
            out["hair_desc"] = np.array([st["hair"][0] / L, st["hair"][1] - st["skin"][1], st["hair"][2] - st["skin"][2]], np.float32)
            fore, _ = self.hairline(seg)
            if fore is not None and (pose is None or (abs(pose[1]) < 25 and abs(pose[0]) < 20)):
                out["fore"] = fore
        if pose is None or abs(pose[1]) < 20:  # 輪郭は正面に近い写真だけ
            lm, sc = self.landmarks68(im, b[:4])
            if sc >= 0.4:
                out["jaw"] = cv2.transform(lm[None], M)[0][0:17]
        return out

    def _pick_hair(self, items, hair_ref=None, dates=None):
        """写真ごとに髪色が違う時: ★の写真 → 色が近い写真のグループで一番多い（同じくらいなら撮影日が新しい方）"""
        cands = [it for it in items if it.get("hair_desc") is not None and not it.get("skip")]
        for it in items:
            it["hair_note"] = "髪が写っていない（または帽子）" if it.get("hair_desc") is None else ""
        if not cands:
            return None
        star = next((it for it in cands if hair_ref and it["no"] == hair_ref), None)
        dist = lambda a, b: max(abs(a[0] - b[0]) / 0.12, np.hypot(a[1] - b[1], a[2] - b[2]) / 7.0)
        groups = []
        for it in sorted(cands, key=lambda x: -x["q"]):
            g = next((g for g in groups if dist(g[0]["hair_desc"], it["hair_desc"]) < 1), None)
            (g.append(it) if g else groups.append([it]))
        if star is not None:
            best = next(g for g in groups if any(x is star for x in g))
        else:
            groups.sort(key=lambda g: -sum(x["q"] for x in g))
            best = groups[0]
            if len(groups) > 1 and sum(x["q"] for x in groups[1]) >= 0.8 * sum(x["q"] for x in best) and dates:
                newest = lambda g: max((dates[x["no"] - 1] or 0) for x in g if x["no"] - 1 < len(dates))
                best = max(groups[:2], key=newest)
        for it in cands:
            in_best = any(x is it for x in best)  # 同じ写真かどうかは「同じもの」で比べる（中身の配列どうしは比べられない）
            it["hair_note"] = ("★髪の見本" if it is star else "髪の見本に使用") if in_best else "髪色がほかと違うため髪には不使用"
        w = np.array([x["q"] for x in best], np.float32) + 1e-6
        ref = {"desc": (np.array([x["hair_desc"] for x in best]) * w[:, None]).sum(0) / w.sum()}
        fores = [x["fore"] for x in ([star] if star is not None and "fore" in star else best) if "fore" in x]
        ref["fore"] = float(np.median(fores)) if fores else None
        return ref

    # 動画の 1 コマに反映
    def apply_head(self, frame, orig, kps, lm68, opts, alpha, state, pose):
        """髪色・生え際（おでこの広さ）・輪郭を本人に寄せる。
        分析は頭全体を 512px に縮めて行うが、加工は元の動画の解像度のまま（画質を落とさない）。
        背景は動かさない。食べる・口を開ける・すぼめる時、前髪がある時は形を変えない"""
        has_ref = getattr(self, "hair_ref", None) is not None
        color_on = has_ref and bool(opts.get("hair_color", False))
        line_on = has_ref and bool(opts.get("hairline", opts.get("hair_mode", "match") != "off"))
        hair_on = color_on or line_on
        jaw_ref = getattr(self, "jaw_ref", None)
        shape_on = opts.get("contour", 0) > 0 and jaw_ref is not None and lm68 is not None
        if not (hair_on or shape_on):
            return frame
        yaw = 0.0 if pose is None else abs(float(pose[1]))
        pitch = 0.0 if pose is None else abs(float(pose[0]))
        ocrop, M, seg = self.head_parse(orig, kps)
        iod = HEAD_IOD
        h, w = frame.shape[:2]
        # 頭の切り抜きが元の動画のどこに当たるか（この範囲だけを元の解像度で加工する）
        IM = cv2.invertAffineTransform(M)
        pts = cv2.transform(np.array([[[0, 0], [HEAD, 0], [HEAD, HEAD], [0, HEAD]]], np.float32), IM)[0]
        x1, y1 = np.floor(pts.min(0)).astype(int).clip(0, [w, h])
        x2, y2 = np.ceil(pts.max(0)).astype(int).clip(0, [w, h])
        if x2 - x1 < 8 or y2 - y1 < 8:
            return frame
        gy, gx = np.mgrid[y1:y2, x1:x2].astype(np.float32)
        cx = M[0, 0] * gx + M[0, 1] * gy + M[0, 2]  # 元の動画の各画素 → 頭の切り抜きの位置
        cy = M[1, 0] * gx + M[1, 1] * gy + M[1, 2]
        cx, cy = cx.astype(np.float32), cy.astype(np.float32)
        to_roi = lambda a, interp=cv2.INTER_LINEAR: cv2.remap(a, cx, cy, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        roi = frame[y1:y2, x1:x2].astype(np.float32)
        out = roi.copy()
        # 1) 髪の色（画素を動かさず、色だけを変える＝ぼやけない）
        if color_on:
            st = self.hair_stats(ocrop, seg)
            if st is not None:
                d = self.hair_ref["desc"]
                want = np.array([d[0] * st["skin"][0], st["skin"][1] + d[1], st["skin"][2] + d[2]], np.float32)
                cur = np.array(st["hair"], np.float32)
                prm = np.concatenate([want, cur])
                if state is not None:  # コマ間でなめらかに
                    if "hair_p" in state:
                        prm = state["hair_p"] * 0.85 + prm * 0.15
                    state["hair_p"] = prm
                want, cur = prm[:3], prm[3:]
                if np.abs(want - cur).max() > 4:
                    hp = self._head_hairp
                    core = (seg == 17).astype(np.uint8)
                    n, lab_id, stats, _ = cv2.connectedComponentsWithStats(core, 8)
                    if n > 1:  # 頭につながる大きな髪のかたまりの近くだけ（背景の見間違いを除く）
                        big = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:2]
                        core = np.isin(lab_id, big[stats[big, cv2.CC_STAT_AREA] > stats[big, cv2.CC_STAT_AREA].max() * 0.15]).astype(np.uint8)
                    near = cv2.dilate(core, np.ones((15, 15), np.uint8)).astype(np.float32)
                    hm = np.clip((hp - 0.1) / 0.5, 0, 1) * near  # 「髪らしさ」の度合いで塗る（明るい毛・前髪・毛先も）
                    if state is not None:  # 塗る範囲もコマ間でなめらかに（チラつき・まだらを防ぐ）
                        if "hair_m" in state and state["hair_m"].shape == hm.shape:
                            hm = state["hair_m"] * 0.5 + hm * 0.5
                        state["hair_m"] = hm
                    hm = to_roi(hm)
                    gray = cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                    r = max(2, int(round(abs(1.0 / M[0, 0]) * 3)))
                    hm = guided(gray, hm, r, 2e-3).clip(0, 1)  # 毛先のふちを元の絵に沿わせる
                    lab = cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
                    hairL = lab[..., 0][hm > 0.7]
                    if hairL.size > 50:  # 髪よりずっと明るい所（白い壁などの背景）だけは塗らない
                        top = float(np.percentile(hairL, 99)) + 20
                        hm = hm * np.clip(1 - (lab[..., 0] - top) / 20, 0, 1)
                    k_l = float(np.clip(np.sqrt((want[0] + 5) / (cur[0] + 5)), 0.6, 1.8))
                    new = lab.copy()
                    new[..., 0] = want[0] + (lab[..., 0] - cur[0]) * k_l
                    new[..., 1:] = want[1:] + (lab[..., 1:] - cur[1:]) * 0.6
                    rgb = cv2.cvtColor(new.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
                    a_ = (hm * 0.95 * alpha)[..., None]
                    out = out * (1 - a_) + rgb * a_
        # 2) 形の変更（生え際・輪郭）は、頭の切り抜きの上で「ずらし量」だけを計算し、元の解像度で 1 回だけ動かす
        D = np.zeros((HEAD, HEAD, 2), np.float32)  # 各点で「どこから画素を持ってくるか」のずれ（切り抜きの座標）
        head = cv2.dilate(np.isin(seg, [1, 2, 3, 10, 17]).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        head = cv2.GaussianBlur(head, (0, 0), iod * 0.06)  # 顔と髪の上だけ（背景は動かさない）
        if line_on and self.hair_ref.get("fore") and yaw < 30 and pitch < 20:
            fore, brow_y = self.hairline(seg)
            if fore is not None:
                if state is not None:
                    if "fore_t" in state and abs(fore - state["fore_t"]) > 0.25:
                        fore = state["fore_t"]  # 急に大きく変わる値は見間違いとして使わない
                    fore = state["fore_t"] * 0.85 + fore * 0.15 if "fore_t" in state else fore
                    state["fore_t"] = fore
                f = float(np.clip(self.hair_ref["fore"] / max(fore, 1e-3), 0.88, 1.12))
                f = 1 + (f - 1) * 0.7
                if abs(f - 1) > 0.02:
                    yh, yh2 = brow_y - fore * iod, brow_y - fore * iod * f
                    ys = np.arange(HEAD, dtype=np.float32)
                    src = ys.copy()
                    mid = (ys >= yh2) & (ys < brow_y)
                    src[mid] = brow_y - (brow_y - ys[mid]) / f
                    up = ys < yh2
                    t = np.clip((yh2 - ys[up]) / (1.5 * iod), 0, 1)
                    src[up] = ys[up] + (yh - yh2) * (1 - t) ** 2
                    xs = np.arange(HEAD, dtype=np.float32)
                    wx = np.exp(-((xs - HEAD / 2) / (iod * 1.15)) ** 4)
                    D[..., 1] += (src - ys)[:, None] * wx[None, :] * head
        if shape_on and yaw < 25 and pitch < 20:
            lm = cv2.transform(lm68[None], M)[0]
            jaw = lm[0:17]
            mw = np.linalg.norm(lm[54] - lm[48]) + 1e-6
            mouth_open = np.linalg.norm(lm[66] - lm[62]) / mw
            occ = getattr(self, "_last_occ", None)
            lower_occ = 0.0 if occ is None else 1.0 - float(occ[int(occ.shape[0] * 0.55):, int(occ.shape[1] * 0.2):int(occ.shape[1] * 0.8)].mean())
            pursed = mw / iod < 0.62  # 口をすぼめている
            k = 0.0 if (mouth_open > 0.12 or lower_occ > 0.06 or pursed) else opts.get("contour", 0) / 100.0
            k *= float(np.clip(1 - (yaw - 12) / 13, 0, 1))
            d = (jaw_ref - jaw) * k
            d[:, 1] = 0  # 上下（あごの長さ）は口の開きで変わるので動かさない。左右の幅だけ
            d[[0, 1, 15, 16]] *= 0.3  # こめかみ寄りは控えめ
            d *= np.clip(iod * 0.1 / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6), 0, 1)
            if state is not None:  # 急に変わらないように（口を開けた時はなめらかに戻る）
                d = state["ct_d"] * 0.8 + d * 0.2 if "ct_d" in state else d
                state["ct_d"] = d
            if np.abs(d).max() > 0.5:
                # あごの線の外側にも「動かない点」を置いて、ずれをあごのすぐ近くだけに閉じ込める
                c = lm[27:36].mean(0)
                outer = c + (jaw - c) * 1.35
                inner = c + (jaw - c) * 0.55
                P = np.concatenate([jaw + d, outer, inner, lm[17:68]]).astype(np.float32)
                Dp = np.concatenate([d, np.zeros((len(outer) + len(inner) + 51, 2), np.float32)])
                n = 64
                yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) * (HEAD / (n - 1))
                q = np.stack([xx.ravel(), yy.ravel()], 1)
                sig = iod * 0.18
                wgt = np.exp(-((q[:, None, :] - P[None]) ** 2).sum(2) / (2 * sig * sig))
                near = wgt.max(1, keepdims=True)
                flow = (wgt @ Dp) / (wgt.sum(1, keepdims=True) + 1e-9) * np.clip(near * 4, 0, 1)
                flow = cv2.resize(flow.reshape(n, n, 2), (HEAD, HEAD), interpolation=cv2.INTER_CUBIC)
                D -= flow
        if np.abs(D).max() > 0.3:
            Dr = to_roi(D)
            A_inv = np.linalg.inv(M[:, :2])  # 切り抜きのずれ → 元の動画でのずれ
            dfx = A_inv[0, 0] * Dr[..., 0] + A_inv[0, 1] * Dr[..., 1]
            dfy = A_inv[1, 0] * Dr[..., 0] + A_inv[1, 1] * Dr[..., 1]
            src_img = frame.astype(np.float32)
            src_img[y1:y2, x1:x2] = out
            out = cv2.remap(src_img, (gx + dfx * alpha).astype(np.float32), (gy + dfy * alpha).astype(np.float32),
                            cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        frame[y1:y2, x1:x2] = out.clip(0, 255).astype(np.uint8)
        return frame

    def pick_embedding(self, src_emb, pose, state=None):
        """動画の顔の向きに近い本人写真を重視した特徴（全体の平均と混ぜて安定させる）"""
        bank = self.bank
        if bank is None or pose is None or len(bank["embs"]) < 2:
            e = src_emb
        else:
            d2 = ((bank["pose"][:, 1] - pose[1]) / 20) ** 2 + ((bank["pose"][:, 0] - pose[0]) / 20) ** 2
            w = bank["w"] * np.exp(-d2)
            if w.sum() < 1e-6:
                e = src_emb
            else:
                pe = (bank["embs"] * w[:, None]).sum(0); pe /= np.linalg.norm(pe)
                e = 0.6 * bank["global"] + 0.4 * pe
                e /= np.linalg.norm(e)
        if state is not None:  # コマ間でなめらかに（顔がちらつかない）
            if "emb" in state:
                e = state["emb"] * 0.8 + e * 0.2
                e /= np.linalg.norm(e)
            state["emb"] = e
        return e

    # ---------- 入れ替え・マスク
    def hyper_swap(self, crop, src_emb):
        """hyperswap（256px×k）で入れ替え。目元・眉の 2 回目に使う（本人の目・眉に近く、細部がくっきり）。
        crop が 512px なら 1 画素おきに 4 枚に分けて 512px で作る（アップの時）"""
        if getattr(self, "_hyper", None) is None:
            self._hyper = self.swap_sess if self.emap is None else self._S("hyperswap_1a_256.onnx")
        e = (src_emb / np.linalg.norm(src_emb)).reshape(1, -1).astype(np.float32)
        k = max(1, crop.shape[0] // 256)
        s = crop.shape[0] // k
        tiles = crop.reshape(s, k, s, k, 3).transpose(1, 3, 0, 2, 4).reshape(k * k, s, s, 3)
        outs = []
        for t in tiles:
            x = ((t[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
            y = self._hyper.run(None, {"source": e, "target": x})[0]
            outs.append((y[0].transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)[:, :, ::-1] * 255)
        return np.stack(outs).reshape(k, k, s, s, 3).transpose(2, 0, 3, 1, 4).reshape(s * k, s * k, 3), None

    def swap_crop(self, crop, src_emb, k=None):
        """crop（モデルの大きさ×boost の正方形）を入れ替える。boost=2 なら 1 画素おきに 4 枚に分けてつなぐ"""
        k = k or self.boost
        s = crop.shape[0] // k
        hyper = self.emap is None
        if hyper:
            latent = (src_emb / np.linalg.norm(src_emb)).reshape(1, -1).astype(np.float32)
        else:
            latent = (src_emb.reshape(1, -1) @ self.emap).astype(np.float32)
            latent /= np.linalg.norm(latent)
        tiles = crop.reshape(s, k, s, k, 3).transpose(1, 3, 0, 2, 4).reshape(k * k, s, s, 3)
        outs, masks = [], []
        for t in tiles:
            x = t[:, :, ::-1].astype(np.float32) / 255.0
            if hyper:
                x = (x - 0.5) / 0.5
                r = self.swap_sess.run(None, {"source": latent, "target": x.transpose(2, 0, 1)[None].astype(np.float32)})
                y = r[0][0] * 0.5 + 0.5
                if len(r) > 1:
                    masks.append(r[1][0, 0])
            else:
                y = self.swap_sess.run(None, {self.sw_in[0]: x.transpose(2, 0, 1)[None], self.sw_in[1]: latent})[0][0]
            outs.append(y.transpose(1, 2, 0)[:, :, ::-1].clip(0, 1) * 255)
        self._last_swap_mask = np.mean(masks, 0) if masks else None  # hyperswap が出す「顔の範囲」
        return np.stack(outs).reshape(k, k, s, s, 3).transpose(2, 0, 3, 1, 4).reshape(s * k, s * k, 3)

    def occlusion(self, crop):
        """顔の前の物（食べ物・手・コップ・髪など）を 0、見えている顔を 1"""
        if not self.occluders:
            return np.ones(crop.shape[:2], np.float32)
        x = cv2.resize(crop, (256, 256))[None].astype(np.float32) / 255.0
        ms = [cv2.resize(o.run(None, {"input": x})[0][0, :, :, 0].clip(0, 1), crop.shape[:2][::-1]) for o in self.occluders]
        return soft(np.minimum.reduce(ms), crop.shape[0] / 100)

    def parts(self, crop):
        x = cv2.resize(crop, (512, 512))[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
        logit = self.parser.run(None, {"input": x})[0][0]
        seg = logit.argmax(0).astype(np.uint8)
        # 髪らしさ（0〜1）: 前髪・明るい毛・細い毛先も「どのくらい髪か」で扱う
        mx = logit.max(0)
        hp = np.exp(logit[17] - mx) / np.exp(logit - mx).sum(0)
        self._last_hairp = cv2.resize(hp.astype(np.float32), crop.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
        return cv2.resize(seg, crop.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def inner_mouth(lm68, M, size):
        """68 点の唇の内側。口が開いている時だけ"""
        pts = cv2.transform(lm68[60:68][None], M)[0]
        m = np.zeros((size, size), np.float32)
        width = np.linalg.norm(pts[4] - pts[0])
        if width < 1 or np.linalg.norm(pts[6] - pts[2]) / width < 0.08:
            return m
        cv2.fillPoly(m, [pts.astype(np.int32)], 1.0)
        m = cv2.dilate(m, np.ones((max(int(width * 0.08), 1),) * 2, np.uint8))
        return cv2.GaussianBlur(m, (0, 0), max(width * 0.05, 1)).clip(0, 1)

    def masks(self, crop, lm68, M, keep_mouth=True):
        """入れ替えてよい所 = 枠 × 遮蔽物でない × 顔のパーツ（口の中を除く）"""
        size = crop.shape[0]
        seg = self.parts(crop)
        self._last_seg = seg
        parts = soft(np.isin(seg, FACE_PARTS).astype(np.float32), size / 80)
        occ = self.occlusion(crop)
        om = float(getattr(self, "_occ_min", 1.0))  # 1 未満: 遮る物か曖昧な所（0.x〜1）は顔として扱う
        if om < 1.0:
            occ = np.clip(occ / om, 0, 1)
        osk = int(getattr(self, "_occ_skin", 0))
        if osk and lm68 is not None:
            # 遮る物の判定（XSeg）は、明るいおでこ・テカリ・影を「遮る物」と間違えることがある → 元の顔のおでこが残る。
            # 顔のパーツ判定（BiSeNet）が「肌」と言う所は、おでこ（眉より上）なら顔として扱う（2: 顔の肌すべて）
            sk = (seg == 1).astype(np.float32)
            if osk == 1:
                L = cv2.transform(lm68[None].astype(np.float32), M)[0]
                yy = np.arange(size, dtype=np.float32)[:, None] * np.ones((1, size), np.float32)
                sk = sk * np.clip((float(L[17:27, 1].min()) - yy) / (size / 40) + 1, 0, 1)
            occ = np.maximum(occ, cv2.GaussianBlur(sk, (0, 0), size / 150))
        if getattr(self, "_occ_parts", False):
            # 眉・目・鼻と判定された所は「遮る物」ではない（手や物は眉・目とは判定されない）→ 元の眉・目が残らない
            pm = np.isin(seg, (2, 3, 4, 5, 10)).astype(np.float32)
            occ = np.maximum(occ, cv2.GaussianBlur(cv2.erode(pm, np.ones((3, 3), np.uint8)), (0, 0), size / 150))
        self._last_occ = occ
        # 顔にかかった前髪・髪の毛は「顔の前の物」として元のまま残す（肌で塗りつぶさない）
        hp = getattr(self, "_last_hairp", None)
        ht = float(getattr(self, "_hair_t", 0.15))  # 髪とみなす確からしさ（低いと眉・暗い縁まで髪扱いになる）
        hair = np.zeros((size, size), np.float32) if hp is None else np.clip((hp - ht) / 0.3, 0, 1)
        hair = cv2.GaussianBlur(cv2.dilate(hair, np.ones((3, 3), np.uint8)), (0, 0), size / 400)
        self._last_hair = hair
        m = box_mask(size) * occ * parts * (1 - hair)
        mouth = np.zeros_like(m)
        if keep_mouth:
            mouth = np.maximum(soft((seg == 11).astype(np.float32), size / 120),
                               self.inner_mouth(lm68, M, size) if lm68 is not None else 0)
            m = m * (1 - mouth)
        if getattr(self, "_mouth_obj", True) and lm68 is not None:
            # 口に物をくわえている時: 入れ替え AI は口を閉じた形に描くので、物が唇に刺さったように見える。
            # 唇のまわりに「顔の部品でない物」があれば、口元（唇ごと）を元の映像のままにする
            L = cv2.transform(lm68[None].astype(np.float32), M)[0]
            zone = np.zeros((size, size), np.uint8)
            cv2.fillConvexPoly(zone, cv2.convexHull(L[48:60].astype(np.int32)), 1)
            zone = cv2.dilate(zone, np.ones((size // 20 | 1,) * 2, np.uint8))
            occz = cv2.resize(np.asarray(occ, np.float32), (size, size)) if np.ndim(occ) == 2 and occ.shape[0] != size else np.asarray(occ, np.float32) * np.ones((size, size), np.float32)
            # 唇の上の遮る物（XSeg）で、しかも唇の外（あご・頬の側）まで続いている物だけ＝くわえた物。
            # （話している口の中・歯・舌は唇の外まで続かないので対象外）
            lips = np.zeros_like(zone)
            cv2.fillConvexPoly(lips, cv2.convexHull(L[48:60].astype(np.int32)), 1)
            ring_ = (cv2.dilate(lips, np.ones((size // 10 | 1,) * 2, np.uint8)) > 0) & (lips == 0)
            occl = occz < 0.5
            frac_in = float((occl & (lips > 0)).sum()) / max(float(lips.sum()), 1.0)
            frac_out = float((occl & ring_).sum()) / max(float(ring_.sum()), 1.0)
            frac = min(frac_in, frac_out)
            flag = 1.0 if (frac_in > 0.08 and frac_out > 0.05) else 0.0
            prev = getattr(self, "_mobj_ema", 0.0)
            ema = prev * 0.6 + flag * 0.4
            self._mobj_ema = ema
            self._last_mouth_obj = frac
            if ema > 0.05:
                keep = soft(cv2.dilate(zone, np.ones((size // 25 | 1,) * 2, np.uint8)).astype(np.float32), size / 60) * min(1.0, ema * 1.5)
                mouth = np.maximum(mouth, keep)
                m = m * (1 - keep)
        return m, parts, mouth

    # ---------- 表情の合わせ直し（LivePortrait）
    def lp(self):
        if self._lp is None:
            self._lp = [self._S(f"live_portrait_{n}.onnx") for n in ("feature_extractor", "motion_extractor", "generator")]
        return self._lp

    # ---------- 動きを借りる方式（本人の写真を、入れ替え先の顔の向き・表情で動かして、頭ごと貼る）
    def set_reenact_source(self, images):
        """本人の写真から、動かす元に一番向いた 1 枚を選ぶ（正面・口を閉じている・大きい・ピントが合っている）"""
        from insightface.app.common import Face
        best = None
        for img in images:
            if img is None:
                continue
            fs = self.detect(img)
            if not fs:
                continue
            b, _, k = max(fs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
            f = Face(bbox=np.asarray(b[:4], np.float32))
            lm = self.lmk3d.get(img, f)
            pose = f.get("pose")
            if pose is None:
                continue
            size = min(b[2] - b[0], b[3] - b[1])
            g = cv2.cvtColor(align(img, k, "arcface", 256)[0], cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
            mouth = np.linalg.norm(lm[66, :2] - lm[62, :2]) / (np.linalg.norm(lm[54, :2] - lm[48, :2]) + 1e-6)
            score = (min(size, 400) / 400) * np.exp(-((pose[1] / 12) ** 2 + (pose[0] / 10) ** 2 + (pose[2] / 10) ** 2) / 2) \
                * np.exp(-max(0.0, mouth - 0.08) * 12) * min(1.0, sharp / 150)
            if best is None or score > best[0]:
                best = (score, img, k)
        if best is None:
            raise ValueError("動きを借りる方式に使える本人の写真がありません（正面に近い写真を足してください）")
        fe, me, _ = self.lp()
        crop, _ = align(best[1], best[2], "lp", 512)
        x = (cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        pitch, yaw, roll, scale, trans, exp, pts = me.run(None, {"input": x})
        self._re = {"crop": crop, "feat": fe.run(None, {"input": x})[0], "pts": pts, "exp": exp, "scale": scale, "trans": trans,
                    "rot": self._rot(pitch, yaw, roll), "score": round(float(best[0]), 3)}
        return self._re

    @staticmethod
    def _rot(pitch, yaw, roll):
        from scipy.spatial.transform import Rotation
        return Rotation.from_euler("xyz", [float(np.ravel(pitch)[0]), float(np.ravel(yaw)[0]), float(np.ravel(roll)[0])],
                                   degrees=True).as_matrix().astype(np.float32)

    def reenact_face(self, frame, orig, kps, state=None):
        """入れ替え先の 1 コマ → 本人の写真を同じ向き・表情に動かした頭を、その位置に貼る"""
        re = self._re
        fe, me, gen = self.lp()
        dcrop, _ = align(orig, kps, "lp", 512)
        xd = (cv2.resize(dcrop, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        pitch, yaw, roll, scale_d, trans_d, exp_d, _ = me.run(None, {"input": xd})
        rot_d = self._rot(pitch, yaw, roll)
        exp = exp_d.copy()
        keep = [0, 4, 5, 8, 9]  # 顔の形に関わる点は本人のまま
        exp[:, keep] = re["exp"][:, keep]
        exp = np.clip(exp, LP_EXP_MIN, LP_EXP_MAX)
        if state is not None:  # 表情・向きの細かい揺れをならす
            pe = state.get("re_exp"); exp = exp if pe is None else 0.6 * exp + 0.4 * pe; state["re_exp"] = exp
            pr = state.get("re_rot"); rot_d = rot_d if pr is None else 0.6 * rot_d + 0.4 * pr; state["re_rot"] = rot_d
        want = re["scale"] * (re["pts"] @ rot_d.T + exp) + re["trans"]
        now_ = re["scale"] * (re["pts"] @ re["rot"].T + re["exp"]) + re["trans"]
        out = gen.run(None, {"feature_volume": re["feat"], "source": want.astype(np.float32), "target": now_.astype(np.float32)})[0][0]
        out = (out.transpose(1, 2, 0).clip(0, 1)[:, :, ::-1] * 255).astype(np.uint8)
        out = cv2.resize(out, (512, 512), interpolation=cv2.INTER_CUBIC) if out.shape[0] != 512 else out
        # 動かした頭の顔の位置 → 入れ替え先の顔の位置へ
        fo = self.detect(out)
        if not fo:
            return frame
        ko = max(fo, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))[2]
        M = cv2.estimateAffinePartial2D(ko.astype(np.float32), kps.astype(np.float32), method=cv2.LMEDS)[0]
        seg = self.parts(out)
        head = np.isin(seg, FACE_PARTS + [7, 8, 9, 17]).astype(np.float32)  # 顔・耳・髪
        head = cv2.erode(head, np.ones((5, 5), np.uint8))
        head = cv2.GaussianBlur(head, (0, 0), 6)
        H, W = frame.shape[:2]
        warp = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        mask = cv2.warpAffine(head, M, (W, H), flags=cv2.INTER_LINEAR)
        # 肌の色・明るさを入れ替え先に合わせる（顔の肌の部分どうしで）
        skin_o = cv2.warpAffine((seg == 1).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
        c256, Mt = align(orig, kps, "arcface", 256)
        st = self.parts(c256)
        skin_t = cv2.warpAffine((st == 1).astype(np.uint8), cv2.invertAffineTransform(Mt), (W, H), flags=cv2.INTER_NEAREST).astype(bool)
        if skin_o.sum() > 200 and skin_t.sum() > 200:
            lab_w = cv2.cvtColor(np.clip(warp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_t = cv2.cvtColor(orig, cv2.COLOR_BGR2LAB).astype(np.float32)
            mo, so = lab_w[skin_o].mean(0), lab_w[skin_o].std(0) + 1e-3
            mt, sd = lab_t[skin_t].mean(0), lab_t[skin_t].std(0) + 1e-3
            g = np.clip(sd / so, 0.7, 1.4)
            lab_w = (lab_w - mo) * g + mt
            warp = cv2.cvtColor(np.clip(lab_w, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        occ = self.occlusion(c256) if getattr(self, "occluders", None) else None
        if occ is not None:  # 顔の前の物（手・食べ物など）は元のまま
            mask = mask * np.clip(cv2.warpAffine(occ.astype(np.float32), cv2.invertAffineTransform(Mt), (W, H), flags=cv2.INTER_LINEAR,
                                                 borderValue=1.0), 0, 1)
        self._last_fake, self._last_MT = None, None
        res = frame.astype(np.float32) * (1 - mask[..., None]) + warp * mask[..., None]
        return np.clip(res, 0, 255).astype(np.uint8)

    def restore_expression(self, fake, real, factor=0.95):
        """入れ替えた顔（fake）の表情・口の開き・まばたき・目線・眉の動きを、元の顔（real）に合わせ直す。
        どちらも arcface の並べ方の 512px。顔の形・本人らしさは fake のまま、動きだけを元に寄せる"""
        from scipy.spatial.transform import Rotation
        fe, me, gen = self.lp()
        prep = lambda c: (cv2.resize(c.astype(np.uint8) if c.dtype != np.uint8 else c, (256, 256), interpolation=cv2.INTER_AREA)
                          [:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        xf, xr = prep(np.clip(fake, 0, 255)), prep(real)
        feat = fe.run(None, {"input": xf})[0]
        tgt_exp = me.run(None, {"input": xr})[5]
        pitch, yaw, roll, scale, trans, exp, pts = me.run(None, {"input": xf})
        rot = Rotation.from_euler("xyz", [float(pitch), float(yaw), float(roll)], degrees=True).as_matrix().astype(np.float32)
        keep = [0, 4, 5, 8, 9]  # 顔の形に関わる点は入れ替えた顔のまま
        tgt_exp[:, keep] = exp[:, keep]
        tgt_exp = np.clip(tgt_exp * factor + exp * (1 - factor), LP_EXP_MIN, LP_EXP_MAX)
        want = scale * (pts @ rot.T + tgt_exp) + trans
        now_ = scale * (pts @ rot.T + exp) + trans
        out = gen.run(None, {"feature_volume": feat, "source": want.astype(np.float32), "target": now_.astype(np.float32)})[0][0]
        out = out.transpose(1, 2, 0).clip(0, 1)[:, :, ::-1] * 255
        return cv2.resize(out, fake.shape[:2][::-1], interpolation=cv2.INTER_CUBIC) if out.shape[0] != fake.shape[0] else out

    def match_motion(self, fake, real_lm, T, state, strength=0.8, mouth_shape=False):
        """軽い表情合わせ: 入れ替えた顔の「口の開き・口角」「目の開き」「眉の上げ下げ」だけを元の顔に合わせて
        少しだけ動かす（形そのもの＝本人らしさはそのまま）。計算は数十ミリ秒"""
        fl, sc = self.landmarks68(np.clip(fake, 0, 255).astype(np.uint8), (T * 0.1, T * 0.12, T * 0.9, T * 0.98))
        if sc < 0.35:
            return fake
        r = real_lm
        tgt = fl.copy()
        iod = np.linalg.norm(fl[36:42].mean(0) - fl[42:48].mean(0)) + 1e-6
        iod_r = np.linalg.norm(r[36:42].mean(0) - r[42:48].mean(0)) + 1e-6
        k = iod / iod_r
        cf, cr = fl[48:68].mean(0), r[48:68].mean(0)
        if mouth_shape:  # 口: 唇の各点の位置まで元の顔に合わせる（本人らしさは少し下がる）
            tgt[48:68] = cf + (r[48:68] - cr) * k
        else:  # 口: 開き具合（上下）と口角の幅だけを合わせる。唇の形・厚みは本人のまま
            open_f = np.linalg.norm(fl[66] - fl[62]) / (np.linalg.norm(fl[54] - fl[48]) + 1e-6)
            open_r = np.linalg.norm(r[66] - r[62]) / (np.linalg.norm(r[54] - r[48]) + 1e-6)
            wide = float(np.clip((np.linalg.norm(r[54] - r[48]) / iod_r) / (np.linalg.norm(fl[54] - fl[48]) / iod + 1e-6), 0.85, 1.15))
            tgt[48:68, 0] = cf[0] + (fl[48:68, 0] - cf[0]) * wide
            dy = (open_r - open_f) * np.linalg.norm(fl[54] - fl[48])  # 開き具合の差（ピクセル）
            upper = [61, 62, 63, 50, 51, 52]
            lower = [65, 66, 67, 56, 57, 58]
            tgt[upper, 1] -= dy * 0.5
            tgt[lower, 1] += dy * 0.5
        # 目: 開き具合（まぶたの上下の幅）だけを合わせる。目の形・大きさは入れ替えた顔のまま
        for a, b in ((36, 42), (42, 48)):
            e, er = fl[a:b], r[a:b]
            ce = e.mean(0)
            hf = np.ptp(e[:, 1]) / (np.ptp(e[:, 0]) + 1e-6)
            hr = np.ptp(er[:, 1]) / (np.ptp(er[:, 0]) + 1e-6)
            tgt[a:b, 1] = ce[1] + (e[:, 1] - ce[1]) * np.clip(hr / max(hf, 1e-3), 0.2, 2.5)
        # 眉: 目からの高さ（眉の上げ下げ）だけを合わせる
        for a, b, ea, eb in ((17, 22, 36, 42), (22, 27, 42, 48)):
            rel_f = (fl[ea:eb, 1].mean() - fl[a:b, 1].mean()) / iod
            rel_r = (r[ea:eb, 1].mean() - r[a:b, 1].mean()) / iod_r
            tgt[a:b, 1] -= (rel_r - rel_f) * iod
        d = (tgt - fl) * strength
        occ = getattr(self, "_last_occ", None)
        if occ is not None:  # 食べ物・手・コップなどが口元にある時は、口の形を合わせない（目印が当てにならない）
            mo = occ[int(T * 0.62):int(T * 0.95), int(T * 0.25):int(T * 0.75)]
            if mo.size and 1.0 - float(mo.mean()) > 0.05:
                d[48:68] = 0
        d = d * np.clip(T * 0.045 / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6), 0, 1)  # 動かしすぎない
        if state is not None:  # コマ間でなめらかに（ランドマークの細かな揺れで顔がプルプルしない）
            if "mm_d" in state and state["mm_d"].shape == d.shape:
                d = state["mm_d"] * 0.35 + d * 0.65
            state["mm_d"] = d
        # 動かす点（目・眉・口）と、動かさない点（輪郭・鼻・枠）から、なめらかなずれの地図を作る
        move = np.r_[17:27, 36:68]
        fixed = np.r_[0:17, 27:36]
        g = np.linspace(0, T, 9)
        border = np.array([(x, y) for x in g for y in (0, T)] + [(x, y) for y in g[1:-1] for x in (0, T)], np.float32)
        P = np.concatenate([fl[move] + d[move], fl[fixed], border])
        D = np.concatenate([d[move], np.zeros((len(fixed) + len(border), 2), np.float32)])
        n = 64
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) * (T / (n - 1))
        q = np.stack([xx.ravel(), yy.ravel()], 1)
        sig = T * 0.045
        w = np.exp(-((q[:, None, :] - P[None]) ** 2).sum(2) / (2 * sig * sig)) + 1e-9
        flow = (w @ D) / w.sum(1, keepdims=True)
        flow = cv2.resize(flow.reshape(n, n, 2), (T, T), interpolation=cv2.INTER_CUBIC)
        gy, gx = np.mgrid[0:T, 0:T].astype(np.float32)
        return cv2.remap(fake.astype(np.float32), gx - flow[..., 0], gy - flow[..., 1], cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def steady(out, real, mask, state, T):
        """コマ間のちらつき抑え: 入れ替えた顔の「明るさ・色の大きなムラ」が、元の顔では変わっていないのに
        コマごとに揺れる分だけを消す（元の映像で光が変わった分はそのままついていく）"""
        if state is None:
            return out
        sig = T / 32
        lo = cv2.GaussianBlur(out, (0, 0), sig)
        to = cv2.GaussianBlur(real.astype(np.float32), (0, 0), sig)
        if "st_lo" in state and state["st_lo"].shape == lo.shape:
            moved = np.abs(to - state["st_to"]).mean(2, keepdims=True)
            g = 0.55 * np.exp(-moved / 6.0) * mask[..., None]  # 元が動いた所（表情・光の変化）は追従
            pred = state["st_lo"] + (to - state["st_to"])
            new = lo * (1 - g) + pred * g
            out = out + (new - lo)
            lo = new
        state["st_lo"], state["st_to"] = lo, to
        return out

    @staticmethod
    def scene_cut(real, state):
        """場面の切り替わり（カット）を見つけたら、なめらかにするための記憶を捨てる（前の場面の色を引きずらない）"""
        if state is None:
            return
        th = cv2.resize(real, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        if "cut_th" in state and np.abs(th - state["cut_th"]).mean() > 32:
            for k in ("color", "blur", "emb", "surf", "st_lo", "st_to", "hair_p", "hair_m", "fore_t", "ct_d", "ey_f", "ey_o", "ey_g", "eb_m", "lm_eye", "area_m", "occ_s", "hair_s", "rs_r", "rs_o", "rs_g", "outer_m", "in_c", "pw_d", "cl_d", "pw_n", "rl_r", "te"):
                state.pop(k, None)
        state["cut_th"] = th

    def enhance(self, frame, orig, kps, lm68, blend, keep_mouth=True, lm_eye=None):
        if blend <= 0:
            return frame
        crop, M = align(frame, kps, "ffhq", 512)
        x = ((crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        if getattr(self, "enhancer", "gfpgan") == "gpen":
            if getattr(self, "_gp", None) is None:
                self._gp = self._S("gpen_bfr_512.onnx")
            y = (self._gp.run(None, {self._gp.get_inputs()[0].name: x})[0][0].clip(-1, 1) + 1) / 2
        elif getattr(self, "enhancer", "gfpgan") == "codeformer":
            if getattr(self, "_cf", None) is None:
                self._cf = self._S("codeformer.onnx")
            y = (self._cf.run(None, {"input": x, "weight": np.array(0.7, np.float64)})[0][0].clip(-1, 1) + 1) / 2
        else:
            y = (self.gfpgan.run(None, {self.g_in: x})[0][0].clip(-1, 1) + 1) / 2
        out = y.transpose(1, 2, 0)[:, :, ::-1] * 255
        ocrop, _ = align(orig, kps, "ffhq", 512)
        m = box_mask(512, 0.08, 0.1) * self.occlusion(ocrop)
        if keep_mouth and lm68 is not None:
            m = m * (1 - self.inner_mouth(lm68, M, 512))
        w = m * blend
        if lm68 is not None and blend > 0:  # 目元だけ強めに（まつげ・黒目のふちがくっきり）。計算は増えない
            eyes = np.zeros((512, 512), np.float32)
            p = cv2.transform((lm68 if lm_eye is None else lm_eye)[None], M)[0]
            for idx in (range(36, 42), range(42, 48)):
                e = p[list(idx)]
                c, wd = e.mean(0), float(np.linalg.norm(e[3] - e[0]))
                if wd > 4:
                    cv2.ellipse(eyes, (int(c[0]), int(c[1])), (int(wd * 0.85), int(wd * 0.55)), 0, 0, 360, 1.0, -1)
            eyes = cv2.GaussianBlur(eyes, (0, 0), 6)
            w = np.maximum(w, m * eyes * min(0.6, blend * 1.6))
        return paste(frame, out, w, M)

    def swap_face(self, frame, orig, kps, lm68, src_emb, opts, alpha=1.0, state=None, pose=None):
        """lm68 はそのコマの生のランドマーク（口・目のマスク用。ならすと速い口の動きに遅れるため）"""
        t_ = time.time()
        self._last_kps = kps
        if opts.get("method") == "reenact" and getattr(self, "_re", None) is not None:
            return self.reenact_face(frame, orig, kps, state)
        pw = float(opts.get("prewarp", 0))
        self._pw_smooth = float(opts.get("pw_smooth", 0.9))
        self._pw_lm_smooth = float(opts.get("pw_lm_smooth", 0))
        self._delta_paste = bool(opts.get("delta_paste", True))  # 顔の形の差は動画の中でほぼ一定 → 強くならす（形が揺れない）
        if pw > 0 and lm68 is not None and (getattr(self, "src_lm_n", None) is not None or getattr(self, "src_lm3", None) is not None):
            try:  # 入れ替える前に、元の動画の顔の形（輪郭・鼻・眉・口の位置）を本人の比率に少し寄せる
                frame, orig, kps, lm68 = self.prewarp(frame, orig, kps, lm68, pw, pose, state, mode3d=bool(opts.get("prewarp_3d")))
                self._last_kps = kps
            except Exception as e:
                print("prewarp skipped:", e, flush=True)
        me = float(opts.get("makeup_erase", 1.0))
        if me > 0 and lm68 is not None:
            try:  # 元の顔の目のメイク（アイライン・まつ毛）を先に消す（入れ替え AI が描き写さない・元の質感としても持ってこない）
                orig = clean_eye_makeup(orig, lm68, me)
                frame = clean_eye_makeup(frame, lm68, me)
            except Exception as e:
                print("makeup erase skipped:", e, flush=True)
        lm_eye = smooth_eyes(lm68, state)  # 目元のマスク用（細かい揺れだけ消す。まばたきにはすぐついていく）
        T = 512
        # 顔が大きく写っている（アップ）時だけ、モデルの出力を 2 倍の細かさで作る（引き伸ばしによるぼやけ・ブレを防ぐ）
        crop_px = float(np.linalg.norm(kps[1] - kps[0])) / float(TPL["arcface"][1, 0] - TPL["arcface"][0, 0])
        hd = False
        if opts.get("auto_hd", True):
            need = crop_px / (self.swap_px * self.boost)
            was = bool(state.get("hd")) if state is not None else False
            at = float(opts.get("hd_at", 2.2))
            hd = need > (at - 0.4 if was else at)  # 切り替えにゆるみ（行ったり来たりしない）
            if state is not None:
                state["hd"] = hd
        k = 2 if (hd and self.emap is None and self.boost < 2) else self.boost  # 本体の hd は高精細モデルの時だけ（標準モデルは時間が 4 倍になるため）
        size = self.swap_px * k
        ocrop, MT = align(orig, kps, "arcface", T)
        self.scene_cut(ocrop, state)
        crop, _ = align(orig, kps, "arcface", size)
        if opts.get("erase_brows"):  # 元の眉を周りの肌で消してから入れ替える（元の眉が透けない・本人の眉が出やすい）
            try:
                bm = np.isin(self.parts(crop), (2, 3)).astype(np.uint8)
                bm = cv2.resize(bm, crop.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
                bm = cv2.dilate(bm, np.ones((max(3, size // 64),) * 2, np.uint8))
                if bm.sum() > 20:
                    crop = cv2.inpaint(crop, bm * 255, max(3, size // 50), cv2.INPAINT_TELEA)
            except Exception as e:
                print("erase brows skipped:", e, flush=True)
        emb_now = self.pick_embedding(src_emb, pose, state)
        ip = float(opts.get("id_push", 0))
        if ip > 0:  # 本人らしさを強める: 元の人の特徴から遠ざかる向きに少し押す（元の人の雰囲気が残りにくい）
            try:
                te = self.embed(orig, kps); te = te / (np.linalg.norm(te) + 1e-9)
                if state is not None:
                    te = state["te"] * 0.9 + te * 0.1 if "te" in state else te
                    state["te"] = te
                emb_now = emb_now + ip * (emb_now - te)
                emb_now = emb_now / (np.linalg.norm(emb_now) + 1e-9)
            except Exception as e:
                print("id push skipped:", e, flush=True)
        ins = float(opts.get("in_steady", 0))
        if ins > 0 and state is not None:
            # 入れ替え AI への入力を、前のコマ（動きに合わせて移動）と静かな所だけ混ぜる。
            # 動画の圧縮ノイズ・細かいちらつきで AI が毎コマ違う顔を描くのを防ぐ（動いた所は今のコマのまま）
            cf = crop.astype(np.float32)
            prev = state.get("in_c")
            if prev is not None and prev.shape == cf.shape:
                g_now = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                g_prev = cv2.cvtColor(np.clip(prev, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
                flow = dis_flow().calc(g_now, g_prev, None)
                n_ = cf.shape[0]
                gy, gx = np.mgrid[0:n_, 0:n_].astype(np.float32)
                pw = cv2.remap(prev, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                moved = cv2.GaussianBlur(np.abs(cf - pw).mean(2), (0, 0), 1.5)
                g = (ins * np.exp(-moved / 6.0))[..., None]
                cf = cf * (1 - g) + pw * g
            state["in_c"] = cf
            crop = np.clip(cf, 0, 255).astype(np.uint8)
        fake = self.swap_crop(crop, emb_now, k)
        n_tta = int(opts.get("tta", 0))
        if n_tta > 0:
            # 入れ替え AI は入力が 1〜2 画素ずれるだけで少し違う顔を描く（コマごとのブレの元）。
            # 少しずらした入力でも描かせて、元の位置に戻して平均する（ブレだけ打ち消し、顔の形は変えない）
            hm0 = getattr(self, "_last_swap_mask", None)
            acc, n = fake.astype(np.float32), 1
            sz = crop.shape[0]
            for dx, dy in [(2, 1), (-1, -2), (1, -1)][:n_tta]:
                sh = sz / 256.0
                Mf = np.float32([[1, 0, dx * sh], [0, 1, dy * sh]])
                Mb = np.float32([[1, 0, -dx * sh], [0, 1, -dy * sh]])
                c2 = cv2.warpAffine(crop, Mf, (sz, sz), borderMode=cv2.BORDER_REFLECT)
                f2 = self.swap_crop(c2, emb_now, k)
                acc += cv2.warpAffine(f2.astype(np.float32), Mb, (f2.shape[1], f2.shape[0]), borderMode=cv2.BORDER_REFLECT)
                n += 1
            fake = acc / n
            self._last_swap_mask = hm0
        if getattr(self, "refiner", None) is not None and opts.get("refine", True):
            try:  # 本人専用の仕上げ AI（入れ替えモデルが本人の顔を作る時の癖を直す）。効き具合はコマごとに見張る
                fake = self.guarded_refine(fake, src_emb, opts, state)
            except Exception as e:
                print("refine skipped:", e, flush=True)
        # 診断: 入れ替えモデルの出力そのもの（合成の前）の本人らしさ（3 コマに 1 回）。合成でどれだけ失うかを知るため
        rc = self.__dict__.setdefault("_raw_ids", [])
        self.__dict__["_raw_n"] = self.__dict__.get("_raw_n", 0) + 1
        if self._raw_n % 3 == 1:
            try:
                rc.append(self.id_scores(fake, src_emb))
            except Exception:
                pass
        keep_mouth = opts.get("keep_mouth", True)
        self._mouth_obj = bool(opts.get("mouth_obj", True))
        t_ = lap("1_入れ替え", t_)
        # マスク・色合わせ・合成はすべて 512px で（輪郭・生え際・あごのふちが粗くならない）
        fakeT = cv2.resize(fake, (T, T), interpolation=cv2.INTER_CUBIC)
        self._last_fake, self._last_MT = fakeT, MT  # 判定用（段階ごとの点を測る）
        self._hair_t, self._occ_min = float(opts.get("hair_thresh", 0.35)), float(opts.get("occ_min", 0.6))
        self._occ_skin = int(opts.get("occ_skin", 1))
        self._occ_parts = bool(opts.get("occ_parts", False))
        m, parts, mouth = self.masks(ocrop, lm68, MT, keep_mouth)
        hmk = getattr(self, "_last_swap_mask", None)
        if opts.get("hyper_mask", False) and self.emap is None and hmk is not None:
            # 高精細モデルが自分で出した「顔の範囲」も使って境目を合わせる（外側にはみ出した所を弱める）
            hmk = cv2.GaussianBlur(cv2.resize(hmk.astype(np.float32), (T, T)), (0, 0), T / 100)
            m = m * (0.25 + 0.75 * np.clip((hmk - 0.15) / 0.5, 0, 1))
        mm = opts.get("mask_mode", "wide2")  # 比較テストで本人らしさが上がり、ブレはほぼ同じだったので標準に
        if mm in ("model", "wide", "wide2", "box"):
            # 貼る範囲を広げる: 元の人の顔のパーツだけだと、入れ替えモデルが描いた輪郭・頬・額の形（本人らしさの多く）が捨てられる
            #   model: 入れ替えモデル自身が「顔」とした範囲も使う / wide: 元の顔のパーツを少し外側まで広げる
            area = parts
            if mm == "box":  # 上限の確認用: 入れ替えモデルの出力を枠ごと（遮る物・髪だけ除く）
                area = np.ones_like(parts)
            elif mm == "wide2":  # 顔のパーツを大きく外側まで（輪郭・額の下・頬の外側も）
                hm = self._last_swap_mask
                base_ = parts if hm is None else np.maximum(parts, np.clip((cv2.resize(hm.astype(np.float32), (T, T)) - 0.2) / 0.4, 0, 1))
                area = cv2.dilate(base_, np.ones((int(T / 9) | 1,) * 2, np.uint8))
            elif mm == "model" and self.emap is None and getattr(self, "_last_swap_mask", None) is not None:
                hm = cv2.resize(self._last_swap_mask.astype(np.float32), (T, T))
                area = np.maximum(parts, np.clip((hm - 0.2) / 0.4, 0, 1))
            else:
                area = cv2.dilate(parts, np.ones((int(T / 22) | 1,) * 2, np.uint8))
            if opts.get("skin_fill") and getattr(self, "_last_seg", None) is not None:
                # 額・こめかみの「肌」と判定された所はすべて入れ替え範囲に入れる（髪・背景・遮る物は別の判定で除かれる）
                sk = cv2.resize((self._last_seg == 1).astype(np.float32), (T, T), interpolation=cv2.INTER_NEAREST)
                area = np.maximum(area, sk * float(opts.get("skin_fill")))
            area = cv2.GaussianBlur(area, (0, 0), T / 70)
            if state is not None:  # 範囲のふちがコマごとに揺れないように、前のコマとなめらかにつなぐ（顔に固定した座標なので動きには付いていく）
                prev = state.get("area_m")
                if prev is not None and prev.shape == area.shape:
                    area = 0.55 * area + 0.45 * prev
                state["area_m"] = area
            occ_ = self._last_occ if not opts.get("occ_off") else np.ones_like(self._last_occ)  # occ_off / hair_off は原因を調べる用
            ext = float(opts.get("occ_extend", 1.5))
            if ext > 0:
                # XSeg は「顔の形」の範囲しか 1 にしないので、輪郭の外側（あごの線・額の上）は元のまま残っていた。
                # 顔の外側にだけ帯を足す（手・食べ物などで空いた内側の穴はそのまま＝遮る物は元のまま）
                solid = (occ_ > 0.5).astype(np.uint8)
                cs, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                filled = np.zeros_like(solid)
                if cs:
                    cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 1, -1)
                ring = cv2.dilate(filled, np.ones((int(T * ext / 10) | 1,) * 2, np.uint8)) * (1 - filled)
                if cs and opts.get("notch_guard", True):
                    # 輪郭のへこみ（口にくわえた物・あごにかかった手など、顔の形の内側に食い込んだ遮る物）には帯を足さない
                    hull = np.zeros_like(solid)
                    cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
                    notch = cv2.morphologyEx(((hull > 0) & (filled == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                    # 口・あごのまわりの、深いへこみだけ（顔の形のふつうのくびれ＝耳・首のあたりは対象外）
                    keep = np.zeros_like(notch)
                    if lm68 is not None:
                        Lm = cv2.transform(lm68[None].astype(np.float32), MT)[0]
                        mz = np.zeros_like(notch)
                        cv2.fillConvexPoly(mz, cv2.convexHull(np.vstack([Lm[48:68], Lm[5:12]]).astype(np.int32)), 1)
                        mz = cv2.dilate(mz, np.ones((T // 8 | 1,) * 2, np.uint8))
                        n_, lab, st_, _ = cv2.connectedComponentsWithStats(notch)
                        for ci in range(1, n_):
                            comp = lab == ci
                            if st_[ci, cv2.CC_STAT_AREA] > T * T * 0.002 and (comp & (mz > 0)).any():
                                keep[comp] = 1
                    notch = cv2.dilate(keep, np.ones((int(T * ext / 10) | 1,) * 2, np.uint8))
                    ring = ring * (1 - notch)
                ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), T / 80)
                occ_ = np.maximum(occ_, ring)
            hair_ = 0 if opts.get("hair_off") else self._last_hair
            ms = float(opts.get("mask_steady", 0.6))
            if ms > 0 and state is not None:  # 遮る物・髪の判定のふちがコマごとに揺れないように（顔に固定した座標でならす）
                for key, cur in (("occ_s", occ_), ("hair_s", hair_)):
                    cur = np.asarray(cur, np.float32) * np.ones((T, T), np.float32)
                    prev = state.get(key)
                    if prev is not None and prev.shape == cur.shape:
                        cur = (1 - ms) * cur + ms * prev
                    state[key] = cur
                    if key == "occ_s":
                        occ_ = cur
                    else:
                        hair_ = cur
            m = box_mask(T) * occ_ * area * (1 - hair_) * (1 - mouth)
            # 判定用: 顔のパーツのうち「遮る物」「髪」として元のまま残した割合
            pm = parts > 0.5
            if pm.sum() > 100:
                self._last_cov = (round(float(1 - self._last_occ[pm].mean()) * 100), round(float(np.asarray(self._last_hair)[pm].mean()) * 100))
        skin = parts * box_mask(T)
        t_ = lap("2_マスク（パーツ・遮る物）", t_)
        seg = self._last_seg
        # 目元・眉は inswapper が元の人のメイク・まつげ・眉・黒目を残しがちなので、
        # 入れ替えた顔にもう一度入れ替えをかけた結果（本人らしさが強い）を目元と眉にだけ使う
        # 高精細モデルを本体に使った時は、目元の 2 回目は同じことの繰り返しなので省く（時間の節約）
        if opts.get("eye_identity", True) and not (self.emap is None and opts.get("skip_eye_pass_hyper", True)):
            eye_h = opts.get("eye_model") == "hyperswap" or (hd and opts.get("eye_hd", True))
            if eye_h:  # 2 回目は hyperswap で。アップの時は 512px（目元をくっきり・安定）
                er = 512 if hd else 256
                small = cv2.resize(np.clip(fakeT, 0, 255).astype(np.uint8), (er, er), interpolation=cv2.INTER_AREA)
                fake2, _ = self.hyper_swap(small, self.pick_embedding(src_emb, pose, None))
            else:
                fake2 = self.swap_crop(np.clip(fake, 0, 255).astype(np.uint8), self.pick_embedding(src_emb, pose, None))
            eyes_brows = soft(cv2.dilate(np.isin(seg, [2, 3, 4, 5, 6]).astype(np.uint8),
                                         np.ones((int(T / 25),) * 2, np.uint8)).astype(np.float32), T / 40)
            if state is not None:  # 境目がコマごとに揺れないように（目元のチラつき・ブレ対策）
                if "eb_m" in state and state["eb_m"].shape == eyes_brows.shape:
                    eyes_brows = np.maximum(eyes_brows, state["eb_m"] * 0.85) * 0.5 + state["eb_m"] * 0.5
                state["eb_m"] = eyes_brows
            fakeT = fakeT * (1 - eyes_brows[..., None] * 0.85) + \
                cv2.resize(fake2, (T, T), interpolation=cv2.INTER_CUBIC) * (eyes_brows[..., None] * 0.85)
        # 目元のブレ対策: 入れ替え AI はコマごとに少しずつ違う目を描くので、元の目元が動いていない所は
        # 前のコマの目元を引き継ぐ（まばたき・目線・眉が動いた所はすぐ今のコマに切り替わる）
        if state is not None and opts.get("eye_steady", True):
            skin_all = np.isin(seg, [1, 2, 3, 4, 5, 10, 12, 13]).astype(np.float32)
            ey = soft(cv2.dilate(np.isin(seg, [2, 3, 4, 5]).astype(np.uint8),
                                 np.ones((int(T / 20),) * 2, np.uint8)).astype(np.float32), T / 40)
            cur_g = cv2.cvtColor(ocrop, cv2.COLOR_BGR2GRAY)
            if "ey_f" in state and state["ey_f"].shape == fakeT.shape:
                # 元の映像の動き（オプティカルフロー）で、前のコマの目元を今の位置に合わせてから引き継ぐ
                flow = dis_flow().calc(cur_g, state["ey_g"], None)
                gy, gx = np.mgrid[0:T, 0:T].astype(np.float32)
                mx, my = gx + flow[..., 0], gy + flow[..., 1]
                prev_f = cv2.remap(state["ey_f"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                prev_o = cv2.remap(state["ey_o"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                moved = cv2.GaussianBlur(np.abs(ocrop.astype(np.float32) - prev_o).mean(2), (0, 0), 3)
                gk, gt = float(opts.get("steady_k", 0.9)), float(opts.get("steady_t", 20.0))
                area = np.maximum(ey, cv2.GaussianBlur(skin_all, (0, 0), T / 60) * float(opts.get("face_steady", 0.7)))
                g = (gk * np.exp(-moved / gt) * area)[..., None]
                fakeT = fakeT * (1 - g) + prev_f * g
            state["ey_f"], state["ey_o"], state["ey_g"] = fakeT.copy(), ocrop.astype(np.float32), cur_g
        t_ = lap("3_目元・眉の2回目の入れ替え", t_)
        # 表情・口の開き・まばたき・眉の動きを元の動画に合わせ直す（真横に近い時は崩れやすいので使わない）
        exm = opts.get("expression_mode", "light")
        if exm != "off" and (pose is None or abs(float(pose[1])) < 50):
            try:
                if exm == "full":  # LivePortrait（しっかり・時間がかかる）
                    gen = self.restore_expression(fakeT, ocrop, 0.95)
                    bm = box_mask(T)[..., None]
                    fakeT = fakeT * (1 - bm) + gen * bm
                elif lm68 is not None:  # 軽い表情合わせ（標準）
                    fakeT = self.match_motion(fakeT, cv2.transform(lm68[None], MT)[0], T, state,
                                              mouth_shape=bool(opts.get("mouth_shape", False)))
            except Exception as e:  # 失敗してもそのコマは今まで通り
                print("expression match skipped:", e, flush=True)
        t_ = lap("4_表情合わせ", t_)
        # 色合わせの基準は頬・額・鼻の肌だけ（目元・眉・唇のメイクの色に引っ張られない）
        plain_skin = soft(np.isin(seg, [1, 10]).astype(np.float32), T / 80) * box_mask(T)
        fakeT = color_match(fakeT, ocrop, plain_skin, float(opts.get("color_strength", 0.85)), state)
        rl = float(opts.get("relight", 0))
        if rl > 0 and lm68 is not None:  # 3D の向き（法線）から光の当たり方を推定して、元の映像と同じ陰影にそろえる
            try:
                fakeT = self.relight(fakeT, ocrop, orig, lm68, MT, T, rl, state)
            except Exception as e:
                print("relight skipped:", e, flush=True)
        cl = float(opts.get("color_local", 0))
        if cl > 0:  # 場所ごとの色・明るさのずれ（光の当たり方の違い）を、ゆるやかな面で合わせる
            try:
                fL = cv2.cvtColor(np.clip(fakeT, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
                rL = cv2.cvtColor(ocrop, cv2.COLOR_BGR2LAB).astype(np.float32)
                w_ = plain_skin.astype(np.float32)
                sg = T / 10
                den = cv2.GaussianBlur(w_, (0, 0), sg) + 1e-3
                diff = cv2.GaussianBlur((rL - fL) * w_[..., None], (0, 0), sg) / den[..., None]
                diff -= (diff * w_[..., None]).sum((0, 1)) / (w_.sum() + 1e-3)  # 全体のずれは上で合わせ済み → 場所ごとの差だけ
                diff *= np.clip(den / 0.3, 0, 1)[..., None]
                if state is not None:
                    diff = state["cl_d"] * 0.7 + diff * 0.3 if "cl_d" in state and state["cl_d"].shape == diff.shape else diff
                    state["cl_d"] = diff
                fakeT = cv2.cvtColor(np.clip(fL + diff * cl, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
            except Exception as e:
                print("local color skipped:", e, flush=True)
        if opts.get("blur_match", True):
            fakeT = match_blur(fakeT, ocrop, plain_skin, state)  # 元のボケ・ブレに合わせる
        comp = pyr_blend(fakeT, ocrop.astype(np.float32), m, int(opts.get("blend_levels", 5)))  # マスクの外は元のまま、境目はなめらか
        frame = paste(frame, comp, box_mask(T, 0.02, 0.03) * alpha, MT)
        if opts.get("outer"):
            try:
                frame = self.outer_pass(frame, orig, kps, emb_now, k, m, MT, opts, state, alpha)
            except Exception as e:
                print("outer pass skipped:", e, flush=True)
        t_ = lap("5_色合わせ・合成", t_)
        # 少しだけ GFPGAN で整える（強くかけると肌がツルツルの「AI っぽさ」になるので弱め）
        eb = float(opts.get("enhance_big", 80)) / 100.0 * float(np.clip((crop_px - 300) / 300, 0, 1))  # 顔が大きい時だけ補正 AI
        frame = self.enhance(frame, orig, kps, lm68, (opts.get("enhance", 30) / 100.0 + eb) * alpha, keep_mouth, lm_eye)
        t_ = lap("6_GFPGAN", t_)
        # 元の映像の肌のきめ・毛穴・ツヤ・光の当たり方・影を戻す（眉・目・鼻・唇の形は入れ替えた顔のまま）
        tex = opts.get("texture", 70) / 100.0
        if tex > 0:
            fcrop, M3 = align(frame, kps, "arcface", T)
            no_tex = soft(cv2.dilate(np.isin(seg, [2, 3, 4, 5, 6, 12, 13]).astype(np.uint8),
                                     np.ones((int(T / 30),) * 2, np.uint8)).astype(np.float32), T / 50)
            if lm68 is not None and opts.get("tex_eye_guard", True):
                # 目と眉のまわりは、閉じていても（パーツ判定が「肌」と言っても）元の質感を持ってこない
                # （まばたきの時に元のまつげ・まぶたの線が透けるのを防ぐ）
                Lt = cv2.transform(lm68[None].astype(np.float32), M3)[0]
                ez = np.zeros((T, T), np.uint8)
                for idx in (range(17, 22), range(22, 27), range(36, 42), range(42, 48)):
                    cv2.fillConvexPoly(ez, cv2.convexHull(Lt[list(idx)].astype(np.int32)), 1)
                ez = cv2.dilate(ez, np.ones((int(T / 18) | 1,) * 2, np.uint8))
                if opts.get("tex_eye_wide", True):  # 目尻の外（跳ね上げのライン）まで
                    ez = cv2.dilate(ez, np.ones((int(T / 40) | 1, int(T / 9) | 1), np.uint8))
                no_tex = np.maximum(no_tex, soft(ez.astype(np.float32), T / 50))
            nose = soft((seg == 10).astype(np.float32), T / 50)
            fc32 = fcrop.astype(np.float32)
            out = keep_real_skin(fc32, ocrop, skin * (1 - no_tex) * (1 - nose * 0.75), tex)
            out = self.steady(out, ocrop, m, state, T)  # コマ間のちらつきを抑える
            out = match_noise(out, ocrop, m)  # 元のザラつき・ノイズに合わせる
            if getattr(self, "_delta_paste", True):  # 直す分だけ（顔全体を貼り直すとドアップでぼやける）
                frame = paste_delta(frame, out - fc32, m * alpha, M3)
            else:
                frame = paste(frame, out, m * alpha, M3)
        t_ = lap("7_肌の質感・ちらつき抑え", t_)
        # 顔に付いた物（水滴・汗・クリーム・食べ物など）は最後に元の映像のまま戻す
        if opts.get("keep_surface", True):
            cheek = soft((self._last_seg == 1).astype(np.float32), T / 100) * box_mask(T)
            surf = surface_mask(ocrop, cheek, strict=bool(opts.get("surface_strict", True)))
            if surf.max() > 0.05:
                if state is not None:  # コマ間でなめらかに（水滴がチカチカしない）
                    surf = np.maximum(surf, state["surf"] * 0.5) if "surf" in state and state["surf"].shape == surf.shape else surf
                    state["surf"] = surf
                frame = paste(frame, ocrop.astype(np.float32), surf * 0.95 * alpha, MT)
        t_ = lap("8_顔に付いた物", t_)
        # 目: 開いている時は目の中だけ元のまま（目線が一致）、まばたき・伏し目の時は目元ごと元に寄せる
        if opts.get("keep_eyes", True) and lm68 is not None:
            lo, hi = lm68.min(0), lm68.max(0)
            pad = (hi - lo) * 0.25
            lm_s, sc = self.landmarks68(frame, np.concatenate([lo - pad, hi + pad]))
            frame = restore_eyes(frame, orig, lm_eye, alpha, lm_s if sc >= 0.3 else None, state,
                                 gaze=opts.get("keep_gaze", False), closed_style=opts.get("closed_eye", "model"))
            if opts.get("eye_sharp", True):
                frame = sharpen_eyes(frame, orig, lm_eye, alpha, state)
        elif opts.get("keep_eyes", True):
            # 深く下を向いて目の細かい位置が取れない時: 両目の中心から目元をまぶたごと元に寄せる
            iod = float(np.linalg.norm(kps[1] - kps[0]))
            h, w = frame.shape[:2]
            lo, hi = kps[:2].min(0) - iod * 0.6, kps[:2].max(0) + iod * 0.6
            x1, y1 = np.floor(lo).astype(int).clip(0, [w, h])
            x2, y2 = np.ceil(hi).astype(int).clip(0, [w, h])
            if x2 > x1 and y2 > y1 and iod > 4:
                m = np.zeros((y2 - y1, x2 - x1), np.float32)
                for c in kps[:2]:
                    cv2.ellipse(m, (int(c[0] - x1), int(c[1] - y1)), (int(iod * 0.34), int(iod * 0.22)), 0, 0, 360, 1.0, -1)
                m = cv2.GaussianBlur(m, (0, 0), max(iod * 0.08, 1.0)) * 0.8 * alpha
                # 明るさ（まぶたの形）だけ元から。色（メイク）は入れ替えた顔のまま
                rl = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
                sl = cv2.cvtColor(orig[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
                rl[..., 0] = rl[..., 0] * (1 - m) + sl[..., 0] * m
                frame[y1:y2, x1:x2] = cv2.cvtColor(rl.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        t_ = lap("9_目元", t_)
        # 髪色・生え際・輪郭を本人に寄せる
        try:
            frame = self.apply_head(frame, orig, kps, lm68, opts, alpha, state, pose)
        except Exception as e:
            print("head match skipped:", e, flush=True)
        lap("10_髪・生え際・輪郭", t_)
        od = float(opts.get("outer_detail", 0.5))
        if od > 0 and lm68 is not None:
            try:
                frame = self.outer_detail(frame, orig, kps, lm68, od, alpha)
            except Exception as e:
                print("outer detail skipped:", e, flush=True)
        shp = float(opts.get("sharpen", 0.3)) + float(opts.get("sharpen_big", 0)) * float(np.clip((crop_px - 300) / 300, 0, 1))  # ドアップほど少し強く
        if opts.get("sharpen_pre", True):  # なめらか化の前にかける（足した細部もコマ間でならされる）
            frame = self.sharpen(frame, orig, kps, shp, alpha)
        rs = float(opts.get("res_steady", 0.9))
        if rs > 0 and state is not None:
            try:
                frame = self.steady_residual(frame, orig, kps, rs, state,
                                             hi=opts.get("res_steady_hi"), sigma=float(opts.get("res_sigma", 6)),
                                             wide=bool(opts.get("res_wide", True)),
                                             lm=lm68 if opts.get("blink_guard", True) else None)
            except Exception as e:
                print("residual steady skipped:", e, flush=True)
        if not opts.get("sharpen_pre", True):
            frame = self.sharpen(frame, orig, kps, shp, alpha)
        return frame

    def _prewarp3d(self, frame, orig, kps, lm, amount, state):
        """立体版: 本人の顔の立体の形を、このコマの顔の向きに回して重ね、輪郭・鼻・眉・口の位置のずれを求める（横顔でも効く）"""
        from insightface.app.common import Face
        lo, hi = lm.min(0), lm.max(0)
        pad = (hi - lo) * 0.15
        T3 = self.lmk3d.get(orig, Face(bbox=np.concatenate([lo - pad, hi + pad]).astype(np.float32))).astype(np.float32)
        S3 = self.src_lm3
        s_, R_, t_ = umeyama(S3[STABLE3], T3[STABLE3])
        P = (s_ * (R_ @ S3.T).T + t_)[:, :2]
        d = np.zeros((68, 2), np.float32)
        d[0:36] = P[0:36] - T3[0:36, :2]
        mc_s, mc_t = P[48:60].mean(0), T3[48:60, :2].mean(0)
        ws = float(np.linalg.norm(P[54] - P[48]) / (np.linalg.norm(T3[54, :2] - T3[48, :2]) + 1e-6))
        d[48:68] = (mc_s - mc_t) + (lm[48:68] - lm[48:60].mean(0)) * (ws - 1)
        iod = float(np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0))) + 1e-6
        if float(np.linalg.norm(lm[66] - lm[62])) / iod > 0.15:
            d[0:17, 1] = (mc_s - mc_t)[1]
        d *= amount
        mag = np.linalg.norm(d, axis=1, keepdims=True)
        d *= np.clip(0.25 * iod / (mag + 1e-6), 0, 1)
        _, back = norm_lm(lm)
        B = back[:, :2]
        d = d @ np.linalg.inv(B).T  # 顔にそろえた座標でならす（頭が動いてもずれない）
        if state is not None:
            sm = float(getattr(self, "_pw_smooth", 0.9)); d = state["pw_d"] * sm + d * (1 - sm) if "pw_d" in state and state["pw_d"].shape == d.shape else d
            state["pw_d"] = d
        return self._apply_warp(frame, orig, kps, lm, (d @ B.T).astype(np.float32))

    def prewarp(self, frame, orig, kps, lm68, amount, pose, state, mode3d=False):
        """元の動画の顔を、本人の顔の比率へ少し変形する（目の位置はそのまま・表情は保つ）。
        入れ替え AI は目鼻の見た目は変えるが、顔の形・配置はほぼ元のままなので、先に寄せておく"""
        lm = lm68.astype(np.float32)
        ls_ = float(getattr(self, "_pw_lm_smooth", 0))
        if ls_ > 0 and state is not None:  # 目印の点の細かい揺れをならす（顔にそろえた座標で。頭の動きには遅れない）
            n0, b0 = norm_lm(lm)
            if "pw_n" in state and state["pw_n"].shape == n0.shape:
                n0 = state["pw_n"] * ls_ + n0 * (1 - ls_)
            state["pw_n"] = n0
            lm = (n0 @ b0[:, :2].T + b0[:, 2]).astype(np.float32)
        if mode3d and getattr(self, "src_lm3", None) is not None:
            return self._prewarp3d(frame, orig, kps, lm, amount, state)
        n, back = norm_lm(lm)
        S = self.src_lm_n
        yaw = abs(float(pose[1])) if pose is not None else 0.0
        pitch = abs(float(pose[0])) if pose is not None else 0.0
        k = amount * float(np.clip(1 - (yaw - 10) / 25, 0, 1)) * float(np.clip(1 - (pitch - 10) / 20, 0, 1))
        d = np.zeros_like(n)
        d[0:36] = S[0:36] - n[0:36]
        mc_s, mc_n = S[48:60].mean(0), n[48:60].mean(0)
        ws = float(np.linalg.norm(S[54] - S[48]) / (np.linalg.norm(n[54] - n[48]) + 1e-6))
        d[48:68] = (mc_s - mc_n) + (n[48:68] - mc_n) * (ws - 1)  # 口は形（表情）を保って、位置と幅だけ
        if float(np.linalg.norm(n[66] - n[62])) > 0.15:  # 口が開いている時は、あごの上下は口の位置ずれだけ
            d[0:17, 1] = (mc_s - mc_n)[1]
        d[36:48] = 0
        d *= k
        mag = np.linalg.norm(d, axis=1, keepdims=True)
        d *= np.clip(0.25 / (mag + 1e-6), 0, 1)
        if state is not None:
            sm = float(getattr(self, "_pw_smooth", 0.9)); d = state["pw_d"] * sm + d * (1 - sm) if "pw_d" in state and state["pw_d"].shape == d.shape else d
            state["pw_d"] = d
        Dimg = d @ back[:, :2].T
        return self._apply_warp(frame, orig, kps, lm, Dimg)

    def _apply_warp(self, frame, orig, kps, lm, Dimg):
        """68 点のずれ Dimg（画像の座標）→ 顔のまわりだけをなめらかに変形（外側は動かさない）"""
        if np.abs(Dimg).max() < 0.5:
            return frame, orig, kps, lm
        iod = float(np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0)))
        c = lm[27:36].mean(0)
        ring = c + (lm[0:17] - c) * 1.6
        top = c + (lm[17:27] - c) * 2.2
        P = np.concatenate([lm, ring, top]).astype(np.float32)
        Dp = np.concatenate([Dimg, np.zeros((len(ring) + len(top), 2), np.float32)])
        x0, y0 = np.floor(P.min(0) - iod).astype(int)
        x1, y1 = np.ceil(P.max(0) + iod).astype(int)
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return frame, orig, kps, lm
        n_ = 48
        yy, xx = np.mgrid[0:n_, 0:n_].astype(np.float32)
        q = np.stack([x0 + xx.ravel() * (x1 - x0 - 1) / (n_ - 1), y0 + yy.ravel() * (y1 - y0 - 1) / (n_ - 1)], 1)
        sig = iod * 0.3
        def field(pts):
            wgt = np.exp(-((pts[:, None, :] - P[None]) ** 2).sum(2) / (2 * sig * sig))
            return (wgt @ Dp) / (wgt.sum(1, keepdims=True) + 1e-9) * np.clip(wgt.max(1, keepdims=True) * 4, 0, 1)
        fl = cv2.resize(field(q).reshape(n_, n_, 2), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        mx, my = (gx - fl[..., 0]).astype(np.float32), (gy - fl[..., 1]).astype(np.float32)
        def warp(img):
            img = img.copy()
            img[y0:y1, x0:x1] = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            return img
        return warp(frame), warp(orig), (kps + field(kps.astype(np.float32))).astype(np.float32), (lm + Dimg).astype(np.float32)

    def outer_detail(self, frame, orig, kps, lm68, amount, alpha=1.0, S=512):
        """おでこ・こめかみ・輪郭の肌は、細かい質感（毛穴・光の粒）を元の映像からもらう。
        入れ替え AI の出力は顔の外側ほどぼやけて、コマごとに描き直されるため（違和感・ちらつきの元）"""
        fin, M = align(frame, kps, "arcface_out", S)
        org, _ = align(orig, kps, "arcface_out", S)
        seg = self.parts(org)
        L = cv2.transform(lm68[None].astype(np.float32), M)[0]
        hull = np.zeros((S, S), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(L[0:27].astype(np.int32)), 1)
        inner = cv2.GaussianBlur(cv2.erode(hull, np.ones((int(S / 10) | 1,) * 2, np.uint8)).astype(np.float32), (0, 0), S / 40)
        w = cv2.GaussianBlur((seg == 1).astype(np.float32), (0, 0), 2) * (1 - inner) * amount * alpha
        f, o = fin.astype(np.float32), org.astype(np.float32)
        hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 2.0)
        new = f + (hp(o) - hp(f)) * w[..., None]
        if getattr(self, "_delta_paste", True):
            return paste_delta(frame, np.clip(new, 0, 255) - f, np.clip(w * 5, 0, 1) * box_mask(S, 0.04, 0.05), M)
        return paste(frame, np.clip(new, 0, 255), np.clip(w * 5, 0, 1) * box_mask(S, 0.04, 0.05), M)

    def relight(self, fakeT, ocrop, orig, lm68, MT, T, amount, state):
        """MediaPipe の 478 点の立体から顔の表面の向き（法線）を求め、元の映像と入れ替えた顔のそれぞれで
        「どの向きから・どれだけ光が当たっているか」（球面調和関数・9 個の数）を当てはめる。
        その比で入れ替えた顔の明るさを直す。数個の数だけなので、元の人の顔立ち（細部の陰影）は写らない"""
        lo, hi = lm68.min(0), lm68.max(0)
        mpf = mp_face(orig, np.concatenate([lo, hi]))
        if mpf is None:
            return fakeT
        P = mpf["p"].copy()
        xy = cv2.transform(P[None, :, :2], MT)[0]
        z = P[:, 2] * float(np.sqrt(abs(np.linalg.det(MT[:, :2]))))
        Q = np.concatenate([xy, z[:, None]], 1)
        # 法線: 近くの点の広がり（主成分）で一番薄い向き。カメラ向きにそろえる
        from scipy.spatial import cKDTree
        _, nb = cKDTree(Q).query(Q, k=10)
        C = Q[nb] - Q[nb].mean(1, keepdims=True)
        _, _, vt = np.linalg.svd(C)
        N = vt[:, 2, :]
        N[N[:, 2] > 0] *= -1  # z が小さいほど手前 → 手前向き
        N = N * np.array([1, -1, -1], np.float32)  # 画像の y は下向き → 上向きに、手前を +z に
        inside = (xy[:, 0] > 2) & (xy[:, 1] > 2) & (xy[:, 0] < T - 3) & (xy[:, 1] < T - 3)
        seg = self.parts(ocrop)
        segT = cv2.resize(seg, (T, T), interpolation=cv2.INTER_NEAREST) if seg.shape[0] != T else seg
        ix, iy = np.clip(xy[:, 0].astype(int), 0, T - 1), np.clip(xy[:, 1].astype(int), 0, T - 1)
        skin = inside & (segT[iy, ix] == 1)
        if skin.sum() < 60:
            return fakeT
        def sh(n):
            x, y, zz = n[:, 0], n[:, 1], n[:, 2]
            return np.stack([np.ones_like(x), x, y, zz, x * y, x * zz, y * zz, x * x - y * y, 3 * zz * zz - 1], 1)
        B = sh(N[skin])
        def fit(img):
            b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), T / 128)
            v = b[iy[skin], ix[skin]]  # (n, 3)
            lam = 0.5 * np.eye(9); lam[0, 0] = 0
            return np.linalg.solve(B.T @ B + lam * len(v), B.T @ v)
        ct, cf = fit(ocrop), fit(np.clip(fakeT, 0, 255))
        Ball = sh(N)
        ratio = (Ball @ ct) / np.maximum(Ball @ cf, 1.0)
        ratio = np.clip(ratio, 0.7, 1.4)
        if state is not None:
            ratio = state["rl_r"] * 0.7 + ratio * 0.3 if "rl_r" in state and state["rl_r"].shape == ratio.shape else ratio
            state["rl_r"] = ratio
        from scipy.interpolate import griddata
        g = 64
        gy, gx = np.mgrid[0:T:T / g, 0:T:T / g]
        dense = np.stack([griddata(xy[inside], ratio[inside, c], (gx, gy), method="linear", fill_value=1.0) for c in range(3)], -1).astype(np.float32)
        dense = cv2.GaussianBlur(cv2.resize(dense, (T, T), interpolation=cv2.INTER_LINEAR), (0, 0), T / 40)
        return np.clip(fakeT * (1 + (dense - 1) * amount), 0, 255)

    def sharpen(self, frame, orig, kps, shp, alpha=1.0):
        """軽いくっきり（GFPGAN の代わり。顔立ちを変えず、時間もほぼかからない）"""
        if shp > 0:
            crop, M = align(frame, kps, "ffhq", 512)
            cf = crop.astype(np.float32)
            bl = cv2.GaussianBlur(cf, (0, 0), 1.2)
            room = np.clip((250.0 - bl.max(2, keepdims=True)) / 40.0, 0, 1)  # 白飛び近くは控えめに（はみ出して暗くならないように）
            sharp = cf + shp * room * np.clip(cf - bl, -25, 25)
            ocrop, _ = align(orig, kps, "ffhq", 512)
            fm = soft(np.isin(self.parts(ocrop), FACE_PARTS).astype(np.float32), 512 / 80)  # 顔のパーツの中だけ
            mk_ = fm * box_mask(512, 0.08, 0.1) * self.occlusion(ocrop) * alpha
            if getattr(self, "_delta_paste", True):
                frame = paste_delta(frame, np.clip(sharp, 0, 255) - cf, mk_, M)
            else:
                frame = paste(frame, np.clip(sharp, 0, 255), mk_, M)
        return frame

    def steady_residual(self, frame, orig, kps, strength, state, S=512, hi=None, sigma=6.0, wide=False, lm=None):
        """ブレ対策: 「入れ替えで変えた分」（完成 − 元）を顔に固定した座標で、コマ間でなめらかにする。
        元の映像の動き（まばたき・口・向き）はそのまま通し、入れ替え AI がコマごとに描き変える揺れだけを抑える。
        元の映像が大きく動いた所は今のコマを使う（残像を出さない）"""
        tpl = "arcface_out" if wide else "arcface"  # wide: おでこの上・生え際・輪郭の外まで含めてならす
        fin, M = align(frame, kps, tpl, S)
        org, _ = align(orig, kps, tpl, S)
        fin = fin.astype(np.float32); orgf = org.astype(np.float32)
        r = fin - orgf
        g_now = cv2.cvtColor(org, cv2.COLOR_BGR2GRAY)
        if "rs_r" in state and state["rs_r"].shape == r.shape:
            flow = dis_flow().calc(g_now, state["rs_g"], None)
            gy, gx = np.mgrid[0:S, 0:S].astype(np.float32)
            mx, my = gx + flow[..., 0], gy + flow[..., 1]
            pr = cv2.remap(state["rs_r"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            po = cv2.remap(state["rs_o"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            moved = cv2.GaussianBlur(np.abs(orgf - po).mean(2), (0, 0), 2)
            if lm is not None:
                # 目・眉・口のまわりは、動きの追跡（フロー）でごまかさずに「そのままの差」で動きを判定する。
                # まばたきの瞬間に、前のコマの開いた目の「直す分」が閉じた目に重なって、まぶた・黒目が透けるのを防ぐ
                Lc = cv2.transform(lm[None].astype(np.float32), M)[0]
                zone = np.zeros((S, S), np.uint8)
                for idx in (range(17, 27), range(36, 42), range(42, 48), range(48, 68)):
                    hp_ = cv2.convexHull(Lc[list(idx)].astype(np.int32))
                    cv2.fillConvexPoly(zone, hp_, 1)
                zone = cv2.dilate(zone, np.ones((S // 16 | 1,) * 2, np.uint8)) > 0
                raw = cv2.GaussianBlur(np.abs(orgf - state["rs_o"]).mean(2), (0, 0), 2)
                moved = np.where(zone, np.maximum(moved, raw), moved)
            gate = np.exp(-moved / 12.0)[..., None]
            if hi is None:
                g = strength * gate
                r = r * (1 - g) + pr * g
            else:  # 色・明るさのちらつき（低い周波数）は強く、顔立ちの細部（高い周波数）は弱くなめらかに
                gl, gh = strength * gate, float(hi) * gate
                rl = cv2.GaussianBlur(r, (0, 0), sigma); pl = cv2.GaussianBlur(pr, (0, 0), sigma)
                r = (rl * (1 - gl) + pl * gl) + ((r - rl) * (1 - gh) + (pr - pl) * gh)
        state["rs_r"], state["rs_o"], state["rs_g"] = r, orgf, g_now
        changed = cv2.GaussianBlur(np.clip(np.abs(fin - orgf).mean(2) / 3.0, 0, 1), (0, 0), 3)  # 入れ替えた所だけ
        new = orgf + r
        if getattr(self, "_delta_paste", True):  # 直す分だけを足す（顔全体を貼り直すとドアップでぼやける）
            return paste_delta(frame, new - fin, changed * box_mask(S, 0.04, 0.05), M)
        return paste(frame, new, changed * box_mask(S, 0.04, 0.05), M)

    def judge(self, out, orig, src_emb):
        """場面ごとの記録: 元の映像の状態（向き・大きさ・遮る物・口・目・明るさ）と、3 つの「似ている度」
        - arc: ArcFace（入れ替えモデルと同系統なので甘め） - sf: SFace（別系統の顔認証）
        - hair / fore / jaw: 髪色・おでこの広さ・輪郭が本人のプロフィールにどれだけ近いか（顔認証が見ない所）"""
        fs = self.detect(orig)
        if not fs:
            return None
        b, _, k = max(fs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
        row = {"size": int(min(b[2] - b[0], b[3] - b[1]))}
        try:  # 調査用: 顔の数・入れ替えた顔と測った顔が同じか・顔がどれだけ画面からはみ出しているか
            row["n_faces"] = len(fs)
            row["mobj"] = int(getattr(self, "_mobj_ema", 0.0) > 0.05)  # 口元を元のままにした（物をくわえている判定）
            lk = getattr(self, "_last_kps", None)
            if lk is not None:
                c = lk.mean(0)
                row["swap_hit"] = int(b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3])
            H_, W_ = orig.shape[:2]
            w_, h_ = b[2] - b[0], b[3] - b[1]
            cx0, cy0, cx1, cy1 = b[0] - 0.3 * w_, b[1] - 0.3 * h_, b[2] + 0.3 * w_, b[3] + 0.3 * h_
            inside = max(0, min(cx1, W_) - max(cx0, 0)) * max(0, min(cy1, H_) - max(cy0, 0))
            row["out_frame"] = round(100 * (1 - inside / ((cx1 - cx0) * (cy1 - cy0))))
            row["frame_wh"] = f"{W_}x{H_}"
        except Exception:
            pass
        lm, sc = self.landmarks68(orig, b[:4])
        _, pose = self.landmarks3d(orig, b)
        if pose is not None:
            row["yaw"], row["pitch"] = round(float(pose[1])), round(float(pose[0]))
        if sc >= 0.3:
            row["mouth"] = round(float(np.linalg.norm(lm[66] - lm[62]) / (np.linalg.norm(lm[54] - lm[48]) + 1e-6)), 3)
            row["eye"] = round(float(np.mean([eye_open_ratio(lm[a:a + 6].astype(np.float32)) for a in (36, 42)])), 3)
        c256, _ = align(orig, k, "arcface", 256)
        if getattr(self, "occluders", None):
            row["occ"] = round(1.0 - float(self.occlusion(c256)[64:224, 48:208].mean()), 3)
        row["bright"] = round(float(cv2.cvtColor(c256, cv2.COLOR_BGR2GRAY)[64:224, 48:208].mean()))
        if sc >= 0.3:  # 元の顔がどれだけそのまま映っているか（おでこ・輪郭・目元）。小さいほど入れ替わっている
            try:
                row.update(orig_show(orig, out, lm))
                # 肌だけで数える（前髪・背景は元のままで正しいので除く）
                oc, Mo = align(orig, k, "arcface_out", 384)
                ou, _ = align(out, k, "arcface_out", 384)
                skin = self.parts(oc) == 1
                same = np.abs(oc.astype(np.int16) - ou.astype(np.int16)).max(2) <= 3
                L2 = cv2.transform(lm[None].astype(np.float32), Mo)[0]
                brow_y = float(L2[17:27, 1].mean())
                yy = np.arange(384)[:, None] * np.ones((1, 384))
                fore_m = skin & (yy < brow_y)
                hull = np.zeros((384, 384), np.uint8)
                cv2.fillConvexPoly(hull, cv2.convexHull(L2[0:27].astype(np.int32)), 1)
                edge = skin & (cv2.dilate(hull, np.ones((25, 25), np.uint8)) > 0) & (cv2.erode(hull, np.ones((25, 25), np.uint8)) == 0) & (yy >= brow_y)
                for key, mm in (("skin_fore", fore_m), ("skin_jaw", edge)):
                    if mm.sum() > 30:
                        row[key] = round(100 * float(same[mm].mean()))
                row["closed"] = int(row.get("eye", 1) < 0.17)
                # 元の解像度で（縮小せずに）: 粗さ・元の顔の線の透け・色のムラ。ドアップで目立つもの
                try:
                    H_, W_ = orig.shape[:2]
                    x0, y0, x1, y1 = [int(v) for v in b[:4]]
                    cx, cy, hw = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.6
                    X0, Y0, X1, Y1 = max(int(cx - hw), 0), max(int(cy - hw), 0), min(int(cx + hw), W_), min(int(cy + hw), H_)
                    no, nu = orig[Y0:Y1, X0:X1], out[Y0:Y1, X0:X1]
                    segn = cv2.resize(self.parts(cv2.resize(no, (512, 512))), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
                    skn = segn == 1
                    chn = cv2.GaussianBlur(np.abs(nu.astype(np.float32) - no.astype(np.float32)).max(2), (0, 0), 2) > 4
                    go, gu = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (no, nu))
                    if (skn & chn).sum() > 200:
                        m_ = skn & chn
                        row["sharp_nat"] = round(100 * float(cv2.Laplacian(gu, cv2.CV_32F)[m_].var()) / max(float(cv2.Laplacian(go, cv2.CV_32F)[m_].var()), 1e-3))
                        lo_ = cv2.cvtColor(nu, cv2.COLOR_BGR2LAB).astype(np.float32) - cv2.cvtColor(no, cv2.COLOR_BGR2LAB).astype(np.float32)
                        lo_ = cv2.GaussianBlur(lo_, (0, 0), max(2.0, (X1 - X0) / 30))
                        row["col_patch"] = round(float(np.linalg.norm(lo_[m_].std(0))), 2)
                    zone = np.isin(segn, (2, 3, 4, 5)) | (skn & (np.arange(Y1 - Y0)[:, None] < (lm[17:27, 1].mean() - Y0)))  # 眉・目・おでこ
                    zone &= chn
                    if zone.sum() > 200:
                        hp = lambda g_: g_ - cv2.GaussianBlur(g_, (0, 0), 1.5)
                        a_, c_ = hp(go)[zone], hp(gu)[zone]
                        row["ghost"] = round(100 * float((a_ * c_).mean() / (a_.std() * c_.std() + 1e-6)))
                except Exception as e:
                    print("native metrics skipped:", e, flush=True)
                # 本人の動画で本人に入れ替えるテスト用: 本物（元の映像）とのパーツごとの差（小さいほど本物どおり）
                try:
                    co_, _ = align(orig, k, "ffhq", 256); cu_, _ = align(out, k, "ffhq", 256)
                    lo2 = cv2.cvtColor(co_, cv2.COLOR_BGR2LAB).astype(np.float32); lu2 = cv2.cvtColor(cu_, cv2.COLOR_BGR2LAB).astype(np.float32)
                    for name, (x0_, y0_, x1_, y1_, _w) in PART_BOXES.items():
                        sl = (slice(int(y0_ * 256), int(y1_ * 256)), slice(int(x0_ * 256), int(x1_ * 256)))
                        row["rec_" + name] = round(float(np.abs(lo2[sl] - lu2[sl]).mean()), 2)
                    row["rec_face"] = round(float(np.abs(lo2[60:230, 50:206] - lu2[60:230, 50:206]).mean()), 2)
                except Exception as e:
                    print("rec skipped:", e, flush=True)
                # パーツごとに「元の人 → 本人」へどれだけ近づいたか（100 = 本人の写真と同じ、0 = 元のまま）。正面に近い場面だけ
                if getattr(self, "src_parts", None) is not None and abs(row.get("yaw", 0)) < 25 and abs(row.get("pitch", 0)) < 25:
                    try:
                        po, pu = part_desc(orig, k), part_desc(out, k)
                        for i_, name in enumerate(PART_BOXES):
                            sp = self.src_parts[i_] / (np.linalg.norm(self.src_parts[i_]) + 1e-9)
                            d0, d1 = 1 - float(po[i_] @ sp), 1 - float(pu[i_] @ sp)
                            if d0 > 0.02:
                                row["pg_" + name] = round(100 * (d0 - d1) / d0)
                        if getattr(self, "src_shape_v", None) is not None:
                            from insightface.app.common import Face
                            vo = shape_features(self.lmk3d.get(orig, Face(bbox=np.asarray(b[:4], np.float32))))
                            vu = shape_features(self.lmk3d.get(out, Face(bbox=np.asarray(b[:4], np.float32))))
                            sv_ = self.src_shape_v
                            d0 = float(np.abs(np.array([vo[n_] for n_ in SHAPE_OUTLINE]) - sv_).sum())
                            d1 = float(np.abs(np.array([vu[n_] for n_ in SHAPE_OUTLINE]) - sv_).sum())
                            if d0 > 0.02:
                                row["pg_outline"] = round(100 * (d0 - d1) / d0)
                    except Exception as e:
                        print("part gain skipped:", e, flush=True)
                # 自然さ: 境目（元にない段差ができていないか）・色（顔と首まわりの色の差が元と同じか）・シャープさ（元と比べたくっきり具合）
                seg = self.parts(oc)
                inner = (skin & (cv2.erode(hull, np.ones((31, 31), np.uint8)) > 0))
                d = cv2.GaussianBlur(np.abs(ou.astype(np.float32) - oc.astype(np.float32)).max(2), (0, 0), 3)
                chg = (d > 4).astype(np.uint8)
                band = (cv2.dilate(chg, np.ones((9, 9), np.uint8)) - cv2.erode(chg, np.ones((9, 9), np.uint8))) > 0
                def grad(im):
                    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
                    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
                if band.sum() > 50:
                    row["seam"] = round(float(np.maximum(grad(ou) - grad(oc), 0)[band].mean()), 2)
                ring = np.isin(seg, (1, 14)) & (cv2.dilate(hull, np.ones((41, 41), np.uint8)) == 0) & (yy > float(L2[30, 1]))  # 首・あごの下（おでこは除く）
                if inner.sum() > 200 and ring.sum() > 200:
                    lo = cv2.cvtColor(ou, cv2.COLOR_BGR2LAB).astype(np.float32); lc = cv2.cvtColor(oc, cv2.COLOR_BGR2LAB).astype(np.float32)
                    dv = (lo[inner].mean(0) - lo[ring].mean(0)) - (lc[inner].mean(0) - lc[ring].mean(0))
                    row["col"] = round(float(np.linalg.norm(dv)), 2)
                if inner.sum() > 200:
                    lv = lambda im: float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[inner].var())
                    row["sharp"] = round(100 * lv(ou) / max(lv(oc), 1e-3))
                outer = (chg > 0) & ~(cv2.erode(hull, np.ones((31, 31), np.uint8)) > 0) & ~np.isin(seg, (0, 17, 18))  # おでこ・生え際・輪郭の入れ替えた所（背景・髪以外）
                if outer.sum() > 200:
                    lv2 = lambda im: float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[outer].var())
                    row["sharp_out"] = round(100 * lv2(ou) / max(lv2(oc), 1e-3))
            except Exception as e:
                print("show judge skipped:", e, flush=True)
        fo = self.detect(out)
        if not fo:
            return row
        bo, _, ko = max(fo, key=lambda f: iou(f[0][:4], b[:4]))
        row["arc"] = round(float(self.embed(out, ko) @ src_emb) * 100)
        # 段階ごとの点（どこで本人らしさを失うかを知るため。すべて元の顔の位置で測る）
        try:
            sfr = getattr(self, "sf_ref", None)
            two = lambda img, kk: (round(float(self.embed(img, kk) @ src_emb) * 100),
                                   round(float(self.sf_feat(img, kk) @ sfr) * 100) if sfr is not None else None)
            row["arc_orig"], row["sf_orig"] = two(orig, k)   # 入れ替え前（元の人がどれだけ本人に似ているか）
            cov = getattr(self, "_last_cov", None)
            if cov is not None:
                row["occ_cov"], row["hair_cov"] = cov
            row["arc_k"], row["sf_k"] = two(out, k)          # 完成（検出のぶれを除いて）
            fk, MT = getattr(self, "_last_fake", None), getattr(self, "_last_MT", None)
            if fk is not None and MT is not None:
                a1, s1 = self.id_scores(fk, src_emb)             # 入れ替え直後（拡大した顔）
                n = max(24, int(round(fk.shape[0] / np.sqrt(abs(np.linalg.det(MT[:2, :2]))))))
                a2, s2 = self.id_scores(cv2.resize(np.clip(fk, 0, 255).astype(np.uint8), (n, n), interpolation=cv2.INTER_AREA), src_emb)
                row["arc_r"], row["sf_r"] = round(a1 * 100), round(s1 * 100)
                row["arc_n"], row["sf_n"] = round(a2 * 100), round(s2 * 100)  # 入れ替え直後を、動画の中の実際の大きさに縮めて
        except Exception as e:
            print("stage judge skipped:", e, flush=True)
        if getattr(self, "sf_ref", None) is not None:
            try:
                row["sf"] = round(float(self.sf_feat(out, ko) @ self.sf_ref) * 100)
            except Exception:
                pass
        ref = getattr(self, "hair_ref", None)
        try:
            crop, M, seg = self.head_parse(out, ko)
            st = self.hair_stats(crop, seg)
            if ref is not None and st is not None:
                L = max(float(st["skin"][0]), 1.0)
                dsc = np.array([st["hair"][0] / L, st["hair"][1] - st["skin"][1], st["hair"][2] - st["skin"][2]])
                d = max(abs(dsc[0] - ref["desc"][0]) / 0.12, np.hypot(*(dsc[1:] - ref["desc"][1:])) / 7.0)
                row["hair"] = round(100 * float(np.exp(-0.5 * d * d)))
            fore, _ = self.hairline(seg)
            if ref is not None and ref.get("fore") and fore is not None:
                row["fore"] = round(100 * float(np.exp(-0.5 * ((fore - ref["fore"]) / 0.12) ** 2)))
            jr = getattr(self, "jaw_ref", None)
            if jr is not None and abs(row.get("yaw", 0)) < 20:
                lo, so = self.landmarks68(out, bo[:4])
                if so >= 0.3:
                    jaw = cv2.transform(lo[None], M)[0][0:17]
                    d = float(np.linalg.norm(jaw - jr, axis=1).mean()) / HEAD_IOD
                    row["jaw"] = round(100 * float(np.exp(-0.5 * (d / 0.08) ** 2)))
        except Exception as e:
            print("judge(look) skipped:", e, flush=True)
        return row

    def similarity(self, img, src_emb):
        fs = self.detect(img)
        if not fs:
            return None
        return round(max(float(self.embed(img, k) @ src_emb) for _, _, k in fs) * 100)


# ================================================================ 顔の追跡（動画）
class Track:
    def __init__(self, bbox, kps):
        self.bbox, self.raw = bbox, kps
        self.f5 = OneEuro(1.2, 2.0)
        self.kps = self.lm68 = self.pose = None
        self.state = {}  # 色合わせのなめらかさ用
        self.alpha, self.miss = 0.0, 0


class Tracker:
    """顔をコマごとに追いかけ、目・鼻・口の位置をなめらかにする"""
    def __init__(self, eng, mode, ref=None, fps=30):
        self.eng, self.mode, self.ref, self.dt = eng, mode, ref, 1.0 / max(fps, 1)
        self.tracks = []

    def _refine(self, frame, t, det_kps, bbox):
        lm68, score, t.pose = self.eng.best_landmarks(frame, bbox)
        k = det_kps if score < 0.3 else self.eng.to5(lm68) * min(score * 1.5, 1) + det_kps * (1 - min(score * 1.5, 1))
        mw = float(getattr(self, "mp_w", 0))
        if mw > 0:  # MediaPipe の 478 点から目・鼻・口の位置（コマごとの揺れが少ない）
            r = mp_face(frame, bbox)
            if r is not None:
                P = r["p"][:, :2]
                mk = np.stack([P[MP_EYE_R].mean(0), P[MP_EYE_L].mean(0), P[4], P[61], P[291]]).astype(np.float32)
                iod1 = float(np.linalg.norm(k[1] - k[0])) + 1e-3
                if float(np.linalg.norm(mk - k, axis=1).max()) < iod1 * 0.3:  # 大きく違う時は使わない（外れ）
                    k = mk * mw + k * (1 - mw)
        fw = float(getattr(self, "flow_w", 0))
        g = getattr(self, "_gray", None)
        if fw > 0 and g is not None and getattr(t, "kps_raw", None) is not None:
            # 位置の揺れ対策: 前のコマの位置を元の映像の動き（オプティカルフロー）で運んだ予測と、今のコマの検出を混ぜる。
            # 検出はコマごとに数画素ぶれるが、フローは滑らかで正確（前後で往復して合わない点は使わない）
            prev = t.kps_raw.reshape(-1, 1, 2).astype(np.float32)
            cur = self._gray_now
            lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            nxt, st1, _ = cv2.calcOpticalFlowPyrLK(g, cur, prev, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, g, nxt, None, **lk)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - prev).reshape(-1, 2), axis=1) < 1.0)
            iod0 = float(np.linalg.norm(k[1] - k[0])) + 1e-3
            pred = nxt.reshape(-1, 2)
            far = np.linalg.norm(pred - k, axis=1) > iod0 * 0.15  # 予測と検出が大きく違う＝フローが外れた（使わない）
            w = np.where(ok & ~far, fw, 0.0)[:, None]
            k = pred * w + k * (1 - w)
        t.kps_raw = k.copy()
        iod = float(np.linalg.norm(k[1] - k[0])) + 1e-3
        t.kps = t.f5(k, self.dt, iod)
        t.lm68 = lm68 if score >= 0.3 else None

    def step(self, frame):
        if getattr(self, "flow_w", 0) > 0:
            self._gray_now = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = self.eng.detect(frame)
        used = set()
        for t in self.tracks:  # 前のコマの顔と、位置の重なりでつなぐ
            best, bi = 0.25, None
            for i, (b, sc, k) in enumerate(dets):
                if i not in used and iou(t.bbox, b) > best:
                    best, bi = iou(t.bbox, b), i
            if bi is None:  # 見失った → 周りを感度を上げて探す
                near = [d for d in self.eng.detect_near(frame, t.bbox) if iou(t.bbox, d[0]) > 0.15]
                if near:
                    dets.append(max(near, key=lambda d: iou(t.bbox, d[0])))
                    bi = len(dets) - 1
            if bi is not None:
                used.add(bi)
                b, sc, k = dets[bi]
                t.bbox, t.miss = b, 0
                self._refine(frame, t, k, b)
                t.alpha = min(1.0, t.alpha + 0.34)
            else:
                t.miss += 1
                t.lm68 = None  # 見失っている間は口・目の位置が分からないので使わない
                t.alpha = max(0.0, t.alpha - 0.25)  # 数コマかけてなめらかに元へ
        self.tracks = [t for t in self.tracks if t.miss <= 6]
        new = [d for i, d in enumerate(dets) if i not in used]
        if self.mode == "all":
            for b, sc, k in new:
                t = Track(b, k)
                self._refine(frame, t, k, b)
                t.alpha = 1.0 if not self.tracks else 0.34
                self.tracks.append(t)
        elif not self.tracks and new:  # 一人だけ: 決めた人（ref）に一番似た顔、なければ一番大きい顔
            if self.ref is not None:
                sims = [float(self.eng.embed(frame, k) @ self.ref) for _, _, k in new]
                i = int(np.argmax(sims))
                pick = new[i] if sims[i] > 0.25 else None
            else:
                pick = max(new, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
            if pick is not None:
                t = Track(pick[0], pick[2])
                self._refine(frame, t, pick[2], pick[0])
                t.alpha = 1.0 if not hasattr(self, "_started") else 0.34
                self.tracks.append(t)
        self._started = True
        if getattr(self, "flow_w", 0) > 0:
            self._gray = self._gray_now
        return [t for t in self.tracks if t.alpha > 0.01 and t.kps is not None]


def process_video_frame(eng, tracker, frame, src_emb, opts):
    orig = frame.copy()
    out = frame
    t0 = time.time()
    tracks = tracker.step(frame)
    lap("0_顔の検出・追跡", t0)
    for t in tracks:
        y = yaw_of(t.kps)
        a = t.alpha * float(np.clip(1.0 - (y - 0.8) / 0.6, 0.4, 1.0))  # 真横に近い時だけ少し弱める
        out = eng.swap_face(out, orig, t.kps, t.lm68, src_emb, opts, a, t.state, t.pose)
    hl = getattr(eng, "head_layer", None)
    if hl is not None and tracks:  # 髪型ごと（試験中）: 見本コマの髪を顔の動きに合わせて貼る
        t0 = time.time()
        t = tracks[0]
        try:
            out = hl.apply(out, orig, t.kps, t.lm68, t.state, t.alpha)
        except Exception as e:
            print("髪を貼れませんでした:", e, flush=True)
        lap("9_髪型ごと", t0)
    return out


# ================================================================ 画像の読み込み
def read_image(data):
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    try:
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        return np.array(pil)[:, :, ::-1].copy()
    except Exception:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def photo_date(data):
    """写真の撮影日時（EXIF）。なければ None"""
    try:
        from PIL import Image
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        ex = Image.open(io.BytesIO(data)).getexif()
        v = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        return dt_parse(v) if v else None
    except Exception:
        return None


def dt_parse(v):
    import datetime as _dt
    return _dt.datetime.strptime(str(v).strip()[:19], "%Y:%m:%d %H:%M:%S").timestamp()


ITEM_ARRAYS = ("emb", "sf", "pose", "hair_desc", "jaw", "parts_d", "shape_v", "lm_n", "lm3_n")


def item_to_json(it):
    """本人写真 1 枚の分析結果を保存できる形に（画像は含まない）"""
    out = {}
    for k, v in it.items():
        if k in ("sim",):
            continue
        out[k] = v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, np.floating) else v)
    return out


def item_from_json(d):
    it = dict(d)
    for k in ITEM_ARRAYS:
        if it.get(k) is not None:
            it[k] = np.array(it[k], np.float32)
    return it


def limit_size(img, max_side):
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (round(w * s) // 2 * 2, round(h * s) // 2 * 2), interpolation=cv2.INTER_AREA)
    return img


# ================================================================ 写真
def run_image(eng, data, src_emb, opts):
    img = read_image(data)
    if img is None:
        raise ValueError("入れ替え先の写真を読み込めませんでした")
    img = limit_size(img, 4096)
    dets = eng.detect(img)
    if not dets:
        raise ValueError("入れ替え先の写真から顔が見つかりませんでした")
    if opts.get("mode") != "all":
        dets = [max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))]
    orig, out = img.copy(), img
    for b, sc, k in dets:
        lm68, score, pose = eng.best_landmarks(orig, b)
        kps = eng.to5(lm68) * 0.6 + k * 0.4 if score >= 0.5 else k
        out = eng.swap_face(out, orig, kps, lm68 if score >= 0.3 else None, src_emb, opts, pose=pose)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    info = {"faces": len(dets), "score": eng.similarity(out, src_emb)}
    try:
        row = eng.judge(out, orig, src_emb)
        if row:
            info["scenes"] = [row]
    except Exception as e:
        print("judge skipped:", e, flush=True)
    return buf.tobytes(), info


# ================================================================ 動画
def trim_range(opts, dur):
    """ページで選んだ「使う範囲」（秒）。指定がなければ全体"""
    tr = opts.get("trim") or [0, dur or 0]
    t0 = max(0.0, float(tr[0] or 0))
    t1 = float(tr[1]) if tr[1] else (dur or 0)
    if dur:
        t1 = min(t1, dur)
    if t1 <= t0:
        t0, t1 = 0.0, dur or 0
    return t0, t1


def trim_args(t0, t1, dur):
    if t0 <= 0.01 and (not dur or t1 >= dur - 0.01):
        return []
    return ["-ss", f"{t0:.3f}", "-to", f"{t1:.3f}"]


def normalize_video(data, opts, tmp):
    """iPhone の HEVC・縦向き・可変フレームレートを、読みやすい H.264・一定フレームレートにそろえる"""
    src = os.path.join(tmp, "in.mov")
    with open(src, "wb") as f:
        f.write(data)
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=avg_frame_rate:format=duration", "-of", "json", src],
                                     capture_output=True, text=True).stdout or "{}")
    try:
        n, d = info["streams"][0]["avg_frame_rate"].split("/")
        fps = min(float(n) / float(d), 60.0)
    except Exception:
        fps = 30.0
    dur = float(info.get("format", {}).get("duration", 0) or 0)
    t0, t1 = trim_range(opts, dur)
    if t1 - t0 > MAX_VIDEO_SEC:
        raise ValueError(f"使う範囲が長すぎます（{MAX_VIDEO_SEC // 60}分まで）。ページでトリミングしてください")
    ms = int(opts.get("max_side") or 1920)
    conv = os.path.join(tmp, "conv.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *trim_args(t0, t1, dur), "-i", src, "-map", "0:v:0", "-r", f"{fps:.3f}",
                        "-vf", f"scale='if(gt(iw,ih),min({ms},iw),-2)':'if(gt(iw,ih),-2,min({ms},ih))'",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p", "-an", conv])
    if r.returncode != 0:
        raise ValueError("動画を読み込めませんでした")
    total = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                "stream=nb_read_packets", "-of", "csv=p=0", conv], capture_output=True, text=True).stdout.strip() or 0)
    if total == 0:
        raise ValueError("動画を読み込めませんでした")
    return src, conv, fps, total


# ================================================================ 顔の形（相性チェック・形合わせ用）
SHAPE_NAMES = {"face_w": "頬の横幅", "jaw_w": "あごの横幅", "face_h": "顔の縦の長さ", "nose_len": "鼻の長さ", "nose_w": "小鼻の幅",
               "mouth_w": "口の横幅", "chin": "あごの長さ", "eye_w": "目の横幅", "brow": "眉と目の間"}


def _shape_frame(lm3):
    """3D ランドマーク（68点）を、顔自身の向きで正面に直す（目の外側の線を横、鼻筋を縦）"""
    P = lm3.astype(np.float64)
    x = P[45] - P[36]; x /= np.linalg.norm(x) + 1e-9
    v = P[8] - P[27]
    y = v - x * (v @ x); y /= np.linalg.norm(y) + 1e-9
    z = np.cross(x, y)
    R = np.stack([x, y, z])
    return (P - P[27]) @ R.T


# パーツごとの見た目（形・線の向き）: 顔をそろえた 256 の決まった場所を切り出して HOG（輪郭線の向きの分布）
PART_BOXES = {"brow": (0.22, 0.30, 0.78, 0.44, (64, 32)), "eye": (0.25, 0.41, 0.75, 0.53, (64, 32)),
              "nose": (0.38, 0.45, 0.62, 0.68, (32, 64)), "mouth": (0.32, 0.66, 0.68, 0.80, (64, 32))}
SHAPE_OUTLINE = ("face_w", "jaw_w", "face_h", "chin")


def _hog(g, cell=8, bins=9):
    """HOG（輪郭線の向きの分布）。OpenCV の HOGDescriptor が無い環境用に自前で"""
    g = g.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = np.hypot(gx, gy), (np.degrees(np.arctan2(gy, gx)) % 180)
    b = np.minimum((ang / (180 / bins)).astype(int), bins - 1)
    H, W = g.shape
    cy, cx = H // cell, W // cell
    hist = np.zeros((cy, cx, bins), np.float32)
    for i in range(bins):
        m = (mag * (b == i))[:cy * cell, :cx * cell].reshape(cy, cell, cx, cell).sum((1, 3))
        hist[..., i] = m
    blocks = []
    for y in range(cy - 1):
        for x in range(cx - 1):
            v = hist[y:y + 2, x:x + 2].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(blocks)


STABLE3 = [36, 39, 42, 45, 27, 28]  # 目尻・目頭・鼻のつけ根（顔立ちで変わりにくい所）


def umeyama(A, B):
    """A を B に重ねる相似変換（拡大・回転・移動）→ s, R, t（B ≈ s R A + t）"""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S_, Vt = np.linalg.svd(B0.T @ A0)
    D = np.eye(A.shape[1])
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[-1, -1] = -1
    R = U @ D @ Vt
    s = float((S_ * np.diag(D)).sum() / ((A0 ** 2).sum() + 1e-9))
    return s, R, mb - s * R @ ma


MP_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
_MP = {}


def mp_landmarker():
    """Google の顔の 3D 解析（MediaPipe）: 478 点の立体・表情 52 種類・顔の向き。使えなければ None"""
    if "lm" in _MP:
        return _MP["lm"]
    try:
        import urllib.request
        from mediapipe.tasks.python import BaseOptions, vision
        path = os.path.join(MODEL_DIR, "face_landmarker.task")
        if not os.path.exists(path):
            urllib.request.urlretrieve(MP_URL, path + ".part"); os.replace(path + ".part", path)
        opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=path), num_faces=1,
                                           output_face_blendshapes=True, output_facial_transformation_matrixes=True,
                                           running_mode=vision.RunningMode.IMAGE)
        _MP["lm"] = vision.FaceLandmarker.create_from_options(opt)
    except Exception as e:
        print("mediapipe unavailable:", e, flush=True)
        _MP["lm"] = None
    return _MP["lm"]


def mp_face(img, box):
    """顔の枠のまわりだけを解析 → {"p": (478,3) 画像の座標（z は同じ縮尺）, "bs": {表情名: 0〜1}, "M": 4x4} か None"""
    lmk = mp_landmarker()
    if lmk is None:
        return None
    import mediapipe as mp
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.9
    X0, Y0, X1, Y1 = int(max(cx - r, 0)), int(max(cy - r, 0)), int(min(cx + r, W)), int(min(cy + r, H))
    if X1 - X0 < 20 or Y1 - Y0 < 20:
        return None
    crop = np.ascontiguousarray(img[Y0:Y1, X0:X1, ::-1])
    sc = 1.0
    if max(crop.shape[:2]) > 640:
        sc = 640 / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    if not res.face_landmarks:
        return None
    h, w = crop.shape[:2]
    p = np.array([[q.x * w, q.y * h, q.z * w] for q in res.face_landmarks[0]], np.float32) / sc
    p[:, 0] += X0; p[:, 1] += Y0
    bs = {c.category_name: float(c.score) for c in (res.face_blendshapes[0] if res.face_blendshapes else [])}
    M = np.array(res.facial_transformation_matrixes[0], np.float32) if res.facial_transformation_matrixes else None
    return {"p": p, "bs": bs, "M": M}


MP_EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]  # 画像の左側の目（本人の右目）のまわり
MP_EYE_L = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


def norm_lm(lm):
    """68 点を「両目の中心の真ん中が原点・目の間が 1・目が水平」にそろえる → (正規化した点, 元に戻す 2x3)"""
    l, r = lm[36:42].mean(0), lm[42:48].mean(0)
    c, d = (l + r) / 2, r - l
    sc = float(np.linalg.norm(d)) + 1e-9
    ca, sa = d[0] / sc, d[1] / sc
    R = np.array([[ca, sa], [-sa, ca]], np.float32) / sc
    n = (lm - c) @ R.T
    inv = np.linalg.inv(R)
    back = np.hstack([inv, c[:, None]]).astype(np.float32)  # n → 画像: back[:, :2] @ n + c
    return n.astype(np.float32), back


def part_desc(img, kps):
    """パーツごとの見た目の特徴 → (4, n) の配列（brow, eye, nose, mouth の順）"""
    crop, _ = align(img, kps, "ffhq", 256)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
    out = []
    for x0, y0, x1, y1, win in PART_BOXES.values():
        patch = cv2.resize(g[int(y0 * 256):int(y1 * 256), int(x0 * 256):int(x1 * 256)], win, interpolation=cv2.INTER_AREA)
        v = _hog(patch)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    n = max(len(v) for v in out)
    return np.stack([np.pad(v, (0, n - len(v))) for v in out]).astype(np.float32)


def shape_features(lm3):
    """顔の形の比率（目の中心どうしの距離を 1 として）。表情で変わりにくい所を中心に"""
    Q = _shape_frame(lm3)[:, :2]
    d = lambda a, b: float(np.linalg.norm(Q[a] - Q[b]))
    E = float(np.linalg.norm(Q[36:42].mean(0) - Q[42:48].mean(0))) + 1e-9
    eye_c = (Q[36:42].mean(0) + Q[42:48].mean(0)) / 2
    brow = (Q[17:22].mean(0) + Q[22:27].mean(0)) / 2
    return {"face_w": d(2, 14) / E, "jaw_w": d(5, 11) / E, "face_h": d(27, 8) / E, "nose_len": d(27, 33) / E,
            "nose_w": d(31, 35) / E, "mouth_w": d(48, 54) / E, "chin": d(57, 8) / E,
            "eye_w": (d(36, 39) + d(42, 45)) / 2 / E, "brow": float(np.linalg.norm(eye_c - brow)) / E}


def face_shape_of(eng, img, loose=False):
    """1 枚の画像の、いちばん大きい顔の形 → (特徴, 重み) か None。横向き・口が大きく開いた顔は使わない"""
    from insightface.app.common import Face
    fs = eng.detect(img)
    if not fs:
        return None
    b, _, _ = max(fs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    if min(b[2] - b[0], b[3] - b[1]) < 60:
        return None
    f = Face(bbox=np.asarray(b[:4], np.float32))
    lm = eng.lmk3d.get(img, f)
    pose = f.get("pose")
    if pose is None or abs(pose[1]) > (35 if loose else 25) or abs(pose[0]) > (28 if loose else 20):
        return None
    Q = _shape_frame(lm)[:, :2]
    mouth = np.linalg.norm(Q[66] - Q[62]) / (np.linalg.norm(Q[54] - Q[48]) + 1e-9)
    if mouth > (0.35 if loose else 0.15):
        return None
    w = float(np.exp(-((pose[1] / 15) ** 2 + (pose[0] / 12) ** 2) / 2))  # 正面ほど重く
    gray = cv2.cvtColor(img[int(max(b[1], 0)):int(b[3]), int(max(b[0], 0)):int(b[2])], cv2.COLOR_BGR2GRAY)
    return shape_features(lm), w, float(gray.mean()) if gray.size else None


def face_stats(eng, img):
    """似やすさの予想用: いちばん大きい顔の大きさ（短い辺・ピクセル）と向き"""
    from insightface.app.common import Face
    fs = eng.detect(img)
    if not fs:
        return None
    b, _, _ = max(fs, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    f = Face(bbox=np.asarray(b[:4], np.float32))
    eng.lmk3d.get(img, f)
    pose = f.get("pose")
    return {"size": float(min(b[2] - b[0], b[3] - b[1])), "yaw": None if pose is None else float(pose[1]),
            "pitch": None if pose is None else float(pose[0])}


def summarize_stats(rows, n_frames):
    rows = [r for r in rows if r]
    if not rows:
        return {"seen": 0}
    sz = sorted(r["size"] for r in rows)
    fr = [r for r in rows if r["yaw"] is not None and abs(r["yaw"]) < 20 and abs(r["pitch"]) < 20]
    return {"seen": round(len(rows) / max(n_frames, 1), 2), "size_med": round(sz[len(sz) // 2]), "frontal": round(len(fr) / len(rows), 2)}


def average_shape(rows):
    """[(特徴, 重み, 明るさ)] → {"shape": 平均, "n": 枚数, "bright": [明るさ…]}（外れた顔は外して平均し直す）"""
    rows = [r for r in rows if r]
    if not rows:
        return None
    keys = list(rows[0][0])
    X = np.array([[r[0][k] for k in keys] for r in rows]); W = np.array([r[1] for r in rows]) + 1e-6
    m = np.median(X, 0)
    keep = (np.abs(X / m - 1) < 0.2).all(1)
    if keep.sum() >= max(1, len(rows) // 2):
        X, W = X[keep], W[keep]
    avg = (X * W[:, None]).sum(0) / W.sum()
    return {"shape": {k: round(float(v), 4) for k, v in zip(keys, avg)}, "n": int(len(X)),
            "bright": [round(r[2]) for r in rows if r[2] is not None]}


def shape_compat(me, other):
    """本人と入れ替え先の顔の形の近さ（0〜100）と、大きく違う所"""
    ks = [k for k in me if k in other]
    d = {k: (other[k] - me[k]) / me[k] for k in ks}
    sigma = 0.07  # 人による違いの目安（7%）
    score = 100 * float(np.exp(-0.5 * np.mean([(v / sigma) ** 2 for v in d.values()])))
    big = sorted(d.items(), key=lambda kv: -abs(kv[1]))[:3]
    return round(score), [{"k": k, "name": SHAPE_NAMES.get(k, k), "pct": round(v * 100)} for k, v in big if abs(v) >= 0.04]


def main_person(eng, conv, total, samples=8):
    """動画の主役（一番大きく写っている時間が長い人）の顔の特徴"""
    cap = cv2.VideoCapture(conv)
    embs = []
    for i in np.linspace(0, total - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        ds = eng.detect(fr)
        if ds:
            b, sc, k = max(ds, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
            embs.append(eng.embed(fr, k))
    cap.release()
    if not embs:
        raise ValueError("動画から顔が見つかりませんでした")
    embs = np.array(embs)
    # いちばん多く似た顔が出てくるものを主役に
    best = int(np.argmax([(embs @ e > 0.4).sum() for e in embs]))
    group = embs[embs @ embs[best] > 0.4]
    ref = group.mean(0)
    return ref / np.linalg.norm(ref)


def render_range(eng, conv, fps, a, b, src_emb, ref, opts, out_path, progress=None, warm=12, scores=None, scenes=None,
                 jitter=None):
    """conv の a〜b-1 コマ目を入れ替えて out_path（H.264）へ。前の warm コマは追跡を安定させるためだけに使う"""
    cap = cv2.VideoCapture(conv)
    start = max(0, a - warm)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    tracker = Tracker(eng, opts.get("mode", "largest"), ref, fps)
    tracker.flow_w = float(opts.get("kps_flow", 0.6))
    tracker.mp_w = float(opts.get("mp_kps", 0))
    enc, done, t0 = None, 0, time.time()
    prev = None  # ちらつき・ブレの測定用（1 つ前のコマの元と結果）
    last = None
    for i in range(start, b):
        ok, frame = cap.read()
        if not ok:
            # 動画の情報より実際のコマが少ない時（最後の 1〜2 コマ）: 担当分が空にならないよう、読めた最後のコマを使う
            if enc is None and last is not None:
                frame = last.copy()
            else:
                break
        last = frame
        if i < a:  # 慣らし（追跡だけ）
            tracker.step(frame)
            continue
        orig = frame.copy() if jitter is not None else None
        judge_src = frame.copy() if (scores is not None and done % 15 == 0) else None  # 判定は入れ替え前のコマで（処理で書き換わるため）
        eng._last_fake = None
        out = process_video_frame(eng, tracker, frame, src_emb, opts)
        if jitter is not None:
            k = getattr(eng, "_last_kps", None)
            if k is not None and prev is not None:
                # 同じ位置合わせで比べる: (結果の変化) − (元の映像の変化) が大きいほど、入れ替えで生まれたブレ
                ca = lambda im: align(im, k, "arcface", 128)[0].astype(np.float32)
                d = np.abs((ca(out) - ca(prev[1])) - (ca(orig) - ca(prev[0])))
                row_j = [round(float(d[24:110, 16:112].mean()), 3), round(float(d[38:64, 24:104].mean()), 3)]
                # 外まわり（おでこ・生え際・輪郭）: 顔の中央より外で、入れ替えで変わった所だけ
                co = lambda im: align(im, k, "arcface_out", 160)[0].astype(np.float32)
                oo, po, ooo, ppo = co(out), co(prev[1]), co(orig), co(prev[0])
                de = np.abs((oo - po) - (ooo - ppo)).mean(2)
                chg = (np.abs(oo - ooo).max(2) > 4) | (np.abs(po - ppo).max(2) > 4)
                _, Mi = align(orig, k, "arcface", 128); _, Mo = align(orig, k, "arcface_out", 160)
                box = cv2.transform(cv2.transform(np.float32([[[16, 24], [112, 24], [112, 110], [16, 110]]]), cv2.invertAffineTransform(Mi)), Mo)[0]
                inner = np.zeros((160, 160), np.uint8); cv2.fillConvexPoly(inner, box.astype(np.int32), 1)
                band = chg & (inner == 0)
                if band.sum() > 30:
                    row_j.append(round(float(de[band].mean()), 3))
                # 動き補正つきのちらつき（形を変える処理があっても正しく測れる）:
                # 前のコマを、そのものの動き（オプティカルフロー）で今のコマに合わせ、残った差を元の映像と比べる
                try:
                    def werr(cur, pre):
                        gc = cv2.cvtColor(np.clip(cur, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
                        gp = cv2.cvtColor(np.clip(pre, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
                        fl = dis_flow().calc(gc, gp, None)
                        yy_, xx_ = np.mgrid[0:160, 0:160].astype(np.float32)
                        wp = cv2.remap(pre, xx_ + fl[..., 0], yy_ + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                        return np.abs(cur - wp).mean(2)
                    fm = cv2.dilate(inner, np.ones((15, 15), np.uint8)) > 0  # 顔のまわりまで
                    while len(row_j) < 3:
                        row_j.append(None)
                    row_j.append(round(float(werr(oo, po)[fm].mean() - werr(ooo, ppo)[fm].mean()), 3))
                    # 動きのずれ（不自然な動き・遅れ・ぬるっとした揺れ）: 仕上がりの動きと元の映像の動きの差（ピクセル）
                    g_ = lambda x: cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
                    fo_ = dis_flow().calc(g_(oo), g_(po), None); fr_ = dis_flow().calc(g_(ooo), g_(ppo), None)
                    row_j.append(round(float(np.linalg.norm(fo_ - fr_, axis=2)[fm].mean()), 3))
                except Exception as e:
                    print("flow jitter skipped:", e, flush=True)
                jitter.append(row_j)
            prev = (orig, out.copy()) if k is not None else None
            eng._last_kps = None
        if enc is None:
            h, w = out.shape[:2]
            enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                    "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                    "-crf", "14", "-pix_fmt", "yuv420p", out_path], stdin=subprocess.PIPE)
        enc.stdin.write(out.tobytes())
        done += 1
        if scores is not None and done % 15 == 1:  # 似ている度と場面の状態をときどき記録（学習の材料）
            t_j = time.time()
            try:
                row = eng.judge(out, judge_src if judge_src is not None else frame, src_emb)
            except Exception as e:
                print("judge skipped:", e, flush=True)
                row = None
            lap("11_判定・記録", t_j)
            if row is not None:
                row["f"] = i
                if row.get("arc") is not None:
                    scores.append(row["arc"])
                if scenes is not None:
                    scenes.append(row)
        if progress:
            progress(done, b - a, time.time() - t0)
    cap.release()
    if enc is None:
        raise ValueError("動画を読み込めませんでした")
    enc.stdin.close()
    enc.wait()
    return done


def finish_video(segments, src, out_path, tmp, opts=None):
    """分担して作った動画をつなぎ、元の音をつける（トリミングした範囲の音だけ）"""
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{s}'\n" for s in segments)
    joined = os.path.join(tmp, "joined.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined], check=True)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", joined],
                         capture_output=True, text=True).stdout.strip()
    # 音は元の動画から。長さは映像に合わせる（音が短くてもコマを落とさない）
    sdur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
                                capture_output=True, text=True).stdout.strip() or 0)
    t0, t1 = trim_range(opts or {}, sdur)
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", joined, *trim_args(t0, t1, sdur), "-i", src,
                        "-map", "0:v:0", "-map", "1:a:0?",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", *(["-t", dur] if dur else []),
                        "-movflags", "+faststart", out_path])
    if r.returncode != 0:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", joined, "-c", "copy", "-movflags", "+faststart", out_path], check=True)


def sample_score(eng, path, src_emb, n=6):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    scores = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            s = eng.similarity(fr, src_emb)
            if s is not None:
                scores.append(s)
    cap.release()
    return round(sum(scores) / len(scores)) if scores else None


def make_engine(opts):
    eng = Engine(boost=2 if opts.get("quality") == "high" else 1,
                 model=opts.get("model") if opts.get("model") in HYPER else "inswapper")
    eng.enhancer = opts.get("enhancer") if opts.get("enhancer") in ("codeformer", "gpen", "gfpgan") else "gpen"  # 既定: GPEN（顔が大きい時だけ使う）
    eng.use_hrffa = bool(opts.get("hrffa", True))
    return eng
