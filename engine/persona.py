"""本人専用の「入れ替え調整」（入れ替えモデル HyperSwap 1a そのものを、本人向けに少しだけ調整する）

考え方:
- HyperSwap は「本人らしさの特徴（512個の数字）」を、各層の小さな変換（42か所）で「描き方の指示」にして顔を描く。
- その指示の「ずれ」（42か所×最大1024個のかたより＝約4万個の数字）だけを、本人用に学習する。
  - 入れ替え先の顔 → 本人に入れ替えた時、顔認証 AI が「本人だ」と判定するように（輪郭・パーツの描き方も含めて）
  - 本人の顔 → 本人に入れ替えた時、元の顔と同じになるように（細部・肌・目元）
  - 元のモデルの出力から離れすぎないように（表情・向き・光の当たり方を崩さない）
- 本体の重さは変わらないので、生成の速さは同じ。保存するのは「ずれ」だけ（数百KB）。
- 合否は、学習に一切使わない入れ替え先の顔で、別系統の顔認証（SFace）が 1 点以上上がった時だけ。
"""
import io
import json
import time

import numpy as np

MODEL_FILE = "hyperswap_1a_256.onnx"
MODEL_KEY = "hyperswap"   # 調整が使える入れ替えモデル（1a だけ）


def gemm_map(onnx_model):
    """torch の引数名（onnx2torch の名前）→ ONNX の初期値の名前（かたより）"""
    out = {}
    for n in onnx_model.graph.node:
        if n.op_type == "Gemm" and len(n.input) > 2:
            key = n.name.lstrip("/").replace(".", "/") + "/Gemm.bias"
            key = key.replace("/Gemm/Gemm.bias", "/Gemm.bias")
            out[key] = n.input[2]
    return out


def to_fp32(m):
    """半精度（fp16）の ONNX を 32bit に直す（学習用。GitHub のサーバーの CPU は半精度の計算がとても遅いため）"""
    from onnx import TensorProto, numpy_helper
    for i in m.graph.initializer:
        if i.data_type == TensorProto.FLOAT16:
            i.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(i).astype(np.float32), i.name))
    for n in m.graph.node:
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to" and a.i == TensorProto.FLOAT16:
                a.i = TensorProto.FLOAT
            if a.type == onnx_attr_tensor() and a.t.data_type == TensorProto.FLOAT16:
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
    return m


def onnx_attr_tensor():
    from onnx import AttributeProto
    return AttributeProto.TENSOR


def adjusted_model_bytes(model_path, deltas):
    """元の ONNX に「ずれ」を足した ONNX（メモリ上）→ onnxruntime にそのまま渡せる"""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(model_path)
    inits = {i.name: i for i in m.graph.initializer}
    for name, d in deltas.items():
        if name not in inits:
            continue
        a = numpy_helper.to_array(inits[name])
        new = (a.astype(np.float32) + np.asarray(d, np.float32)).astype(a.dtype)
        inits[name].CopyFrom(numpy_helper.from_array(new, name))
    return m.SerializeToString()


def pack(deltas, meta):
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k.replace("/", "|"): np.asarray(v, np.float32) for k, v in deltas.items()})
    return json.dumps(meta).encode() + b"\n" + buf.getvalue()


def unpack(data):
    head, rest = data.split(b"\n", 1)
    z = np.load(io.BytesIO(rest))
    return {k.replace("|", "/"): z[k] for k in z.files}, json.loads(head)


def _prep(c):
    import torch
    x = (c[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


def _img(t):
    return (t[0].detach().float().numpy().transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)[:, :, ::-1] * 255


def train(model_path, arc_path, person_emb, me_tr, tgt_tr, tgt_val, ident, budget_sec=3300, lr=1e-3,
          eval_every=300, log=print, seed=0, init=None):
    """me_tr: 本人の顔（256px）, tgt_tr: 練習用の入れ替え先の顔, tgt_val: 途中の見極め用（最良の時点を残す）
    ident(画像) → (ArcFace, SFace) の本人らしさ。→ (ずれ {ONNXの名前: 配列}, 記録)"""
    import onnx
    import onnx2torch
    import torch
    import torch.nn.functional as F
    import refine
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 2))
    rng = np.random.default_rng(seed)
    m = to_fp32(onnx.load(model_path))
    names = gemm_map(m)
    net = onnx2torch.convert(m).eval().float()
    del m
    import gc
    gc.collect()
    for n, p in net.named_parameters():
        p.requires_grad_(n in names)
    params = [(n, p) for n, p in net.named_parameters() if n in names]
    base = [p.detach().float().clone() for _, p in params]
    # 学習は 32bit の控えで行い、毎回モデルに書き戻す
    master = [b.clone().requires_grad_(True) for b in base]
    if init:  # 前の調整から続きを学習する（素材が増えた時の学び直し）
        with torch.no_grad():
            for (n, p), mm in zip(params, master):
                d = init.get(names[n])
                if d is not None and tuple(np.shape(d)) == tuple(mm.shape):
                    mm.add_(torch.from_numpy(np.asarray(d, np.float32)))
                    p.copy_(mm.to(p.dtype))
    opt = torch.optim.Adam(master, lr=lr)
    arc = onnx2torch.convert(arc_path).eval()
    for q in arc.parameters():
        q.requires_grad_(False)
    grid = torch.from_numpy(refine._id_grid())
    pe = person_emb / np.linalg.norm(person_emb)
    src = torch.from_numpy(pe.astype(np.float32))[None]
    pe_t = torch.from_numpy(pe.astype(np.float32))

    def run(c):
        o = net(src, _prep(c))
        return (o[0] if isinstance(o, (list, tuple)) else o).float()

    with torch.no_grad():
        base_out = {("t", i): run(c) for i, c in enumerate(tgt_tr)}

    def score(cs):
        with torch.no_grad():
            r = np.array([ident(_img(run(c))) for c in cs])
        return r.mean(0)

    def snapshot():
        return [mm.detach().clone() for mm in master]

    hist = []
    v0 = score(tgt_val)
    best = (float(0.35 * v0[0] + 0.65 * v0[1]), 0, snapshot())
    hist.append({"step": 0, "arc": round(float(v0[0]) * 100, 2), "sf": round(float(v0[1]) * 100, 2)})
    log(f"調整前（見極め用 {len(tgt_val)}顔）: ArcFace {v0[0] * 100:.1f} SFace {v0[1] * 100:.1f}")
    t0 = time.time()
    step = 0
    while time.time() - t0 < budget_sec:
        cross = (not me_tr) or rng.random() < 0.65
        if cross:  # 入れ替え先 → 本人（顔認証で本人と判定されるように・元の出力から離れすぎない）
            i = int(rng.integers(len(tgt_tr)))
            out = run(tgt_tr[i])
            ref = base_out[("t", i)]
            lreg = (out - ref).abs().mean()
            f = arc(F.grid_sample(out, grid, align_corners=True))
            lid = 1 - (F.normalize(f, dim=1)[0] @ pe_t)
            loss = lid + 0.5 * lreg
        else:      # 本人 → 本人（元の顔と同じに）
            i = int(rng.integers(len(me_tr)))
            y = me_tr[i]
            out = run(y)
            yt = _prep(y).float()
            f = arc(F.grid_sample(out, grid, align_corners=True))
            lid = 1 - (F.normalize(f, dim=1)[0] @ pe_t)
            loss = (out - yt).abs().mean() + 0.5 * lid
        for _, p in params:
            p.grad = None
        loss.backward()
        for (_, p), mm in zip(params, master):
            mm.grad = p.grad.float()
        gn = torch.nn.utils.clip_grad_norm_(master, 1.0)
        if torch.isfinite(gn):
            opt.step()
            with torch.no_grad():
                for (_, p), mm in zip(params, master):
                    p.copy_(mm.to(p.dtype))
        step += 1
        if step % 50 == 0:
            log(f"学習 {step}（{time.time() - t0:.0f}秒）本人らしさの損失 {float(lid):.3f}")
        if step % eval_every == 0:
            v = score(tgt_val)
            s = float(0.35 * v[0] + 0.65 * v[1])
            hist.append({"step": step, "arc": round(float(v[0]) * 100, 2), "sf": round(float(v[1]) * 100, 2)})
            log(f"見極め {step}: ArcFace {v[0] * 100:.1f} SFace {v[1] * 100:.1f}")
            if s > best[0]:
                best = (s, step, snapshot())
    # 一番良かった時点に戻す
    deltas = {}
    for (n, _), b, mm in zip(params, base, best[2]):
        d = (mm.detach() - b).numpy()
        if np.abs(d).max() > 0:
            deltas[names[n]] = d
    import gc
    gc.collect()
    return deltas, {"steps": step, "best_step": best[1], "hist": hist}


def evaluate(model_path, deltas, person_emb, crops, ident, base_sess=None, adj_sess=None):
    """onnxruntime で、元のモデルと調整後のモデルの本人らしさを比べる（本番と同じ動き方で）。
    メモリを節約するため、読み込み済みのセッションがあれば使う"""
    import gc
    import onnxruntime as ort
    gc.collect()
    pe = (person_emb / np.linalg.norm(person_emb)).reshape(1, -1).astype(np.float32)
    s0 = base_sess or ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    s1 = adj_sess or ort.InferenceSession(adjusted_model_bytes(model_path, deltas), providers=["CPUExecutionProvider"])
    r0, r1, diff = [], [], []
    for c in crops:
        x = ((c[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        y0 = s0.run(None, {"source": pe, "target": x})[0]
        y1 = s1.run(None, {"source": pe, "target": x})[0]
        a = (y0[0].transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)[:, :, ::-1] * 255
        b = (y1[0].transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)[:, :, ::-1] * 255
        r0.append(ident(a)); r1.append(ident(b)); diff.append(float(np.abs(a - b).mean()))
    return np.mean(r0, 0), np.mean(r1, 0), float(np.mean(diff))
