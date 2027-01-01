"""髪型ごと入れ替え（試験中）の動作確認。最も軽い条件（512px・4回）で 1 枚だけ作る。
数字だけを出す（顔の画像は残さない）: かかった時間・作り直した範囲・本人らしさ（ArcFace）・髪色の近さ"""
import os
import sys
import tempfile
import time

sys.path.insert(0, "engine")
import numpy as np  # noqa: E402

import headswap  # noqa: E402
import run_jobs  # noqa: E402
import swap  # noqa: E402

PID, TID = "pmx4a0zh7", "tmx4am1ow"
t_all = time.time()
eng = swap.make_engine({"model": "hyperswap"})
photos = [swap.read_image(b) for _, b in run_jobs.read_photos(run_jobs._pdir(PID))]
photos = [p for p in photos if p is not None]
print("本人写真", len(photos))
meta, data = swap.load_target(".", TID, os.environ["FS_PASSWORD"])
tmp = tempfile.mkdtemp()
src, conv, fps, total = swap.normalize_video(data, {"trim": [0, 1], "max_side": 720}, tmp)
frame = headswap.read_frame(conv, headswap.pick_key_frame(eng, conv, total))
print("入れ替え先のコマ", frame.shape)


def emb_of(img):
    d = headswap.pick_face(eng, img)
    return None if d is None else eng.embed(img, d[2])


mine = [e for e in (emb_of(p) for p in photos[:12]) if e is not None]
me = np.mean(mine, 0)
me /= np.linalg.norm(me)
ref = headswap.pick_reference(eng, photos)
print("見本の切り出し", ref.shape)
t = time.time()
out, info = headswap.swap_head(eng, frame, ref, size=512, steps=4)
print("作り直し", round(time.time() - t), "秒", info)
print("変わった画素の割合", round(float((np.abs(out.astype(int) - frame).max(2) > 12).mean()), 3))
for name, im in (("元", frame), ("髪型ごと", out)):
    e = emb_of(im)
    print(name, "本人らしさ(ArcFace)", None if e is None else round(float(e @ me) * 100, 1))
    d = headswap.pick_face(eng, im)
    if d is not None:
        crop, M, seg = eng.head_parse(im, d[2])
        st = eng.hair_stats(crop, seg)
        print(name, "髪の量", round(float((seg == 17).mean()), 3), "髪色Lab", None if st is None else [round(float(v)) for v in st["hair"]])
pd = headswap.pick_face(eng, ref)
if pd is not None:
    crop, M, seg = eng.head_parse(ref, pd[2])
    st = eng.hair_stats(crop, seg)
    print("本人の見本", "髪の量", round(float((seg == 17).mean()), 3), "髪色Lab", None if st is None else [round(float(v)) for v in st["hair"]])
print("全体", round(time.time() - t_all), "秒")
