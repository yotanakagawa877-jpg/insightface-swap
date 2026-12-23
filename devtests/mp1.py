"""MediaPipe の 3D 解析が動くか・速さ・取れる情報（公開の見本画像だけを使う。数字だけを出す）"""
import os, sys, time, glob
sys.path.insert(0, "engine")
import numpy as np, cv2, swap, insightface
d = os.path.join(os.path.dirname(insightface.__file__), "data", "images")
print("images", sorted(os.path.basename(x) for x in glob.glob(d + "/*"))[:10])
eng = swap.make_engine({"model": "hyperswap"})
img = cv2.imread(os.path.join(d, "t1.jpg"))
fs = eng.detect(img)
print("faces", len(fs))
for b, _, k in fs[:3]:
    t = time.time(); r = swap.mp_face(img, b); dt = time.time() - t
    if r is None:
        print("mp none"); continue
    top = sorted(r["bs"].items(), key=lambda x: -x[1])[:5]
    print("pts", r["p"].shape, "time", round(dt, 3), "z range", round(float(np.ptp(r["p"][:, 2])), 1), "top bs", [(k_, round(v, 2)) for k_, v in top],
          "M", None if r["M"] is None else np.round(r["M"][:3, 3], 1).tolist())
t = time.time()
for _ in range(10):
    swap.mp_face(img, fs[0][0])
print("avg time", round((time.time() - t) / 10, 4))
