"""3D の光の合わせ込み（relight）の試験。公開の見本画像だけを使い、数字だけを出す"""
import os, sys, time
sys.path.insert(0, "engine")
import numpy as np, cv2, swap, insightface
d = os.path.join(os.path.dirname(insightface.__file__), "data", "images")
eng = swap.make_engine({"model": "hyperswap"})
src = cv2.imread(os.path.join(d, "Tom_Hanks_54745.png"))
src = cv2.copyMakeBorder(cv2.resize(src, (336, 336), interpolation=cv2.INTER_CUBIC), 150, 150, 150, 150, cv2.BORDER_REPLICATE)
pe, _, _ = eng.source_embedding([src])
for name in ("t1.jpg", "mask_white.jpg", "mask_black.jpg", "Tom_Hanks_54745.png"):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        continue
    t1 = cv2.imread(p); t1 = cv2.resize(t1, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for rl in (0, 0.5, 1.0):
        t = time.time()
        data, _ = swap.run_image(eng, cv2.imencode(".jpg", t1)[1].tobytes(), pe, {"model": "hyperswap", "mode": "largest", "hairline": False, "enhance": 0, "texture": 100, "relight": rl})
        dt = time.time() - t
        out = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        r = eng.judge(out, t1, pe) or {}
        print(name, "relight", rl, "time", round(dt, 2), {k: r.get(k) for k in ("sf", "col", "col_patch", "seam", "sharp_nat", "ghost")}, flush=True)
# ping 0101
