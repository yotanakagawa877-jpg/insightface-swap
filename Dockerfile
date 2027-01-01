# 顔入れ替えサーバー用の「全部そろった部屋」（コンテナ）
# Python・部品・AIモデルを最初から入れておき、各サーバーの準備時間を短くする。
# プログラム本体（engine/）は入れず、毎回最新のものを使う。写真・動画・パスワードも入らない。
# 髪型ごと入れ替え（試験中）の画像 AI を動かす道具 stable-diffusion.cpp（CPU 用。動作を確かめた版に固定）
FROM python:3.11-slim AS sdcpp
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates \
 && git clone -q https://github.com/leejet/stable-diffusion.cpp /src && git -C /src checkout -q 400a530 \
 && git -C /src submodule update --init --depth 1 ggml \
 && cmake -S /src -B /b -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
      -DSD_OPENSSL=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF \
 && cmake --build /b -j"$(nproc)" --target sd-cli \
 && mkdir -p /out && cp /b/bin/sd-cli /out/

FROM python:3.11-slim

COPY --from=sdcpp /out/ /opt/sd/
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git curl build-essential libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY engine/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir "numpy<2.3" cython setuptools wheel \
 && pip install --no-cache-dir --no-build-isolation insightface==0.7.3 \
 && pip install --no-cache-dir -r /tmp/requirements.txt \
 && pip install --no-cache-dir --no-deps mediapipe==0.10.32 absl-py flatbuffers \
 && apt-get purge -y build-essential && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# AI モデル（入れ替え・高画質化・ランドマーク・顔パーツ・遮蔽物・顔検出）
ENV FS_MODEL_DIR=/models
COPY engine/swap.py /tmp/engine/swap.py
RUN python -c "import sys; sys.path.insert(0, '/tmp/engine'); import swap; [swap.ensure_model(n) for n in swap.CORE_MODELS]; \
from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); swap.mp_landmarker()" \
 && rm -rf /tmp/engine

RUN git config --global --add safe.directory '*' \
 && git config --global user.name "faceswap-bot" \
 && git config --global user.email "41898282+github-actions[bot]@users.noreply.github.com"
