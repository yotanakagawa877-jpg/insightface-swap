"""GitHub Actions から呼ばれる係（v2: 動画は何台ものサーバーで分担）

  prep    … 一番古い未処理ジョブを選び、写真なら single、動画なら分担の割り振りを決める
  single  … 写真を1台で仕上げる
  shard   … 動画の a〜b コマ目を入れ替え、暗号化して受け渡し用に置く
  merge   … 分担した動画をつなぎ、音をつけ、暗号化して結果として保存
  cleanup … 古いジョブの削除・履歴のまとめ直し・次のジョブの開始

係どうしの受け渡しは、ジョブごとの一時ブランチ（x/<id>/...）で行う（artifact より速い）。
公開リポジトリなので受け渡すファイルはすべて暗号化し、終わったらブランチは消す。ログにも写真・動画・顔の情報は出さない。
ジョブごとに別々の実行になるので、何件送っても順番待ちにならず同時に進む。
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swap  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = os.path.join(ROOT, "jobs")
KEEP_DAYS = 7
REPO = os.environ.get("GITHUB_REPOSITORY", "")
TOKEN = os.environ.get("GH_TOKEN", "")
MAIN_REPO = os.environ.get("MAIN_REPO") or REPO            # 作業用サーバーから見た「本体」のリポジトリ
OUT_REMOTE = os.environ.get("OUT_REMOTE") or "origin"      # 受け渡しファイルを置く先（作業用サーバーは自分のリポジトリ）
MACHINE_TOKEN = os.environ.get("MACHINE_TOKEN", "")        # 自動処理用アカウントの鍵（作業用サーバーに分担を頼む時だけ）
PASSWORD = os.environ.get("FS_PASSWORD", "")
X = os.environ.get("FS_XFER", "/tmp/xfer")  # 受け渡し用フォルダ（中身はすべて暗号化）
FRAMES_PER_SHARD = 10  # 1台あたりの最小コマ数（これより細かくすると準備時間ばかりになる）
MAX_SHARDS = 20        # GitHub 無料プランで同時に動かせる上限（1 アカウントあたり）
SEC_PER_FRAME = 4.5  # 時間の目安（GitHub の無料サーバー 1 台・標準）
ENGINE_REST = "本人写真の分析・向き合わせ + 3D ランドマーク + XSeg 遮蔽物 + BiSeNet + 肌の質感・ボケ・ノイズ合わせ + GFPGAN 1.4 + 判定: ArcFace・SFace・見た目（髪色・おでこ・輪郭）"
MODEL_NAMES = {"hyperswap": "HyperSwap 1a", "hyperswap_1b": "HyperSwap 1b", "hyperswap_1c": "HyperSwap 1c"}
# 結果に残さない設定（本人の写真・入れ替え先・内部用）
_NOT_SETTINGS = {"profile", "target_ref", "save_target", "hair_ref", "variants", "bench"}


def model_name(opts):
    return MODEL_NAMES.get(opts.get("model"), "InsightFace inswapper_128")


def engine_name(opts, refiner=None, persona=False):
    r = (" + 本人専用の入れ替え調整" if persona else "") + (" + 本人専用モデル" if refiner else "")
    return f"{model_name(opts)}{r} + {ENGINE_REST}"


def settings_of(opts):
    """今回の設定（数字・文字だけ）。あとで 2 本を比べた時に「何が違ったか」を出すため"""
    out = {k: v for k, v in opts.items() if not k.startswith("_") and k not in _NOT_SETTINGS
           and isinstance(v, (int, float, str, bool)) and not isinstance(v, dict)}
    out["model_name"] = model_name(opts)
    if isinstance(opts.get("trim"), list):
        out["trim"] = opts["trim"]
    return out


def refine_summary(stats):
    """コマごとの見張りの結果をまとめる: どれだけ使ったか・点がどれだけ動いたか"""
    n = sum(x.get("n", 0) for x in stats)
    if not n:
        return None
    return {"frames": n, "on_pct": round(100 * sum(x.get("on", 0) for x in stats) / n),
            "avg": round(sum(x.get("applied", 0) for x in stats) / n, 2),
            "gain": round(100 * sum(x.get("gain", 0) for x in stats) / n, 2)}


class Cancelled(Exception):
    pass


SAVED = ("jobs", "profiles", "targets", "bench", "train", "shapes")
LABELS = "ABCDEFGH"  # 自分で書き込むフォルダ
PROFILES = os.path.join(ROOT, "profiles")


def saved_paths():
    """git add に渡すフォルダ（まだ無いフォルダを渡すと git が止まるので、あるものだけ）"""
    return [p for p in SAVED if os.path.exists(os.path.join(ROOT, p))] or ["jobs"]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, check=check, capture_output=True, text=True)


def _snapshot():
    """jobs/ の中でまだ保存していない変更（書いた・消した）を控える"""
    git("add", "-A", *saved_paths())
    snap = {}
    for line in git("diff", "--cached", "--name-status", "--no-renames").stdout.splitlines():
        st, path = line.split("\t", 1)
        if st == "D":
            snap[path] = None
        else:
            with open(os.path.join(ROOT, path), "rb") as f:
                snap[path] = f.read()
    return snap


def _apply(snap):
    for path, data in snap.items():
        full = os.path.join(ROOT, path)
        if data is None:
            if os.path.exists(full):
                os.remove(full)
        else:
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as f:
                f.write(data)


def sync():
    """GitHub の最新に合わせる（自分のまだ保存していない変更は残す）。
    同時に動く他のジョブや、履歴のまとめ直しがあっても壊れない"""
    snap = _snapshot()
    git("fetch", "-q", "--depth=1", "origin", "main", check=False)
    git("reset", "-q", "--hard", "origin/main", check=False)
    _apply(snap)


def push(message):
    import random
    for i in range(25):  # 同時に多くの作業が保存する時でも諦めないように（待ち時間に揺らぎを入れて、ぶつかり続けないように）
        git("add", "-A", *saved_paths())
        if git("diff", "--cached", "--quiet", check=False).returncode == 0:
            return
        git("commit", "-q", "-m", message)
        if git("push", "-q", "origin", "HEAD:main", check=False).returncode == 0:
            return
        # 他の書き込みと重なった → 自分の変更を控えて、最新に乗せ直してもう一度
        snap = {}
        for line in git("diff", "--name-status", "--no-renames", "HEAD~1", "HEAD", "--", *SAVED, check=False).stdout.splitlines():
            st, path = line.split("\t", 1)
            snap[path] = None if st == "D" else open(os.path.join(ROOT, path), "rb").read()
        git("fetch", "-q", "--depth=1", "origin", "main", check=False)
        git("reset", "-q", "--hard", "origin/main", check=False)
        _apply(snap)
        time.sleep(min(20, 1 + i * 1.5) * random.uniform(0.5, 1.5))
    raise RuntimeError("結果を保存（push）できませんでした")


def write_status(jid, **kw):
    p = os.path.join(JOBS, jid, "status.json")
    st = {}
    if os.path.exists(p):
        with open(p) as f:
            st = json.load(f)
    st.update(kw, updated=now())
    with open(p, "w") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def set_output(**kw):
    with open(os.environ.get("GITHUB_OUTPUT", "/dev/null"), "a") as f:
        for k, v in kw.items():
            f.write(f"{k}={v}\n")


def cancel_requested(jid):
    if os.path.exists(os.path.join(JOBS, jid, "cancel")):
        return True
    if not (REPO and TOKEN):
        return False
    req = urllib.request.Request(f"https://api.github.com/repos/{MAIN_REPO}/contents/jobs/{jid}/cancel?ref=main",
                                 headers={"Authorization": f"Bearer {TOKEN}"}, method="HEAD")
    try:
        urllib.request.urlopen(req, timeout=10)
        return True
    except Exception:
        return False


def cost_factor(opts):
    """設定ごとの重さ（標準=1）。見積もりと実績の記録をそろえるため"""
    q = 2.0 if opts.get("quality") == "high" else 1.0
    if opts.get("model") == "hyperswap":
        q *= 0.8
    if opts.get("expression_mode") == "full":
        q *= 2.5
    return q


def calibration():
    """最近の動画の実績（1コマの秒数・準備の秒数・仕上げの秒数）の中央値。なければ控えめな初期値"""
    spf, slow, setup, merge_s = [], [], [], []
    for jid in sorted(os.listdir(JOBS) if os.path.isdir(JOBS) else [], reverse=True):
        p = os.path.join(JOBS, jid, "status.json")
        if not os.path.exists(p) or os.path.exists(os.path.join(ROOT, "bench", jid + ".json")):
            continue  # 比較テスト（何通りも作る）は時間の見込みに使わない
        try:
            with open(p) as f:
                c = (json.load(f).get("report") or {}).get("calib")
        except Exception:
            continue
        if c:
            spf.append(c["spf"]); slow.append(c.get("slow", c["spf"] * 1.35))
            setup.append(c["setup"]); merge_s.append(c["merge"])
        if len(spf) >= 6:
            break
    med = lambda v, d: sorted(v)[len(v) // 2] if v else d
    return {"spf": med(spf, 6.5), "slow": med(slow, 8.5), "setup": med(setup, 90), "merge": med(merge_s, 60)}


def stalled(jid, minutes=20):
    """status.json がない、または長い間更新されていない（実行が途中で消えた）ジョブ"""
    p = os.path.join(JOBS, jid, "status.json")
    if not os.path.exists(p):
        t = dt.datetime.strptime(jid[:15], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
        return time.time() - t > 10 * 60
    with open(p) as f:
        st = json.load(f)
    # 手元の写しが古いことがある（ちょうど別の実行が終わった直後など）→ 最新の状態を読み直してから決める
    git("fetch", "-q", "--depth=1", "origin", "main", check=False)
    latest = git("show", f"origin/main:jobs/{jid}/status.json", check=False)
    if latest.returncode == 0:
        try:
            st = json.loads(latest.stdout)
        except Exception:
            pass
    elif git("cat-file", "-e", "origin/main:jobs/" + jid, check=False).returncode != 0:
        return False  # もう消えている（終わって片付いた）
    if st.get("state") in ("done", "error", "cancelled"):
        return False
    quiet = time.time() - dt.datetime.fromisoformat(st["updated"]).timestamp()
    if quiet <= minutes * 60:
        return False
    if st.get("phase") == "swap":
        # 分担中は status.json が長く更新されないことがある（サーバーの空き待ち・長い動画）。
        # 受け渡し用の一時ブランチが残っている間は、まだ動いているとみなす（3 時間まで）
        try:
            alive = git("ls-remote", "--heads", "origin", f"refs/heads/x/{jid}/*", check=False).stdout.strip()
        except Exception:
            alive = ""
        if alive and quiet < 3 * 3600:
            return False
    return True


def pending():
    out = []
    for jid in sorted(os.listdir(JOBS)) if os.path.isdir(JOBS) else []:
        d = os.path.join(JOBS, jid)
        if os.path.isdir(d) and swap.input_parts(d) and not os.path.exists(os.path.join(d, "result.bin")):
            out.append(jid)
    return out


def remove_inputs(jid):
    d = os.path.join(JOBS, jid)
    for p in swap.input_parts(d) if os.path.isdir(d) else []:
        os.remove(p)


def finish(jid, state, msg, **kw):
    sync()
    if not os.path.isdir(os.path.join(JOBS, jid)):
        return  # ページから削除済み
    remove_inputs(jid)
    write_status(jid, state=state, msg=msg, finished=now(), **kw)
    push(f"{state} {jid}")


def error_text(e):
    return str(e) if isinstance(e, ValueError) else f"エラー: {type(e).__name__}: {e}"


def put_branch(ref, files):
    """暗号化したファイルを、一時ブランチ ref に 1 コミットで置く（他の係と書き込みがぶつからない）"""
    lines = []
    for name, data in files.items():
        os.makedirs(X, exist_ok=True)
        p = os.path.join(X, name)
        with open(p, "wb") as f:
            f.write(swap.encrypt(data, PASSWORD))
        blob = git("hash-object", "-w", p).stdout.strip()
        lines.append(f"100644 blob {blob}\t{name}\n")
    tree = subprocess.run(["git", "mktree"], cwd=ROOT, input="".join(lines), capture_output=True, text=True, check=True).stdout.strip()
    c = git("commit-tree", tree, "-m", "受け渡し（暗号化済み）").stdout.strip()
    for i in range(5):
        if git("push", "-q", "-f", OUT_REMOTE, f"{c}:refs/heads/{ref}", check=False).returncode == 0:
            return
        time.sleep(2 + i * 2)
    raise RuntimeError("受け渡しファイルを置けませんでした")


_empty_tree = []


def report_progress(jid, i, done, total, spf, prep=False):
    """各サーバーの進み具合を、一時ブランチ x/<id>/p<i> のコミットの文言で知らせる（数字だけ・すぐ消える）。
    ページは 1 回の問い合わせで全サーバーの進み具合を読める"""
    try:
        if not _empty_tree:
            _empty_tree.append(subprocess.run(["git", "mktree"], cwd=ROOT, input="", capture_output=True, text=True).stdout.strip())
        m = {"d": done, "t": total, "s": round(spf, 2), "at": int(time.time())}
        if prep:
            m["p"] = 1  # 起動して準備中（動画の読み込み・写真の分析）
        msg = json.dumps(m)
        c = git("commit-tree", _empty_tree[0], "-m", msg).stdout.strip()
        git("push", "-q", "-f", OUT_REMOTE, f"{c}:refs/heads/x/{jid}/p{i:03d}", check=False)
    except Exception:
        pass  # 進み具合の報告は失敗しても処理は続ける


def get_branches(prefix, remote="origin"):
    """prefix/* の一時ブランチを全部取ってくる → {ブランチ名の最後: {ファイル名: 復号した中身}}"""
    space = "remotes" if remote == "origin" else "worker"
    git("fetch", "-q", "--depth=1", remote, f"+refs/heads/{prefix}/*:refs/{space}/{prefix}/*", check=False)
    out = {}
    for ref in git("for-each-ref", "--format=%(refname)", f"refs/{space}/{prefix}/").stdout.split():
        key = ref.rsplit("/", 1)[-1]
        if key.startswith("p") and key != "plan":
            continue
        out[key] = {}
        if key.startswith("e"):  # 作業用サーバーからの「失敗しました」の知らせ（中身なし）
            continue
        for name in git("ls-tree", "--name-only", ref).stdout.split():
            data = subprocess.run(["git", "show", f"{ref}:{name}"], cwd=ROOT, capture_output=True, check=True).stdout
            out[key][name] = swap.decrypt(data, PASSWORD)
    return out


# ---------------------------------------------------------------- 作業用サーバー（自動処理用アカウント）
def worker_repo():
    """設定済みなら 'アカウント/リポジトリ'（worker/status.json は設定の時に書かれる）"""
    try:
        with open(os.path.join(ROOT, "worker", "status.json")) as f:
            st = json.load(f)
        repo = st["repo"] if st.get("ok") and MACHINE_TOKEN else None
    except Exception:
        return None
    if repo and not _worker_alive(repo):
        print("作業用サーバーに届かないので、今回は使いません:", repo, flush=True)
        return None
    return repo


_alive = {}


def _worker_alive(repo):
    """作業用サーバーが使える状態か（アカウントが止められた・リポジトリが見えない時は使わない）"""
    if repo not in _alive:
        ok = False
        try:
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}",
                                         headers={"Authorization": f"Bearer {MACHINE_TOKEN}", "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                info = json.loads(r.read())
            # 結果の受け取りは公開の URL から読むので、公開で見えることも確かめる
            ok = not info.get("private") and git("ls-remote", "--heads", worker_url(repo), check=False).returncode == 0
        except Exception:
            ok = False
        _alive[repo] = ok
    return _alive[repo]


def worker_url(repo, token=None):
    return f"https://x-access-token:{token}@github.com/{repo}.git" if token else f"https://github.com/{repo}.git"


def dispatch_worker(repo, jid, include):
    """作業用サーバーに、担当分（コマの範囲）を頼む"""
    body = json.dumps({"event_type": "shard", "client_payload": {
        "jid": jid, "main": MAIN_REPO, "matrix": json.dumps({"include": include})}}).encode()
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/dispatches", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {MACHINE_TOKEN}", "Accept": "application/vnd.github+json"})
    urllib.request.urlopen(req, timeout=20)


def delete_worker_branches(repo, prefix):
    """作業用サーバー側の一時ブランチを消す（git の認証は本体の鍵が優先されるので、API で消す）"""
    try:
        refs = [r.split("refs/heads/", 1)[1] for r in git("ls-remote", "--heads", worker_url(repo)).stdout.split()
                if r.startswith(f"refs/heads/{prefix}/")]
        for ref in refs:
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/git/refs/heads/{ref}", method="DELETE",
                                         headers={"Authorization": f"Bearer {MACHINE_TOKEN}", "Accept": "application/vnd.github+json"})
            try:
                urllib.request.urlopen(req, timeout=20)
            except Exception:
                pass
    except Exception:
        pass


def delete_branches(prefix):
    refs = [r.split("refs/heads/", 1)[1] for r in git("ls-remote", "--heads", "origin", f"refs/heads/{prefix}/*").stdout.split()
            if r.startswith("refs/heads/")]
    if refs:
        git("push", "-q", "origin", "--delete", *refs, check=False)


# ---------------------------------------------------------------- 顔プロフィール（人ごとに写真と分析を貯める）
def _pdir(pid):
    if not pid or not all(c.isalnum() or c in "-_" for c in pid):
        raise ValueError("プロフィールの名前が不正です")
    return os.path.join(PROFILES, pid)


def _read_enc(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "rb") as f:
        return swap.decrypt(f.read(), PASSWORD)


def _write_enc(path, plain):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(swap.encrypt(plain, PASSWORD))


CHUNK = 20 * 1024 * 1024


def read_photos(d):
    """プロフィールの写真（暗号化・20MB ずつに分けて保存。古い photos.bin にも対応）→ [(meta, bytes)]"""
    parts = sorted(p for p in (os.listdir(d) if os.path.isdir(d) else []) if p.startswith("photos.") and p != "photos.bin")
    if parts:
        data = b"".join(open(os.path.join(d, p), "rb").read() for p in parts)
        return list(swap.unpack(swap.decrypt(data, PASSWORD))[1])
    old = _read_enc(os.path.join(d, "photos.bin"))
    return list(swap.unpack(old)[1]) if old else []


def write_photos(d, files):
    os.makedirs(d, exist_ok=True)
    enc = swap.encrypt(swap.pack({"kind": "profile"}, files), PASSWORD)
    for p in os.listdir(d):
        if p.startswith("photos."):
            os.remove(os.path.join(d, p))
    for i in range(0, len(enc), CHUNK):
        with open(os.path.join(d, f"photos.{i // CHUNK:03d}"), "wb") as f:
            f.write(enc[i:i + CHUNK])


def profile_items(opts):
    """保存済みの分析結果。分析のやり方が変わっていたら、保存済みの写真を分析し直す（その写真を返す）"""
    pr = opts.get("profile") or {}
    if not pr.get("id"):
        return [], []
    d = _pdir(pr["id"])
    bank = _read_enc(os.path.join(d, "bank.bin"))
    bank = json.loads(bank) if bank else {"ver": 0, "items": []}
    if bank.get("ver") == swap.ANALYSIS_VER:
        return bank["items"], []
    files = read_photos(d)
    if not files:
        return [], []
    imgs = [swap.read_image(b) for _, b in files]
    return [], [im for im in imgs if im is not None]


def head_refs(opts, sources, limit=16):
    """髪型ごと入れ替えの見本にする本人写真（今回の写真＋顔プロフィールの写真）"""
    imgs = list(sources)
    pr = opts.get("profile") or {}
    if pr.get("id") and len(imgs) < limit:
        try:
            for _, b in read_photos(_pdir(pr["id"]))[-(limit - len(imgs)):]:
                im = swap.read_image(b)
                if im is not None:
                    imgs.append(im)
        except Exception:
            traceback.print_exc()
    return imgs


def head_swap_photo(eng, opts, sources, data, jid):
    """写真の髪型ごと入れ替え（試験中）。失敗しても通常の入れ替えは続ける"""
    import headswap
    write_status(jid, msg="髪型ごと作り直し中…（20分ほど）", progress=35)
    push(f"status {jid}")
    try:
        ref = headswap.pick_reference(eng, head_refs(opts, sources))
        img = swap.limit_size(swap.read_image(data), 4096)
        out, hinfo = headswap.swap_head(eng, img, ref, size=int(opts.get("head_size", 512)), steps=int(opts.get("head_steps", 4)))
        ok, buf = swap.cv2.imencode(".png", out)
        return buf.tobytes(), hinfo
    except Exception as e:
        traceback.print_exc()
        return data, {"error": error_text(e)[:200]}


def _small_jpeg(data):
    img = swap.read_image(data)
    if img is None:
        return None
    img = swap.limit_size(img, 1600)
    ok, buf = swap.cv2.imencode(".jpg", img, [swap.cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


def _angles(items):
    """向きごとの枚数と、足りない向きの助言"""
    bins = {"正面": 0, "左向き": 0, "右向き": 0, "上向き": 0, "下向き": 0}
    for it in items:
        y, p = (it.get("pose") or [0, 0, 0])[1], (it.get("pose") or [0, 0, 0])[0]
        if abs(y) < 15 and abs(p) < 12:
            bins["正面"] += 1
        if y <= -15:
            bins["左向き"] += 1
        if y >= 15:
            bins["右向き"] += 1
        if p >= 12:
            bins["上向き"] += 1
        if p <= -12:
            bins["下向き"] += 1
    tips = [k for k, v in bins.items() if v == 0]
    return bins, tips


def update_profile(opts, new_items, raw, rebank, jid, info, scenes):
    """入れ替えが終わったら、プロフィールに今回の写真・分析・記録を足す（全部暗号化）"""
    pr = opts.get("profile") or {}
    if not pr.get("id"):
        return
    if opts.get("bench"):  # 比較テストはプロフィールの記録を増やさない（アプリの読み込みが重くなるため）
        if rebank is not None:  # ただし写真の分析し直しの結果だけは保存（次から毎回分析し直さずに済む）
            sync()
            _write_enc(os.path.join(_pdir(pr["id"]), "bank.bin"), json.dumps({"ver": swap.ANALYSIS_VER, "items": rebank}).encode())
            push(f"profile {pr['id']} analysis")
        return
    sync()
    d = _pdir(pr["id"])
    pinfo = _read_enc(os.path.join(d, "info.bin"))
    pinfo = json.loads(pinfo) if pinfo else {"name": pr.get("name") or "名前なし", "created": now(), "history": []}
    if pr.get("name"):
        pinfo["name"] = pr["name"]
    bank = _read_enc(os.path.join(d, "bank.bin"))
    bank = json.loads(bank) if bank else {"ver": swap.ANALYSIS_VER, "items": []}
    if rebank is not None:  # 保存済みの写真を新しいやり方で分析し直した結果
        bank = {"ver": swap.ANALYSIS_VER, "items": rebank}
    files = read_photos(d)
    known = [swap.np.array(it["emb"], swap.np.float32) for it in bank["items"] if it.get("emb") is not None]
    added = 0
    for it, data in zip(new_items, raw):
        if it.get("emb") is None or it.get("skip"):
            continue  # 顔が見つからない・写りが悪い・別人っぽい写真は貯めない
        e = swap.np.array(it["emb"], swap.np.float32)
        if any(float(e @ k) > 0.995 for k in known):
            continue  # 同じ写真
        small = _small_jpeg(data)
        if small is None:
            continue
        j = swap.item_to_json(it)
        j.pop("no", None); j.pop("saved", None)
        j["added"] = now()
        bank["items"].append(j)
        files.append(({"role": "photo", "name": f"{len(files) + 1:03d}.jpg", "type": "image/jpeg", "added": now()}, small))
        known.append(e)
        added += 1
    if added or rebank is not None:
        write_photos(d, files)
        _write_enc(os.path.join(d, "bank.bin"), json.dumps(bank).encode())
    bins, tips = _angles(bank["items"])
    best = max((it for it in bank["items"] if it.get("thumb")), key=lambda it: it.get("q", 0), default=None)
    if best is not None:  # カードに出す顔（一番写りの良い写真）
        pinfo["thumb"] = best["thumb"]
    keep = {k: opts.get(k) for k in ("quality", "enhance", "texture", "expression_mode", "model", "hairline", "hair_color", "contour")}
    pinfo.update(count=len(bank["items"]), angles=bins, tips=tips, updated=now())
    pinfo["history"] = (pinfo.get("history", []) + [{"job": jid, "at": now(), "opts": keep, "judges": info.get("judges"),
                                                     "added": added}])[-200:]
    _write_enc(os.path.join(d, "info.bin"), json.dumps(pinfo, ensure_ascii=False).encode())
    _write_enc(os.path.join(d, f"log-{jid}.bin"), json.dumps({"opts": keep, "judges": info.get("judges"), "scenes": scenes},
                                                             ensure_ascii=False).encode())
    push(f"profile {pr['id']} {jid}")


def judges_summary(scenes):
    """場面ごとの記録 → 3 つの判定の平均（輪郭・髪・おでこはまとめて「見た目」）"""
    out = {}
    for k in ("arc", "sf", "hair", "fore", "jaw", "size", "yaw", "arc_orig", "sf_orig", "arc_k", "sf_k", "arc_r", "sf_r", "arc_n", "sf_n", "occ_cov", "hair_cov", "keep_fore", "keep_jaw", "keep_eye", "skin_fore", "skin_jaw", "seam", "col", "sharp", "sharp_out", "sharp_nat", "col_patch", "ghost", "pg_brow", "pg_eye", "pg_nose", "pg_mouth", "pg_outline", "n_faces", "swap_hit", "out_frame", "mobj", "rec_brow", "rec_eye", "rec_nose", "rec_mouth", "rec_face"):
        v = [r[k] for r in scenes if r.get(k) is not None]
        if v:
            out[k] = round(sum(v) / len(v), 2 if k in ("seam", "col", "col_patch") or k.startswith("rec_") else None)
    cl = [r for r in scenes if r.get("closed") is not None]
    if cl:  # 目を閉じた場面: 割合と、その場面だけの似ている度・目元が元のまま残った割合
        out["closed_pct"] = round(100 * sum(r["closed"] for r in cl) / len(cl))
        for k in ("sf_k", "keep_eye", "ghost"):
            v = [r[k] for r in cl if r["closed"] and r.get(k) is not None]
            if v:
                out[k + "_closed"] = round(sum(v) / len(v))
    big = [r for r in scenes if (r.get("size") or 0) >= 250]  # ドアップ（顔が 250px 以上）の場面だけの記録
    if big:
        out["big_pct"] = round(100 * len(big) / len(scenes))
        for k in ("sf_k", "sharp_nat", "col_patch", "ghost", "keep_fore", "keep_eye"):
            v = [r[k] for r in big if r.get(k) is not None]
            if v:
                out[k + "_big"] = round(sum(v) / len(v), 1)
    for name, cond in (("front", lambda r: abs(r.get("yaw", 0)) < 15), ("side", lambda r: abs(r.get("yaw", 0)) >= 30),
                       ("occ", lambda r: (r.get("occ") or 0) >= 0.1)):  # 正面・横顔・隠れた場面ごとの似ている度
        sub = [r for r in scenes if r.get("yaw") is not None and r.get("sf_k") is not None and cond(r)]
        if sub:
            out[name + "_pct"] = round(100 * len(sub) / len(scenes))
            out["sf_k_" + name] = round(sum(r["sf_k"] for r in sub) / len(sub), 1)
    look = [out[k] for k in ("hair", "fore", "jaw") if k in out]
    if look:
        out["look"] = round(sum(look) / len(look))
    return out


def profile_refiner(opts):
    """本人専用の仕上げ AI（あれば）。暗号化して保存してある"""
    pr = opts.get("profile") or {}
    if not pr.get("id") or not opts.get("refine", True):
        return None
    data = _read_enc(os.path.join(_pdir(pr["id"]), "refiner.bin"))
    if not data:
        return None
    import refine
    return refine.Refiner(data)


def auto_test(pid, variants=None):
    """学習が終わったら、最後に保存した入れ替え先の 3 秒で「専用モデルなし／あり」を本番と同じ流れで作る。
    設定は、この人の一番新しい結果と同じにする（違いが専用モデルだけになるように）"""
    tdir = os.path.join(ROOT, "targets")
    tids = sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []
    if not tids:
        return
    base = {"mode": "largest", "quality": "normal", "enhance": 30, "texture": 70, "keep_mouth": True, "max_side": 1080,
            "contour": 0, "model": "hyperswap", "expression_mode": "off"}
    latest = ""
    for j in os.listdir(JOBS) if os.path.isdir(JOBS) else []:
        try:
            with open(os.path.join(JOBS, j, "status.json")) as f:
                rep = json.load(f).get("report") or {}
        except Exception:
            continue
        if rep.get("profile") == pid and rep.get("settings") and not rep.get("bench") and j > latest:
            latest = j
            base = {k: v for k, v in rep["settings"].items() if k not in ("model_name", "trim", "refine", "refine_strength", "swapadj")}
    bid = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    os.makedirs(os.path.join(ROOT, "bench"), exist_ok=True)
    with open(os.path.join(ROOT, "bench", f"{bid}.json"), "w") as f:
        json.dump({"profile": pid, "target": tids[-1], "trim": [0, 3], "base": base,
                   "variants": variants or [{"refine": False}, {"refine": True}]}, f, ensure_ascii=False)
    make_bench_job(bid)
    # GITHUB_TOKEN での push では本番の流れが動かないので、直接起動する
    body = json.dumps({"ref": "main", "inputs": {"jid": bid}}).encode()
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/actions/workflows/swap.yml/dispatches", data=body,
                                 method="POST", headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    urllib.request.urlopen(req, timeout=20)
    print("自動比較テストを開始:", bid, flush=True)


def split_holdout(crops, group, pos, rng):
    """確認用の取り分け。隣のコマが学習と確認の両方に入ると「覚えただけ」でも合格してしまうので、素材ごと分ける。
    - 動画が 2 本以上: 1 本を丸ごと確認用に
    - 動画が 1 本: 後ろ 25% を確認用に（境目の前後 2 秒は使わない）
    - 写真: 4 枚以上なら 4 枚に 1 枚を確認用に
    → (確認用の番号, 学習用の番号, 説明)"""
    idx = list(range(len(crops)))
    g = [group[c[2]] for c in crops]
    t = [pos[c[2]] for c in crops]
    vids = sorted({x for x in g if not x.startswith("photo")})
    photos = sorted({x for x in g if x.startswith("photo")}, key=lambda x: int(x[5:]))
    va, drop, how = set(), set(), []
    if len(vids) >= 2:
        cnt = {v: g.count(v) for v in vids}
        pick = min(vids, key=lambda v: abs(cnt[v] - 0.2 * len(crops)))
        va |= {k for k in idx if g[k] == pick}
        how.append("動画1本を丸ごと")
    elif len(vids) == 1:
        ts = sorted(t[k] for k in idx if g[k] == vids[0])
        cut = ts[int(len(ts) * 0.75)] if ts else 0
        va |= {k for k in idx if g[k] == vids[0] and t[k] >= cut + 8}
        drop |= {k for k in idx if g[k] == vids[0] and cut - 8 <= t[k] < cut + 8}
        how.append("動画の後ろ4分の1")
    if len(photos) >= 4:
        held = set(photos[3::4])
        va |= {k for k in idx if g[k] in held}
        how.append(f"写真{len(held)}枚")
    tr = [k for k in idx if k not in va and k not in drop]
    if len(va) < 3 or len(tr) < 8:  # 素材が少なすぎて分けられない時だけ、無作為に（その旨を記録）
        order = list(rng.permutation(len(crops)))
        nv = max(3, len(crops) // 7)
        return order[:nv], order[nv:], "素材が少ないため無作為（参考程度）"
    return sorted(va), tr, "・".join(how)


def adapt_to_compat(jid, opts):
    """顔の形の相性が低い入れ替え先では、元の映像を戻す処理を弱めて本人らしさを優先する（adapt=True の時）。
    相性が良い入れ替え先は今まで通り（自然さ優先）"""
    if not opts.get("adapt", True):  # 品質ループ 11 回の結果、標準でオン（相性 56 未満だけ・元の目は戻す）
        return
    cp = _compat_of(jid) or {}
    sc = cp.get("score")
    if sc is None or sc >= float(opts.get("adapt_below", 56)):
        return
    opts.update(texture=min(int(opts.get("texture", 70)), 35), enhance=min(int(opts.get("enhance", 30)), 15),
                keep_surface=False, _adapted=sc)
    if int(opts.get("adapt_level", 2)) >= 2:  # さらに強く: 髪・遮る物の見分けもゆるめ、元の目も戻さない
        opts.update(hair_thresh=float(opts.get("adapt_hair", 0.5)), occ_min=float(opts.get("adapt_occ", 0.4)))
        if not opts.get("adapt_keep_eyes", True):
            opts["keep_eyes"] = False
    print("相性が低いので本人らしさ優先:", sc, flush=True)


def reenact_source(eng, opts, images):
    """動きを借りる方式の時: 本人の写真（今回の写真＋保存済みの写真）から、動かす元の 1 枚を選ぶ"""
    if opts.get("method") != "reenact":
        return
    imgs = list(images)
    pr = opts.get("profile") or {}
    if pr.get("id"):
        imgs += [im for im in (swap.read_image(b) for _, b in read_photos(_pdir(pr["id"]))) if im is not None]
    eng.set_reenact_source(imgs)


def profile_persona(opts):
    """本人専用の入れ替え調整（あれば・HyperSwap 1a の時だけ）"""
    pr = opts.get("profile") or {}
    if not pr.get("id") or not opts.get("swapadj", True) or opts.get("model") not in ("hyperswap", None):
        return None
    data = _read_enc(os.path.join(_pdir(pr["id"]), "swapadj.bin"))
    if not data:
        return None
    import persona
    deltas, _ = persona.unpack(data)
    k = float(opts.get("swapadj_scale", 1.0))  # 調整の効かせ具合（比較テスト用）
    return deltas if k == 1.0 else {n: d * k for n, d in deltas.items()}


def _profile_videos(pid, every=0.25, max_frames=400):
    """プロフィールに追加した本人の動画から、コマを取り出す"""
    d = _pdir(pid)
    names = sorted(p for p in os.listdir(d) if p.startswith("vid-")) if os.path.isdir(d) else []
    groups = {}
    for p in names:
        groups.setdefault(p.rsplit(".", 1)[0], []).append(p)
    frames = []
    cap_each = max(60, max_frames // max(len(groups), 1))  # 動画ごとに均等に（後の動画が使われないことがないように）
    for g, parts in sorted(groups.items()):
        data = b"".join(open(os.path.join(d, p), "rb").read() for p in sorted(parts))
        _, files = swap.unpack(swap.decrypt(data, PASSWORD))
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "v.mov")
        with open(path, "wb") as f:
            f.write(files[0][1])
        cap = swap.cv2.VideoCapture(path)
        fps = cap.get(swap.cv2.CAP_PROP_FPS) or 30
        step = max(1, int(round(fps * every)))
        i = got = 0
        while got < cap_each:
            ok, fr = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append((swap.limit_size(fr, 1280), g, i // step))
                got += 1
            i += 1
        cap.release()
        shutil.rmtree(tmp, ignore_errors=True)
    return frames


def train_persona(pid, req, d, t_begin):
    """本人専用の入れ替え調整を学習する（train/<id>.json: {"profile": id, "kind": "swap", "budget": 秒}）
    確かめ方: 入れ替え先は「練習用」「見極め用（途中で一番良い時点を選ぶ）」「最終確認用（学習にも選択にも使わない）」に分ける"""
    import persona
    import refine
    st_path = os.path.join(d, "swapadj.json")

    def status(**kw):
        sync()
        old = {}
        try:
            with open(st_path) as f:
                old = json.load(f)
        except Exception:
            old = {}
        if kw.get("state") == "running" and kw.get("started"):
            old = {}
        old.update(kw, at=now())
        with open(st_path, "w") as f:
            json.dump(old, f, ensure_ascii=False)
        push(f"swapadj status {pid}")

    try:
        status(state="running", msg="準備中（本人の写真・動画と、保存した入れ替え先を集めています）", progress=2, started=now())
        bank = json.loads(_read_enc(os.path.join(d, "bank.bin")) or b'{"items": []}')
        items = [it for it in bank["items"] if it.get("emb") is not None and not it.get("skip")]
        if not items:
            raise ValueError("プロフィールに写真がありません")
        E = swap.np.array([it["emb"] for it in items], swap.np.float32)
        q = swap.np.array([max(it.get("q", 0.1), 0.02) for it in items], swap.np.float32)
        pe = refine._norm((E * q[:, None]).sum(0))
        sfs = [swap.np.asarray(it["sf"], swap.np.float32) for it in items if it.get("sf") is not None]
        sf_ref = refine._norm(swap.np.mean(sfs, 0)) if sfs else None
        eng = swap.make_engine({"model": "hyperswap"})
        photos = [im for im in (swap.read_image(b) for _, b in read_photos(d)) if im is not None]
        vids = _profile_videos(pid)
        imgs = photos + [f for f, _, _ in vids]
        group = [f"photo{k}" for k in range(len(photos))] + [g for _, g, _ in vids]
        pos = [0] * len(photos) + [t for _, _, t in vids]
        me = refine.face_crops(eng, imgs, with_idx=True)
        rng = swap.np.random.default_rng(0)
        me_va_i, me_tr_i, how = split_holdout(me, group, pos, rng) if len(me) >= 8 else ([], list(range(len(me))), "なし")
        me_tr = [me[k][0] for k in me_tr_i]
        me_va = [me[k][0] for k in me_va_i]
        # 入れ替え先: 1 本を丸ごと最終確認用に（3 本以上ある時は 3 本に 1 本）。残りはコマを交互に練習用・見極め用へ
        tdir = os.path.join(ROOT, "targets")
        tids = sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []
        per_t = []
        for tid2 in tids[-9:]:
            try:
                meta, data = swap.load_target(ROOT, tid2, PASSWORD)
                frames = _video_frames(data, 24) if swap.is_video(meta) else [swap.read_image(data)]
                cs = [c for c, _ in refine.face_crops(eng, [f for f in frames if f is not None])]
                if cs:
                    per_t.append(cs)
            except Exception:
                traceback.print_exc()
        if not per_t:
            raise ValueError("保存した入れ替え先がありません（「次も使う」で 2 本以上保存してから）")
        if len(per_t) >= 2:
            test_idx = set(range(1, len(per_t), 3)) or {len(per_t) - 1}
            test = [c for k in sorted(test_idx) for c in per_t[k]]
            rest = [c for k in range(len(per_t)) if k not in test_idx for c in per_t[k]]
            t_how = f"入れ替え先 {len(test_idx)}本を丸ごと"
        else:
            cs = per_t[0]; n3 = len(cs) // 3
            test, rest = cs[-n3:], cs[:-n3 - 2] if n3 > 2 else cs[:-n3]
            t_how = "入れ替え先の後ろ 3分の1"
        tr, val = rest[0::2], rest[1::2]
        if len(tr) < 4 or len(val) < 2 or len(test) < 3:
            raise ValueError("入れ替え先の顔が少なすぎます（動画の入れ替え先を 2 本以上保存してください）")

        def ident(c):
            return eng.id_scores(c, pe) if sf_ref is None else _ident_sf(eng, c, pe, sf_ref)

        steps_log = [0.0]

        def log(m):
            print(m, flush=True)
            if (m.startswith("見極め") or m.startswith("学習")) and time.time() - steps_log[0] > 240:
                steps_log[0] = time.time()
                el = time.time() - t0
                status(msg=m, progress=min(90, 8 + int(82 * el / budget)))

        budget = int(req.get("budget", 55 * 60))
        status(msg=f"学習中（本人の顔 {len(me_tr)}枚・入れ替え先 練習{len(tr)}／見極め{len(val)}／最終確認{len(test)}顔）", progress=8)
        t0 = time.time()
        old_blob = _read_enc(os.path.join(d, "swapadj.bin"))
        old_deltas = persona.unpack(old_blob)[0] if old_blob else None
        deltas, info = persona.train(swap.ensure_model(persona.MODEL_FILE), eng.rec.model_file, pe, me_tr, tr, val, ident,
                                     budget_sec=budget, lr=float(req.get("lr", 1e-3)), log=log,
                                     init=old_deltas if req.get("warm", True) else None)
        status(msg="最終確認中（学習に使っていない入れ替え先で、本番と同じ動き方で比べています）", progress=92)
        if not deltas:
            raise ValueError("学習で良くなる時点がありませんでした")
        import onnxruntime as ort
        adj = ort.InferenceSession(persona.adjusted_model_bytes(swap.ensure_model(persona.MODEL_FILE), deltas),
                                   providers=["CPUExecutionProvider"])
        b0, b1, px = persona.evaluate(None, deltas, pe, test, ident, eng.swap_sess, adj)
        m0, m1, _ = persona.evaluate(None, deltas, pe, me_va, ident, eng.swap_sess, adj) if me_va else (None, None, 0)
        sf_gain, arc_gain = float(b1[1] - b0[1]) * 100, float(b1[0] - b0[0]) * 100
        ok = sf_gain >= 1.0 and arc_gain >= 0.0 and (m0 is None or m1[1] >= m0[1] - 0.005)
        old_gain = None
        if ok and old_deltas:  # 前の調整より良い時だけ入れ替える（同じ最終確認用の顔で比べる）
            del adj
            adj_old = ort.InferenceSession(persona.adjusted_model_bytes(swap.ensure_model(persona.MODEL_FILE), old_deltas),
                                           providers=["CPUExecutionProvider"])
            _, bo, _ = persona.evaluate(None, old_deltas, pe, test, ident, eng.swap_sess, adj_old)
            old_gain = float(bo[1] - b0[1]) * 100
            ok = sf_gain >= old_gain + 0.2
        old = _read_enc(os.path.join(d, "swapadj.bin"))
        if ok:
            _write_enc(os.path.join(d, "swapadj.bin"),
                       persona.pack(deltas, {"at": now(), "sf_gain": round(sf_gain, 1), "model": persona.MODEL_KEY}))
        res = dict(state="done" if ok else "rejected", progress=100,
                   msg=("できました。この人を選ぶと自動で使います" if ok else
                        ("前の調整より良くならなかったので、前のものを使い続けます" if old else
                         "効果が足りなかったので使いません（入れ替え先を増やす・本人の素材を増やすと上がることがあります）")),
                   test_how=t_how, me_how=how, test_faces=len(test),
                   sf_before=round(float(b0[1]) * 100, 1), sf_after=round(float(b1[1]) * 100, 1),
                   arc_before=round(float(b0[0]) * 100, 1), arc_after=round(float(b1[0]) * 100, 1),
                   sf_gain=round(sf_gain, 1), arc_gain=round(arc_gain, 1), pixel_change=round(px, 1),
                   steps=info["steps"], best_step=info["best_step"], hist=info["hist"], old_gain=old_gain,
                   warm=bool(old_deltas and req.get("warm", True)),
                   minutes=round((time.time() - t_begin) / 60))
        if m0 is not None:
            res.update(me_sf_before=round(float(m0[1]) * 100, 1), me_sf_after=round(float(m1[1]) * 100, 1))
        status(**res)
        if ok and req.get("auto_test", True):
            try:
                auto_test(pid, [{"swapadj": False}, {"swapadj": True}])
            except Exception:
                traceback.print_exc()
    except Exception as e:
        traceback.print_exc()
        status(state="error", msg=error_text(e)[:200], progress=100)


def _ident_sf(eng, c, pe, sf_ref):
    eng.sf_ref = sf_ref
    return eng.id_scores(c, pe)


def train():
    """本人専用の仕上げ AI を CPU で鍛える（train/<id>.json: {"profile": id}）"""
    import refine
    msg = os.environ.get("COMMIT_MSG", "")
    tid = msg.split()[1] if msg.startswith("train ") else None
    if not tid:
        return
    with open(os.path.join(ROOT, "train", f"{tid}.json")) as f:
        req = json.load(f)
    pid = req["profile"]
    d = _pdir(pid)
    st_path = os.path.join(d, "refine.json")
    t_begin = time.time()

    def status(**kw):
        sync()
        old = {}
        if os.path.exists(st_path):
            try:
                with open(st_path) as f:
                    old = json.load(f)
            except Exception:
                old = {}
        old.update(kw, at=now())
        with open(st_path, "w") as f:
            json.dump(old, f, ensure_ascii=False)
        push(f"train status {pid}")

    if req.get("kind") == "swap":
        return train_persona(pid, req, d, t_begin)
    try:
        status(state="running", msg="準備中（本人の写真・動画を集めています）", progress=2, started=now())
        bank = json.loads(_read_enc(os.path.join(d, "bank.bin")) or b'{"items": []}')
        items = [it for it in bank["items"] if it.get("emb") is not None and not it.get("skip")]
        if not items:
            raise ValueError("プロフィールに写真がありません")
        E = swap.np.array([it["emb"] for it in items], swap.np.float32)
        q = swap.np.array([max(it.get("q", 0.1), 0.02) for it in items], swap.np.float32)
        pe = refine._norm((E * q[:, None]).sum(0))
        photos = [im for im in (swap.read_image(b) for _, b in read_photos(d)) if im is not None]
        n_photo = len(photos)
        vids = _profile_videos(pid)  # [(コマ, 動画の名前, 何枚目)]
        imgs = photos + [f for f, _, _ in vids]
        src_group = [f"photo{k}" for k in range(n_photo)] + [g for _, g, _ in vids]
        src_pos = [0] * n_photo + [t for _, _, t in vids]
        eng = swap.make_engine({"model": "hyperswap"})
        crops = refine.face_crops(eng, imgs, with_idx=True)  # [(切り抜き, 特徴, 元の画像の番号)]
        if len(crops) < int(req.get("min_faces", 8)):
            raise ValueError(f"学習に使える顔が少なすぎます（{len(crops)}枚）。本人の写真か短い動画を足してください")
        # 入れ替え先のコマ: 偶数番目は練習の「別人」に、奇数番目は本番形式の確認に（確認用は練習に一切使わない）
        others, tchk = [], []
        tdir = os.path.join(ROOT, "targets")
        tcount = 0
        for tid2 in sorted(os.listdir(tdir))[-8:] if os.path.isdir(tdir) else []:
            try:
                meta, data = swap.load_target(ROOT, tid2, PASSWORD)
                frames = []
                if swap.is_video(meta):
                    tmp = tempfile.mkdtemp(); path = os.path.join(tmp, "t.mov")
                    with open(path, "wb") as f:
                        f.write(data)
                    cap = swap.cv2.VideoCapture(path); n = int(cap.get(7)) or 1
                    for k in swap.np.linspace(0, n - 1, 12).astype(int):
                        cap.set(1, int(k)); ok_, fr = cap.read()
                        if ok_:
                            frames.append(swap.limit_size(fr, 1280))
                    cap.release(); shutil.rmtree(tmp, ignore_errors=True)
                else:
                    frames.append(swap.read_image(data))
                for c, e in refine.face_crops(eng, [f for f in frames if f is not None]):
                    (others if tcount % 2 == 0 else tchk).append((c, e))
                    tcount += 1
            except Exception:
                traceback.print_exc()
        rng = swap.np.random.default_rng(0)
        va_i, tr_i, how = split_holdout(crops, src_group, src_pos, rng)
        va, tr = [crops[k][:2] for k in va_i], [crops[k][:2] for k in tr_i]
        status(msg=f"学習用の組を作成中（顔 {len(crops)}枚・確認用に {len(va)}枚を取り分け：{how}）", progress=8)
        oth_e = [e for _, e in others]
        pairs = refine.make_pairs(eng, tr, pe, oth_e, rng, per=2 if len(tr) < 150 else 1)
        vpairs = refine.make_pairs(eng, va, pe, oth_e, rng, per=1)
        last = [0.0]

        def log(m):
            print(m, flush=True)
            if m.startswith("学習 ") and time.time() - last[0] > 300:
                last[0] = time.time()
                k = int(m.split()[1].split("/")[0])
                status(msg=f"学習中 {k}/{steps}", progress=10 + int(80 * k / steps))

        steps = int(req.get("steps", 4000))
        net = refine.train(pairs, steps=steps, budget_sec=int(req.get("budget", 3.5 * 3600)), log=log,
                           person_emb=pe, arc_path=getattr(eng.rec, "model_file", None))
        onnx = refine.export_onnx(net)
        R = refine.Refiner(onnx)
        from insightface.utils import face_align
        kp = (swap.TPL["arcface"] * refine.SIZE).astype(swap.np.float32)
        sfs = [swap.np.asarray(it["sf"], swap.np.float32) for it in items if it.get("sf") is not None]
        sf_ref = refine._norm(swap.np.mean(sfs, 0)) if sfs else None

        def ident(c):
            c112 = face_align.norm_crop(swap.np.clip(c, 0, 255).astype(swap.np.uint8), landmark=kp, image_size=112)
            a = float(refine._norm(eng.rec.get_feat(c112)[0]) @ pe)
            s_ = float(refine._norm(eng.sface().feature(c112).ravel()) @ sf_ref) if sf_ref is not None else a
            return a, s_

        status(msg="確認中（学習に使っていない顔・実際の入れ替え先で試しています）", progress=92)
        l_b = float(swap.np.mean([swap.np.abs(x.astype(float) - y).mean() for x, y in vpairs]))
        l_a = float(swap.np.mean([swap.np.abs(R(x) - y).mean() for x, y in vpairs]))
        real_b = swap.np.mean([ident(x) for x, _ in vpairs], 0)
        real_a = swap.np.mean([ident(R(x)) for x, _ in vpairs], 0)

        # 本番形式: 実際の入れ替え先の顔に本人を入れ替え、専用モデルあり（強さ半分・全部）／なしで比べる
        def prod_check(model):
            if model is None or not tchk:
                return None
            res = {0.0: [], 0.5: [], 1.0: []}
            for c, _ in tchk:
                fake = swap.np.clip(eng.swap_crop(c, pe, 1), 0, 255)
                dd = model.delta(fake)
                for k in res:
                    res[k].append(ident(fake + dd * k))
            return {k: swap.np.mean(v, 0) for k, v in res.items()}

        pc = prod_check(R)
        old_path = os.path.join(d, "refiner.bin")
        old_data = _read_enc(old_path)
        pc_old = None
        if old_data:
            try:
                pc_old = prod_check(refine.Refiner(old_data))
            except Exception:
                traceback.print_exc()

        def best_gain(p):  # (強さ, SFace の伸び, ArcFace の伸び)
            if p is None:
                return None
            k = max((0.5, 1.0), key=lambda x: p[x][1])
            return k, float(p[k][1] - p[0.0][1]), float(p[k][0] - p[0.0][0])

        g_new, g_old = best_gain(pc), best_gain(pc_old)
        # 合格の条件（全部満たした時だけ使う）:
        # 1) 学習に使っていない素材で、細部の誤差が 3% 以上減る
        # 2) 同じく、別系統の顔認証（SFace）の点が 0.5 以上上がる
        # 3) 実際の入れ替え先で、SFace が 1 以上上がり、ArcFace も 0.5 以上は下がらない（入れ替え先がない時は 1・2 だけ）
        # 4) 前の専用モデルがあれば、それより入れ替え先で良い
        # 0.3 点程度の伸びは誤差と区別できず、本番でも効かなかった（コマごとの見張りで 0% 使用）ので、1 点以上を条件に
        ok = l_a < l_b * 0.97 and real_a[1] >= real_b[1] + 0.005
        if g_new is not None:
            ok = ok and g_new[1] >= 0.01 and g_new[2] >= -0.005
        if ok and g_old is not None and g_new is not None:
            ok = g_new[1] > g_old[1]
        removed_old = False
        if ok:
            _write_enc(old_path, onnx)
        elif old_data and g_old is not None and g_old[1] < 0.0:
            # 前の専用モデルが、実際の入れ替え先で点を下げている → 使わない（消す）
            os.remove(old_path)
            removed_old = True
        if ok:
            msg = "できました"
        elif removed_old:
            msg = "効果が確認できなかったので使いません（前の専用モデルも点を下げていたので外しました）"
        elif old_data:
            msg = "前の専用モデルより良くならなかったので、前のものをそのまま使います"
        else:
            msg = "効果が確認できなかったので使いません（明るさ・場所・向きが違う写真や動画を足して再挑戦してください）"
        extra = {}
        if g_new is not None:
            extra.update(target_faces=len(tchk), strength=g_new[0], target_sf_gain=round(g_new[1] * 100, 1),
                         target_arc_gain=round(g_new[2] * 100, 1))
        if g_old is not None:
            extra.update(old_target_sf_gain=round(g_old[1] * 100, 1))
        status(state="done" if ok else "rejected", progress=100, msg=msg, holdout=how,
               l1_before=round(l_b, 2), l1_after=round(l_a, 2),
               arc_before=round(float(real_b[0]) * 100, 1), arc_after=round(float(real_a[0]) * 100, 1),
               sf_before=round(float(real_b[1]) * 100, 1), sf_after=round(float(real_a[1]) * 100, 1),
               faces=len(crops), photos=n_photo, videos=len({g for _, g, _ in vids}), removed_old=removed_old,
               minutes=round((time.time() - t_begin) / 60), model="hyperswap", **extra)
        if ok and req.get("auto_test", True):
            try:
                auto_test(pid)  # 本番と同じ流れで、あり／なしの比較テストを自動で作る
            except Exception:
                traceback.print_exc()
    except Exception as e:
        traceback.print_exc()
        status(state="error", msg=error_text(e)[:200], progress=100)


def padd():
    """本人の写真をまとめてプロフィールに追加（入れ替えはしない）。
    ページが profiles/<id>/add-<印>.NNN（暗号化）を置き、コミットの言葉が「profile add <id> <印>」"""
    msg = os.environ.get("COMMIT_MSG", "")
    if not msg.startswith("profile add "):
        return
    _, _, pid, stamp = msg.split()[:4]
    d = _pdir(pid)
    st_path = os.path.join(d, "add.json")

    def status(**kw):
        sync()
        with open(st_path, "w") as f:
            json.dump(dict(kw, at=now()), f, ensure_ascii=False)
        push(f"profile add status {pid}")

    try:
        parts = sorted(p for p in os.listdir(d) if p.startswith(f"add-{stamp}."))
        if not parts:
            raise ValueError("追加する写真が見つかりません")
        head, files = swap.unpack(swap.decrypt(b"".join(open(os.path.join(d, p), "rb").read() for p in parts), PASSWORD))
        status(state="running", msg=f"{len(files)}枚を分析中…", progress=5)
        raw = [b for _, b in files]
        imgs = [swap.read_image(b) for b in raw]
        ok_idx = [i for i, im in enumerate(imgs) if im is not None]
        eng = swap.make_engine({"model": "hyperswap"})
        bank = _read_enc(os.path.join(d, "bank.bin"))
        bank = json.loads(bank) if bank else {"ver": swap.ANALYSIS_VER, "items": []}
        extra = bank["items"] if bank.get("ver") == swap.ANALYSIS_VER else []
        # 保存済みの写真と一緒に分析する（別人っぽい写真を見分けるため）
        eng.source_embedding([imgs[i] for i in ok_idx], None, None, extra)
        new_items = [swap.item_to_json(it) for it in eng.new_items]
        before = len(bank["items"])
        opts = {"profile": {"id": pid, "name": head.get("name")}}
        rebank = None
        if bank.get("ver") != swap.ANALYSIS_VER or (not bank["items"] and read_photos(d)):
            # 分析のやり方が古い時は、保存済みの写真も分析し直す
            old = [im for im in (swap.read_image(b) for _, b in read_photos(d)) if im is not None]
            e2 = swap.make_engine({"model": "hyperswap"})
            e2.source_embedding(old)
            rebank = [swap.item_to_json(it) for it in e2.new_items]
        update_profile(opts, new_items, [raw[i] for i in ok_idx], rebank, f"add-{stamp}", {"judges": None}, [])
        sync()
        after = json.loads(_read_enc(os.path.join(d, "bank.bin")) or b'{"items": []}')
        added = len(after["items"]) - (len(rebank) if rebank is not None else before)
        reasons = {}
        if len(ok_idx) < len(files):
            reasons["画像として読めない"] = len(files) - len(ok_idx)
        for it in eng.new_items:
            if it.get("emb") is None:
                reasons["顔が見つからない"] = reasons.get("顔が見つからない", 0) + 1
            elif it.get("skip"):
                reasons[it.get("why") or it["skip"]] = reasons.get(it.get("why") or it["skip"], 0) + 1
        for p in parts:
            os.remove(os.path.join(d, p))
        try:  # 写真が増えたので、顔の形も測り直す（相性チェック用）
            profile_shape(pid, shape_engine())
        except Exception:
            traceback.print_exc()
        status(state="done", progress=100, added=added, total=len(files), skipped=reasons,
               count=len(after["items"]), msg=f"{added}枚を追加しました（全部で{len(after['items'])}枚）")
    except Exception as e:
        traceback.print_exc()
        status(state="error", msg=error_text(e)[:200], progress=100)


def light_engine():
    """顔を見つける・見分けるだけの軽いエンジン（入れ替えはしない）"""
    from insightface.app import FaceAnalysis
    eng = swap.Engine.__new__(swap.Engine)
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    eng.det, eng.rec = app.models["detection"], app.models["recognition"]
    return eng


def _compat_of(jid):
    try:
        with open(os.path.join(JOBS, jid, "compat.json")) as f:
            return json.load(f)
    except Exception:
        return None


def shape_engine():
    """顔の形を測るだけの軽いエンジン（検出＋3D ランドマーク）"""
    from insightface.app import FaceAnalysis
    eng = swap.Engine.__new__(swap.Engine)
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition", "landmark_3d_68"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    eng.det, eng.rec, eng.lmk3d = app.models["detection"], app.models["recognition"], app.models["landmark_3d_68"]
    return eng


def _video_frames(data, n=16):
    tmp = tempfile.mkdtemp(); path = os.path.join(tmp, "v.mov")
    with open(path, "wb") as f:
        f.write(data)
    cap = swap.cv2.VideoCapture(path); total = int(cap.get(7)) or 1
    out = []
    for k in swap.np.linspace(0, total - 1, n).astype(int):
        cap.set(1, int(k)); ok, fr = cap.read()
        if ok:
            out.append(swap.limit_size(fr, 1280))
    cap.release(); shutil.rmtree(tmp, ignore_errors=True)
    return out


def profile_shape(pid, eng):
    """本人の顔の形（写真＋動画のコマから）→ profiles/<id>/shape.bin（暗号化）"""
    d = _pdir(pid)
    imgs = [im for im in (swap.read_image(b) for _, b in read_photos(d)) if im is not None]
    imgs += [f for f, _, _ in _profile_videos(pid, every=1.0, max_frames=60)]
    rows = [swap.face_shape_of(eng, im) for im in imgs]
    if sum(1 for r in rows if r) < 2:  # 笑顔・斜めばかりの時は、条件をゆるめて
        rows = [swap.face_shape_of(eng, im, loose=True) for im in imgs]
    sh = swap.average_shape(rows)
    if sh:
        sh["at"] = now()
        _write_enc(os.path.join(d, "shape.bin"), json.dumps(sh).encode())
    return sh


def target_shape(tid, meta, data, eng):
    """入れ替え先の顔の形 → targets/<id>/shape.bin（暗号化）"""
    imgs = [im for im in (_video_frames(data) if swap.is_video(meta) else [swap.read_image(data)]) if im is not None]
    rows = [swap.face_shape_of(eng, im) for im in imgs]
    if sum(1 for r in rows if r) < 2:
        rows = [swap.face_shape_of(eng, im, loose=True) for im in imgs]
    sh = swap.average_shape(rows)
    if sh is not None:  # 似やすさの予想に使う: 顔の大きさ・正面の多さ・顔が写っている割合
        sh["stats"] = swap.summarize_stats([swap.face_stats(eng, im) for im in imgs], len(imgs))
    if sh and tid:
        sh["at"] = now()
        with open(os.path.join(swap.target_dir(ROOT, tid), "shape.bin"), "wb") as f:
            f.write(swap.encrypt(json.dumps(sh).encode(), PASSWORD))
    return sh


def read_shape(path):
    try:
        with open(path, "rb") as f:
            return json.loads(swap.decrypt(f.read(), PASSWORD))
    except Exception:
        return None


def job_compat(opts, target, eng):
    """今回の本人と入れ替え先の相性（顔の形の近さ）→ 数字と、大きく違う所（名前と%だけ）"""
    pid = (opts.get("profile") or {}).get("id")
    me = None
    if pid:
        me = read_shape(os.path.join(_pdir(pid), "shape.bin")) or profile_shape(pid, eng)
    elif opts.get("_raw"):
        me = swap.average_shape([swap.face_shape_of(eng, swap.read_image(b)) for b in opts["_raw"]])
    tid = opts.get("target_ref") or (opts.get("save_target") or {}).get("id")
    th = read_shape(os.path.join(swap.target_dir(ROOT, tid), "shape.bin")) if tid else None
    if th is None:
        th = target_shape(tid if tid and os.path.isdir(swap.target_dir(ROOT, tid)) else None, target[0], target[1], eng)
    if not me or not th:
        return None
    score, diffs = swap.shape_compat(me["shape"], th["shape"])
    return {"score": score, "diffs": diffs}


def shapes():
    """顔の形をまとめて測る（まだ測っていない人・入れ替え先だけ。shapes/<id>.json に {"all": true} で全部やり直し）"""
    msg = os.environ.get("COMMIT_MSG", "")
    req = {}
    try:
        with open(os.path.join(ROOT, "shapes", msg.split()[1] + ".json")) as f:
            req = json.load(f)
    except Exception:
        pass
    eng = shape_engine()
    pdir = os.path.join(ROOT, "profiles")
    for pid in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if req.get("all") or not os.path.exists(os.path.join(pdir, pid, "shape.bin")):
            try:
                print("本人", pid, bool(profile_shape(pid, eng)), flush=True)
            except Exception:
                traceback.print_exc()
    tdir = os.path.join(ROOT, "targets")
    for tid in sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []:
        if req.get("all") or not os.path.exists(os.path.join(tdir, tid, "shape.bin")):
            try:
                meta, data = swap.load_target(ROOT, tid, PASSWORD)
                print("入れ替え先", tid, bool(target_shape(tid, meta, data, eng)), flush=True)
            except Exception:
                traceback.print_exc()
    push("shapes")


def save_result(jid, data, name, mime, info, t0, secret=None):
    # secret（場面ごとの記録）は暗号化した結果の中だけに入れる（公開される status.json には入れない）
    plain = swap.pack({"report": dict(info, **(secret or {}))}, [({"role": "result", "name": name, "type": mime}, data)])
    sync()
    d = os.path.join(JOBS, jid)
    if not os.path.isdir(d):
        return
    with open(os.path.join(d, "result.bin"), "wb") as f:
        f.write(swap.encrypt(plain, PASSWORD))
    mins = max(1, round((time.time() - t0) / 60))
    finish(jid, "done", f"できました（{mins}分）", progress=100, report=info)


def save_results(jid, items, info, t0, secret=None):
    """2 択比べ・比較テスト: 設定ごとの動画をまとめて 1 つの暗号化した結果に"""
    plain = swap.pack({"report": dict(info, **(secret or {}))},
                      [({"role": "result", "name": n, "type": m}, d) for n, m, d in items])
    sync()
    d = os.path.join(JOBS, jid)
    if not os.path.isdir(d):
        return
    with open(os.path.join(d, "result.bin"), "wb") as f:
        f.write(swap.encrypt(plain, PASSWORD))
    mins = max(1, round((time.time() - t0) / 60))
    finish(jid, "done", f"できました（{mins}分・{len(items)}通り）", progress=100, report=info)


# ---------------------------------------------------------------- prep
def prep():
    todo = pending()
    print("未処理のジョブ:", len(todo))
    msg = os.environ.get("COMMIT_MSG", "")
    jid = msg.split("new job ", 1)[1].split()[0] if "new job " in msg else None
    if msg.startswith("bench ") and PASSWORD:  # 比較テストの依頼（中身はIDと設定だけ）→ 暗号化したジョブにして同じ流れで処理
        try:
            jid = make_bench_job(msg.split()[1])
            todo = pending()
        except Exception:
            traceback.print_exc()
    if jid not in todo:  # 予備の実行: まだ誰も手をつけていない、または止まってしまったジョブ
        jid = next((j for j in todo if stalled(j)), None)
    if not jid:
        set_output(mode="none")
        return
    set_output(jid=jid)
    if not PASSWORD:
        finish(jid, "error", "パスワードが設定されていません（Settings → Secrets → Actions に FS_PASSWORD を追加）")
        set_output(mode="none")
        return
    if cancel_requested(jid):
        finish(jid, "cancelled", "中止しました")
        set_output(mode="none")
        return
    try:
        write_status(jid, state="running", msg="準備中…", started=now(), progress=2)
        push(f"start {jid}")
        opts, sources, target = swap.load_job(os.path.join(JOBS, jid), PASSWORD)
        st_ = opts.get("save_target") or {}
        if st_.get("id") and not opts.get("target_ref"):  # 入れ替え先を「次も使う」用に保存（暗号化）
            try:
                swap.save_target(ROOT, st_["id"], target, PASSWORD)
                push(f"save target {st_['id']}")
            except Exception:
                traceback.print_exc()
        try:  # 相性（顔の形の近さ）を測って、結果と一緒に表示する
            cp = job_compat(opts, target, shape_engine())
            if cp:
                with open(os.path.join(JOBS, jid, "compat.json"), "w") as f:
                    json.dump(cp, f, ensure_ascii=False)
                push(f"compat {jid}")
        except Exception:
            traceback.print_exc()
        if not swap.is_video(target[0]):
            set_output(mode="single")
            return
        tmp = tempfile.mkdtemp()
        src, conv, fps, total = swap.normalize_video(target[1], opts, tmp)
        ref = swap.main_person(light_engine(), conv, total) if opts.get("mode", "largest") != "all" else None
        variants = opts.get("variants") or None  # 2 択比べ・比較テスト: 同じ範囲を設定違いで作る
        nv = len(variants) if variants else 1
        wrepo = worker_repo()
        cap = MAX_SHARDS * (2 if wrepo else 1)  # 作業用サーバーがあれば 2 倍の台数で分担
        n = max(1, min(cap // nv, -(-total // FRAMES_PER_SHARD)))
        step = -(-total // n)
        one = [[i * step, min(total, (i + 1) * step)] for i in range(n) if i * step < total]
        ranges = one * nv
        groups = [v for v in range(nv) for _ in one]
        include = [{"i": i, "a": a, "b": b} for i, (a, b) in enumerate(ranges)]
        mine, theirs = include[:MAX_SHARDS], include[MAX_SHARDS:]
        plan = {"jid": jid, "fps": fps, "total": total, "ranges": ranges, "groups": groups, "variants": variants,
                "ref": None if ref is None else ref.tolist(), "worker": wrepo if theirs else None,
                "worker_idx": [x["i"] for x in theirs]}
        delete_branches(f"x/{jid}")
        put_branch(f"x/{jid}/plan", {"plan.bin": json.dumps(plan).encode()})
        if theirs:
            try:
                delete_worker_branches(wrepo, f"x/{jid}")
                dispatch_worker(wrepo, jid, theirs)
            except Exception:
                # 頼めなかった時は、全部をこちらの 20 台でやり直す（安全側）
                traceback.print_exc()
                n = max(1, min(MAX_SHARDS // nv, -(-total // FRAMES_PER_SHARD)))
                step = -(-total // n)
                one = [[i * step, min(total, (i + 1) * step)] for i in range(n) if i * step < total]
                ranges, groups = one * nv, [v for v in range(nv) for _ in one]
                include = [{"i": i, "a": a, "b": b} for i, (a, b) in enumerate(ranges)]
                mine, theirs = include, []
                plan.update(ranges=ranges, groups=groups, worker=None, worker_idx=[])
                put_branch(f"x/{jid}/plan", {"plan.bin": json.dumps(plan).encode()})
        cal = calibration()
        q = cost_factor(opts)
        # 一番遅いサーバーが終わるまでが完成なので、実績の「遅めのサーバー」の速さで見積もる
        per = step * cal["slow"] * q
        est_sec = round(cal["setup"] + per + cal["merge"] + 15)
        # 先に動いているほかの作業があると、サーバー（同時 20 台まで）が空くのを待つ
        ahead = 0
        for other in os.listdir(JOBS):
            if other >= jid:
                continue
            try:
                with open(os.path.join(JOBS, other, "status.json")) as f:
                    so = json.load(f)
            except Exception:
                continue
            if so.get("state") == "running" and so.get("phase") == "swap":
                ahead += int(so.get("shards") or 0)
        if ahead:
            est_sec += round(-(-ahead // 20) * (cal["setup"] + per) * 0.8)
        head = bool(opts.get("head_swap"))
        if head:  # 髪型ごと: 先に見本のコマを 1 枚作り直す（10〜15分）
            est_sec += 1300
        est = max(2, round(est_sec / 60))
        write_status(jid, state="running", progress=5, phase="swap", phase_at=now(), shards=len(ranges), frames=total * nv,
                     worker=plan.get("worker"),
                     est_sec=est_sec, spf_est=round(cal["slow"] * q, 2), setup_est=round(cal["setup"]),
                     merge_est=round(cal["merge"]),
                     msg=(f"髪型ごと: 見本のコマを作り直し中（そのあと" if head else "") +
                     f"{len(ranges)}台のサーバーで分担して入れ替え{'）' if head else '中'}（{total}コマ{f'×{nv}通り' if nv > 1 else ''}・目安 約{est}分）")
        push(f"status {jid}")
        set_output(mode="shard", matrix=json.dumps({"include": mine}), head="1" if head else "0")
    except Exception as e:
        traceback.print_exc()
        finish(jid, "error", error_text(e)[:300])
        set_output(mode="none")


def make_bench_job(bid):
    """bench/<bid>.json: {"profile": id, "target": id, "trim": [a, b], "base": {...}, "variants": [{...}, ...]}"""
    with open(os.path.join(ROOT, "bench", f"{bid}.json")) as f:
        req = json.load(f)
    opts = dict(req.get("base") or {})
    if req.get("sample"):
        # 動作確認用: 公開のサンプル画像（insightface 付属）だけで作る短い動画。利用者のデータは使わない
        return _sample_job(bid, req, opts)
    opts.update(profile={"id": req["profile"]}, target_ref=req["target"], variants=req["variants"], bench=True)
    if req.get("trim"):
        opts["trim"] = req["trim"]
    d = os.path.join(JOBS, bid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "input.000"), "wb") as f:
        f.write(swap.encrypt(swap.pack({"opts": opts}, []), PASSWORD))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"kind": "比較テスト"}, f)
    push(f"bench job {bid}")
    return bid


def _sample_job(bid, req, opts):
    import glob
    import insightface
    cv2 = swap.cv2
    base = os.path.join(os.path.dirname(insightface.__file__), "data", "images")
    pics = glob.glob(os.path.join(base, "t1.jpg")) + glob.glob("/usr/local/**/insightface/data/images/t1.jpg", recursive=True)
    img = cv2.imread(pics[0])
    src = cv2.imread(os.path.join(os.path.dirname(pics[0]), "Tom_Hanks_54745.png"))
    h, w = img.shape[:2]
    img = cv2.resize(img, (480, int(h * 480 / w) // 2 * 2))
    tmp = tempfile.mkdtemp()
    vp = os.path.join(tmp, "s.mp4")
    vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (img.shape[1], img.shape[0]))
    for k in range(int(req.get("frames", 220))):
        vw.write(swap.np.roll(img, k % 4, axis=1))
    vw.release()
    opts.update(mode="largest", bench=True)
    blobs = [({"role": "source", "name": "s.png", "type": "image/png"}, cv2.imencode(".png", src)[1].tobytes()),
             ({"role": "target", "name": "s.mp4", "type": "video/mp4"}, open(vp, "rb").read())]
    d = os.path.join(JOBS, bid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "input.000"), "wb") as f:
        f.write(swap.encrypt(swap.pack({"opts": opts}, blobs), PASSWORD))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"kind": "動作確認"}, f)
    push(f"bench job {bid}")
    return bid


# ---------------------------------------------------------------- single（写真）
def single():
    jid = os.environ["JID"]
    try:
        opts, sources, target = swap.load_job(os.path.join(JOBS, jid), PASSWORD)
        write_status(jid, state="running", msg="写真を入れ替え中…", progress=30)
        push(f"status {jid}")
        t0 = time.time()
        if opts.get("variants"):
            opts.update(opts["variants"][0])
        adapt_to_compat(jid, opts)
        eng = swap.make_engine(opts)
        try:
            eng.refiner = profile_refiner(opts) if eng.emap is None else None
        except Exception:
            traceback.print_exc()
        try:
            pa = profile_persona(opts)
            if pa:
                eng.use_persona(pa)
        except Exception:
            traceback.print_exc()
        extra, reimgs = profile_items(opts)
        src_emb, used, n = eng.source_embedding(sources + reimgs, opts.get("hair_ref"), opts.get("_dates"), extra)
        reenact_source(eng, opts, sources + reimgs)
        if cancel_requested(jid):
            raise Cancelled()
        tdata, hinfo = target[1], None
        if opts.get("head_swap"):
            tdata, hinfo = head_swap_photo(eng, opts, sources + reimgs, target[1], jid)
            write_status(jid, msg="写真を入れ替え中…", progress=70)
            push(f"status {jid}")
        data, info = swap.run_image(eng, tdata, src_emb, opts)
        if hinfo is not None:
            info["head_swap"] = hinfo
        scenes = info.pop("scenes", [])
        extra_out = []
        for v, ov in enumerate((opts.get("variants") or [])[1:], 1):  # 写真の 2 択比べ: 設定を変えてもう 1 枚
            o2 = dict(opts, **ov)
            e2 = swap.make_engine(o2)
            e2.refiner = eng.refiner if e2.emap is None else None
            try:
                pa2 = profile_persona(o2)
                if pa2:
                    e2.use_persona(pa2)
            except Exception:
                traceback.print_exc()
            emb2, _, _ = e2.source_embedding(sources + reimgs, o2.get("hair_ref"), o2.get("_dates"), extra)
            d2, i2 = swap.run_image(e2, tdata, emb2, o2)
            extra_out.append((v, ov, d2, i2))
        info.update(source_used=used, source_total=n, seconds=round(time.time() - t0),
                    engine=engine_name(opts, eng.refiner, getattr(eng, "persona", False)), settings=settings_of(opts),
                    refiner=eng.refiner is not None, persona=bool(getattr(eng, "persona", False)),
                    sources=getattr(eng, "source_report", []), judges=judges_summary(scenes))
        rs = refine_summary([getattr(eng, "_rstats", None) or {}])
        if rs:
            info["judges"]["refine"] = rs
        if (opts.get("profile") or {}).get("id"):
            info["profile"] = opts["profile"]["id"]
        cp = _compat_of(jid)
        if cp:
            info["compat"] = cp
        if extra_out:
            v0 = opts["variants"][0]
            info["variants"] = [{"label": "A", "opts": v0, "judges": info["judges"], "score": info.get("score")}] + \
                [{"label": LABELS[v], "opts": ov, "judges": judges_summary(i2.get("scenes", [])), "score": i2.get("score")}
                 for v, ov, _, i2 in extra_out]
            save_results(jid, [("result_A.jpg", "image/jpeg", data)] +
                         [(f"result_{LABELS[v]}.jpg", "image/jpeg", d2) for v, _, d2, _ in extra_out], info, t0, {"scenes": scenes})
        else:
            save_result(jid, data, "result.jpg", "image/jpeg", info, t0, {"scenes": scenes})
        try:
            ni = [swap.item_to_json(it) for it in eng.new_items]
            rebank = ni[len(sources):] if reimgs else None
            update_profile(opts, ni[:len(sources)], opts.get("_raw", []), rebank, jid, info, scenes)
        except Exception:
            traceback.print_exc()  # プロフィールの保存に失敗しても結果は残す
    except Cancelled:
        finish(jid, "cancelled", "中止しました")
    except Exception as e:
        traceback.print_exc()
        finish(jid, "error", error_text(e)[:300])


# ---------------------------------------------------------------- shard（動画の一部）
def shard():
    t_begin = time.time()
    jid, i, a, b = os.environ["JID"], int(os.environ["I"]), int(os.environ["A"]), int(os.environ["B"])
    report_progress(jid, i, 0, b - a, 0, prep=True)  # 起動したことをすぐ知らせる
    branches = get_branches(f"x/{jid}")
    plan = json.loads(branches["plan"]["plan.bin"])
    opts, sources, target = swap.load_job(os.path.join(JOBS, jid), PASSWORD)
    if plan.get("variants"):  # この台の担当の設定に切り替える
        opts.update(plan["variants"][plan["groups"][i]])
    adapt_to_compat(jid, opts)
    tmp = tempfile.mkdtemp()
    src, conv, fps, total = swap.normalize_video(target[1], opts, tmp)
    eng = swap.make_engine(opts)
    try:
        eng.refiner = profile_refiner(opts) if eng.emap is None else None  # 本人専用の仕上げ AI（高精細モデルの時）
    except Exception:
        traceback.print_exc()
    try:
        pa = profile_persona(opts)
        if pa:
            eng.use_persona(pa)
    except Exception:
        traceback.print_exc()
    extra, reimgs = profile_items(opts)
    src_emb, used, n = eng.source_embedding(sources + reimgs, opts.get("hair_ref"), opts.get("_dates"), extra)
    reenact_source(eng, opts, sources + reimgs)
    ref = None if plan["ref"] is None else swap.np.array(plan["ref"], swap.np.float32)
    head_meta = None
    if opts.get("head_swap") and opts.get("mode", "largest") != "all":
        eng.head_layer, head_meta = head_layer(eng, jid, conv, ref, branches)
    last = [time.time()]
    hist = [(time.time(), 0)]
    report_progress(jid, i, 0, b - a, 0)

    def prog(done, total_, el):
        if time.time() - last[0] > 15 or done == total_:
            last[0] = time.time()
            hist.append((time.time(), done))
            old_t, old_d = next(((t, d) for t, d in hist if time.time() - t <= 40), hist[0])
            recent = (time.time() - old_t) / max(done - old_d, 1)  # 直近の 1 コマの秒数（後半に重くなっても追いつく）
            avg = el / max(done, 1)
            print(f"shard {i}: {done}/{total_} コマ（{avg:.1f} 秒/コマ）", flush=True)
            report_progress(jid, i, done, total_, max(recent * 0.7 + avg * 0.3, avg * 0.8))
            if cancel_requested(jid):
                raise Cancelled()

    out = os.path.join(tmp, f"seg_{i:03d}.mp4")
    try:
        t0 = time.time()
        scores, scenes, jit = [], [], []
        setup_sec = time.time() - t_begin
        swap.render_range(eng, conv, plan["fps"], a, b, src_emb, ref, opts, out, prog, scores=scores, scenes=scenes, jitter=jit)
        work_sec = time.time() - t0 - setup_sec
        print(f"shard {i}: 準備 {setup_sec:.0f} 秒 / 1コマあたりの内訳: " +
              ", ".join(f"{k} {v / max(b - a, 1):.2f}s" for k, v in sorted(swap.PROF.items())), flush=True)
        print(f"shard {i}: 完了 {b - a} コマ {time.time() - t0:.0f} 秒", flush=True)
        with open(out, "rb") as f:
            put_branch(f"x/{jid}/s{i:03d}", {"seg.bin": f.read(),
                                              "meta.bin": json.dumps({"used": used, "n": n, "scores": scores, "frames": b - a,
                                                                      "setup": round(setup_sec + 40), "work": round(work_sec),
                                                                      "stages": {k: round(v / max(b - a, 1), 3) for k, v in swap.PROF.items()},
                                                                      "sources": getattr(eng, "source_report", []),
                                                                      "scenes": scenes, "jit": jit, "head_swap": head_meta,
                                                                      "refiner": eng.refiner is not None,
                                                                      "persona": bool(getattr(eng, "persona", False)),
                                                                      "self_sf": getattr(eng, "self_sf", None), "self_arc": getattr(eng, "self_arc", None),
                                                                      "rstats": getattr(eng, "_rstats", None),
                                                                      "raw_ids": [list(map(float, x)) for x in getattr(eng, "_raw_ids", [])],
                                                                      # 1 台目だけ: 今回の写真の分析（プロフィールに足す用）
                                                                      **({"new_items": [swap.item_to_json(it) for it in eng.new_items],
                                                                          "n_new": len(sources), "rebank": bool(reimgs)} if i == 0 else {})}).encode()})
    except Cancelled:
        print("中止されました", flush=True)


# ---------------------------------------------------------------- 髪型ごと（動画の見本コマ）
def headkey():
    """動画の髪型ごと入れ替え（試験中）: 正面に近い 1 コマを作り直して一時ブランチに置く（暗号化）。
    失敗しても動画は通常どおり作る（髪型は元のまま）"""
    jid = os.environ["JID"]
    try:
        import headswap
        plan = json.loads(get_branches(f"x/{jid}")["plan"]["plan.bin"])
        opts, sources, target = swap.load_job(os.path.join(JOBS, jid), PASSWORD)
        tmp = tempfile.mkdtemp()
        src, conv, fps, total = swap.normalize_video(target[1], opts, tmp)
        eng = swap.make_engine(opts)
        ref = headswap.pick_reference(eng, head_refs(opts, sources))
        who = None if plan.get("ref") is None else swap.np.array(plan["ref"], swap.np.float32)
        t0 = time.time()
        key = headswap.make_key(eng, conv, total, ref, who, size=int(opts.get("head_size", 512)), steps=int(opts.get("head_steps", 4)))
        put_branch(f"x/{jid}/head", {"head.bin": json.dumps({"idx": key["idx"], "box": key["box"],
                                                             "seconds": round(time.time() - t0)}).encode(),
                                     "png.bin": key["png"]})
        print(f"髪型ごと: 見本コマ {key['idx']} を {time.time() - t0:.0f} 秒で作成", flush=True)
    except Exception as e:
        traceback.print_exc()
        try:
            put_branch(f"x/{jid}/head", {"head.bin": json.dumps({"error": error_text(e)[:200]}).encode()})
        except Exception:
            traceback.print_exc()


def head_layer(eng, jid, conv, ref, branches=None):
    """動画の各台: 見本コマの髪を貼る準備。なければ None（髪型は元のまま）"""
    try:
        import headswap
        br = (branches or get_branches(f"x/{jid}")).get("head") or {}
        meta = json.loads(br.get("head.bin") or b"{}")
        if "png.bin" not in br or meta.get("error"):
            print("髪型ごと: 見本コマなし", meta.get("error", ""), flush=True)
            return None, meta
        meta["png"] = br["png.bin"]
        hl = headswap.HeadLayer(eng, conv, meta, ref)
        meta.pop("png")
        return hl, meta
    except Exception as e:
        traceback.print_exc()
        return None, {"error": error_text(e)[:200]}


# ---------------------------------------------------------------- merge
def merge():
    jid = os.environ["JID"]
    m_begin = time.time()
    try:
        if cancel_requested(jid):
            raise Cancelled()
        got = get_branches(f"x/{jid}")
        plan = json.loads(got["plan"]["plan.bin"])
        if plan.get("worker"):
            # 作業用サーバーの担当分がそろうまで待つ（向こうは別に動いているので）
            need = {f"s{i:03d}" for i in plan.get("worker_idx", [])}
            deadline = time.time() + 75 * 60
            seen, last_new = set(), time.time()
            while True:
                w = get_branches(f"x/{jid}", worker_url(plan["worker"]))
                got.update({k: v for k, v in w.items() if k.startswith("s") or k.startswith("e")})
                errs = [k for k in got if k.startswith("e")]
                if errs:
                    raise ValueError("作業用サーバー（2つ目のアカウント）の処理が失敗しました。もう一度送ってください")
                if need <= set(got) or time.time() > deadline:
                    break
                # 進み具合の知らせも含めて、作業用サーバーから何も届かなくなったら早めにあきらめる
                live = {r.rsplit("/", 1)[-1] + r.split()[0][:7] for r in
                        git("ls-remote", "--heads", worker_url(plan["worker"]), f"refs/heads/x/{jid}/*", check=False).stdout.splitlines()}
                if live - seen:
                    seen |= live
                    last_new = time.time()
                elif time.time() - last_new > 20 * 60:
                    raise ValueError("作業用サーバー（2つ目のアカウント）から 20 分間応答がありません。"
                                     "アカウントが止められていないか確認してください。次からは自動で 20 台に戻します")
                if cancel_requested(jid):
                    raise Cancelled()
                write_status(jid, state="running", msg="作業用サーバーの担当分を待っています…", progress=94, phase="swap")
                time.sleep(20)
        segs = sorted(k for k in got if k.startswith("s"))
        if len(segs) != len(plan["ranges"]):
            raise ValueError(f"一部のサーバーの処理が失敗しました（{len(segs)}/{len(plan['ranges'])}）。もう一度送ってください")
        write_status(jid, state="running", msg="仕上げ中（動画をつないでいます）…", progress=95, phase="merge", phase_at=now())
        push(f"status {jid}")
        tmp = tempfile.mkdtemp()
        opts, sources, target = swap.load_job(os.path.join(JOBS, jid), PASSWORD)
        src = os.path.join(tmp, "orig.mov")
        with open(src, "wb") as f:
            f.write(target[1])
        groups = plan.get("groups") or [0] * len(segs)
        variants = plan.get("variants") or [{}]
        outs, vinfo = [], []
        for v in range(len(variants)):
            ks = [k for k, g in zip(segs, groups) if g == v]
            files = []
            for k in ks:
                p = os.path.join(tmp, f"{k}.mp4")
                with open(p, "wb") as f:
                    f.write(got[k]["seg.bin"])
                files.append(p)
            out = os.path.join(tmp, f"result_{v}.mp4")
            swap.finish_video(files, src, out, tmp, opts)
            ms = [json.loads(got[k]["meta.bin"]) for k in ks]
            sc = sorted((r for m in ms for r in m.get("scenes", [])), key=lambda r: r.get("f", 0))
            jj = judges_summary(sc)
            jl = [x for m in ms for x in m.get("jit", [])]
            if jl:  # ちらつき・ブレ（元の映像の動き以外の変化。小さいほど安定）
                jj["jit"] = round(sum(x[0] for x in jl) / len(jl), 2)
                jj["jit_eye"] = round(sum(x[1] for x in jl) / len(jl), 2)
                jm = [x[4] for x in jl if len(x) > 4 and x[4] is not None]
                if jm:
                    jj["mot_err"] = round(sum(jm) / len(jm), 3)
                jf = [x[3] for x in jl if len(x) > 3 and x[3] is not None]
                if jf:
                    jj["jit_flow"] = round(sum(jf) / len(jf), 2)
                je = [x[2] for x in jl if len(x) > 2 and x[2] is not None]
                if je:
                    jj["jit_edge"] = round(sum(je) / len(je), 2)
            outs.append(out)
            raw = [x for m in ms for x in m.get("raw_ids", [])]
            if raw:  # 合成前（入れ替えモデルの出力そのもの）の本人らしさ
                jj["arc_raw"] = round(100 * sum(x[0] for x in raw) / len(raw))
                jj["sf_raw"] = round(100 * sum(x[1] for x in raw) / len(raw))
            rs = refine_summary([m["rstats"] for m in ms if m.get("rstats")])
            if rs:
                jj["refine"] = rs
            vinfo.append({"label": LABELS[v], "opts": variants[v], "judges": jj, "scenes": sc,
                          "score": round(sum(x for m in ms for x in m.get("scores", [])) / max(1, sum(len(m.get("scores", [])) for m in ms)))})
        metas = [json.loads(got[k]["meta.bin"]) for k in segs]
        scenes = vinfo[0]["scenes"]
        info = {"frames": plan["total"], "swapped": plan["total"], "shards": len(segs),
                "fps": round(plan["fps"], 3), "duration": round(plan["total"] / plan["fps"], 1),
                "score": vinfo[0]["score"], "source_used": metas[0]["used"],
                "source_total": metas[0]["n"], "sources": metas[0].get("sources", []),
                "engine": engine_name(dict(opts, **variants[0]), metas[0].get("refiner"), metas[0].get("persona")),
                "settings": settings_of(dict(opts, **variants[0])), "refiner": bool(metas[0].get("refiner")),
                "persona": bool(metas[0].get("persona")),
                "self_sf": metas[0].get("self_sf"), "self_arc": metas[0].get("self_arc"),
                "judges": vinfo[0]["judges"]}
        hm = next((m["head_swap"] for m in metas if m.get("head_swap") is not None), None)
        if hm is not None:  # 髪型ごと（試験中）: 見本コマの作成時間・失敗の理由
            info["head_swap"] = hm
        if len(variants) > 1:  # 設定ごとの点数（数字だけ。公開される status にも載る）
            info["variants"] = [{k: x[k] for k in ("label", "opts", "judges", "score")} for x in vinfo]
        if opts.get("bench"):
            info["bench"] = True
        cp = _compat_of(jid)
        if cp:
            info["compat"] = cp
        if (opts.get("profile") or {}).get("id"):
            info["profile"] = opts["profile"]["id"]
        st = [m["stages"] for m in metas if m.get("stages")]
        if st:  # どの段階に時間がかかったか（1コマあたりの秒、サーバーの平均）
            info["stages"] = {k: round(sum(x.get(k, 0) for x in st) / len(st), 2) for k in sorted(set().union(*st))}
        spfs = sorted(m["work"] / max(m["frames"], 1) for m in metas if m.get("work"))
        if spfs:  # 次回の時間の見積もり用（中央値と遅めのサーバー）
            q = cost_factor(opts)
            info["calib"] = {"spf": round(spfs[len(spfs) // 2] / q, 2), "slow": round(spfs[int(len(spfs) * 0.9)] / q, 2),
                             "setup": sorted(m["setup"] for m in metas)[len(metas) // 2],
                             "merge": round(time.time() - m_begin + 35)}
        datas = []
        for o in outs:
            with open(o, "rb") as f:
                datas.append(f.read())
        with open(os.path.join(JOBS, jid, "status.json")) as f:
            started = dt.datetime.fromisoformat(json.load(f)["started"]).timestamp()
        if len(datas) == 1:
            save_result(jid, datas[0], "result.mp4", "video/mp4", info, started, {"scenes": scenes})
        else:
            save_results(jid, [(f"result_{x['label']}.mp4", "video/mp4", d) for x, d in zip(vinfo, datas)], info, started,
                         {"scenes": scenes, "variant_scenes": [x["scenes"] for x in vinfo]})
        try:
            m0 = metas[0]
            ni = m0.get("new_items", [])
            k = m0.get("n_new", len(ni))
            update_profile(opts, ni[:k], opts.get("_raw", []), ni[k:] if m0.get("rebank") else None, jid, info, scenes)
        except Exception:
            traceback.print_exc()  # プロフィールの保存に失敗しても結果は残す
    except Cancelled:
        finish(jid, "cancelled", "中止しました")
    except Exception as e:
        traceback.print_exc()
        finish(jid, "error", error_text(e)[:300])
    finally:
        delete_branches(f"x/{jid}")
        wr = worker_repo()
        if wr:
            delete_worker_branches(wr, f"x/{jid}")


# ---------------------------------------------------------------- 後片付け
SPACE_LIMIT = 1200 * 2 ** 20   # 保存の合計がこれを超えたら、古いものから消す（GitHub の推奨は 1GB 前後）


def _dir_size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def free_space():
    """保存の残りが減った時の片付け（本人の了承済み）。
    1) 比較テスト（サーバー側で作った bench）の動画は、点数を読んだら不要なので 1 時間後に消す（status.json は残す）
    2) 合計が上限を超えたら、終わったジョブの結果を古い順に消す（3 日以上前のもの）
    3) それでも超えるなら、保存した入れ替え先を古い順に消す（新しい 10 本は残す）"""
    now_t = time.time()
    for jid in os.listdir(JOBS) if os.path.isdir(JOBS) else []:
        d = os.path.join(JOBS, jid)
        try:
            with open(os.path.join(d, "status.json")) as f:
                st = json.load(f)
            t = dt.datetime.strptime(jid[:15], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
        except Exception:
            continue
        if (st.get("report") or {}).get("bench") and st.get("state") in ("done", "error") and now_t - t > 3600:
            for fn in os.listdir(d):
                if fn not in ("status.json", "meta.json", "compat.json"):
                    os.remove(os.path.join(d, fn))
    total = sum(_dir_size(os.path.join(ROOT, x)) for x in SAVED if os.path.isdir(os.path.join(ROOT, x)))
    if total <= SPACE_LIMIT:
        return
    print("保存が多いので片付け:", total // 2 ** 20, "MB", flush=True)
    old = sorted(j for j in (os.listdir(JOBS) if os.path.isdir(JOBS) else []) if j[:8].isdigit())
    for jid in old:
        if total <= SPACE_LIMIT:
            return
        d = os.path.join(JOBS, jid)
        try:
            t = dt.datetime.strptime(jid[:15], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
            with open(os.path.join(d, "status.json")) as f:
                st = json.load(f)
        except Exception:
            continue
        if st.get("state") in ("done", "error", "cancelled") and now_t - t > 3 * 86400:
            total -= _dir_size(d)
            shutil.rmtree(d)
    tdir = os.path.join(ROOT, "targets")
    tids = sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []
    try:  # 品質の物差しに使っている入れ替え先は消さない
        with open(os.path.join(ROOT, "bench", "keep_targets.json")) as f:
            keep = set(json.load(f))
    except Exception:
        keep = set()
    for tid in [t for t in tids[:-10] if t not in keep]:
        if total <= SPACE_LIMIT:
            return
        total -= _dir_size(os.path.join(tdir, tid))
        shutil.rmtree(os.path.join(tdir, tid))
        print("古い入れ替え先を削除:", tid, flush=True)


def cleanup():
    sync()
    wr = worker_repo()
    if wr:  # 作業用サーバーに残った一時ブランチ（終わったジョブの分）を片付ける
        try:
            names = {r.split("/")[3] for r in git("ls-remote", "--heads", worker_url(wr)).stdout.split() if r.startswith("refs/heads/x/")}
            for j in names:
                st = {}
                try:
                    with open(os.path.join(JOBS, j, "status.json")) as f:
                        st = json.load(f)
                except Exception:
                    pass
                if st.get("state") in ("done", "error", "cancelled", None):
                    delete_worker_branches(wr, f"x/{j}")
        except Exception:
            traceback.print_exc()
    limit = time.time() - KEEP_DAYS * 86400
    for jid in os.listdir(JOBS) if os.path.isdir(JOBS) else []:
        d = os.path.join(JOBS, jid)
        try:
            t = dt.datetime.strptime(jid[:15], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            continue
        if os.path.isdir(d) and t < limit:
            shutil.rmtree(d)
    free_space()
    push("古いジョブを削除")
    # 暗号化済みとはいえ古い入力が履歴に残らないよう、履歴を1つにまとめ直す（他に動いているジョブがない時だけ）
    git("fetch", "-q", "--depth=1", "origin", "main", check=False)
    head = git("rev-parse", "origin/main").stdout.strip()
    busy = pending() or git("ls-remote", "--heads", "origin", "refs/heads/x/*").stdout.strip()
    if not busy and git("diff", "--quiet", head, "HEAD", check=False).returncode == 0:
        tree = git("rev-parse", "HEAD^{tree}").stdout.strip()
        c = git("commit-tree", tree, "-m", "履歴をまとめ直し（古い入力を残さないため）").stdout.strip()
        git("push", "-q", f"--force-with-lease=main:{head}", "origin", f"{c}:main", check=False)
    # 残った一時ブランチ（途中で止まった実行のもの）を消す
    live = set(pending())
    for r in git("ls-remote", "--heads", "origin", "refs/heads/x/*").stdout.split():
        if r.startswith("refs/heads/x/") and r.split("/")[3] not in live:
            git("push", "-q", "origin", "--delete", r[len("refs/heads/"):], check=False)
    if any(stalled(j) for j in pending()):  # 途中で止まったジョブがあれば、予備の実行でやり直す
        subprocess.run(["gh", "workflow", "run", "swap.yml", "--ref", "main"], cwd=ROOT, check=False)


if __name__ == "__main__":
    {"prep": prep, "single": single, "shard": shard, "headkey": headkey, "merge": merge, "cleanup": cleanup, "train": train, "padd": padd, "shapes": shapes}[sys.argv[1]]()
