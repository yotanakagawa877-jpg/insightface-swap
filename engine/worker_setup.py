"""自動処理用アカウント（MACHINE_TOKEN）に作業用サーバーのリポジトリを用意する。
鍵は環境変数からだけ読み、どこにも書き出さない。"""
import base64, json, os, sys, urllib.request, urllib.error

API = "https://api.github.com"
TOKEN = os.environ.get("MACHINE_TOKEN", "")
PASSWORD = os.environ.get("FS_PASSWORD", "")
MAIN = os.environ["GITHUB_REPOSITORY"]
NAME = "insightface-swap-worker"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def call(method, path, body=None, ok=(200, 201, 204)):
    req = urllib.request.Request(API + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def write_status(**st):
    os.makedirs(os.path.join(ROOT, "worker"), exist_ok=True)
    with open(os.path.join(ROOT, "worker", "status.json"), "w") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def main():
    if not TOKEN:
        write_status(ok=False, msg="MACHINE_TOKEN が登録されていません")
        return
    code, me = call("GET", "/user")
    if code != 200:
        write_status(ok=False, msg=f"鍵が使えません（{code}）。作り直して登録してください")
        return
    owner = me["login"]
    repo = f"{owner}/{NAME}"
    code, _ = call("GET", f"/repos/{repo}")
    if code == 404:
        code, r = call("POST", "/user/repos", {"name": NAME, "private": False, "auto_init": True,
                                               "description": f"{MAIN} の作業用サーバー（自動処理専用）"})
        if code not in (200, 201):
            write_status(ok=False, msg=f"リポジトリを作れませんでした（{code} {r.get('message', '')}）")
            return
    # 作業手順（ワークフロー）を置く・更新する
    with open(os.path.join(ROOT, "engine", "worker", "shard.yml"), "rb") as f:
        content = base64.b64encode(f.read()).decode()
    path = ".github/workflows/shard.yml"
    code, cur = call("GET", f"/repos/{repo}/contents/{path}")
    body = {"message": "作業用サーバーの手順を更新", "content": content}
    if code == 200:
        body["sha"] = cur["sha"]
    code, r = call("PUT", f"/repos/{repo}/contents/{path}", body)
    if code not in (200, 201) and not (code == 422 and "sha" in body):
        write_status(ok=False, msg=f"手順を置けませんでした（{code} {r.get('message', '')}）。鍵に workflow の権限が必要です")
        return
    # 合言葉（FS_PASSWORD）を作業用サーバーの秘密の設定に入れる（公開鍵で封をしてから送る）
    from nacl import encoding, public
    code, pk = call("GET", f"/repos/{repo}/actions/secrets/public-key")
    if code != 200:
        write_status(ok=False, msg=f"秘密の設定を読めませんでした（{code}）")
        return
    box = public.SealedBox(public.PublicKey(pk["key"].encode(), encoding.Base64Encoder()))
    enc = base64.b64encode(box.encrypt(PASSWORD.encode())).decode()
    code, r = call("PUT", f"/repos/{repo}/actions/secrets/FS_PASSWORD", {"encrypted_value": enc, "key_id": pk["key_id"]})
    if code not in (201, 204):
        write_status(ok=False, msg=f"合言葉を登録できませんでした（{code}）")
        return
    call("PUT", f"/repos/{repo}/actions/permissions", {"enabled": True, "allowed_actions": "all"})
    write_status(ok=True, repo=repo, owner=owner, msg="作業用サーバーの準備ができました（最大 40 台で同時処理）")
    print("ok", repo)


if __name__ == "__main__":
    main()
    sys.exit(0)
