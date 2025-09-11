# povi-server/server/run.py
from pathlib import Path
import os, sys, json, subprocess, shutil, base64
from urllib.parse import urlparse

# ---- 워크스페이스/정적 루트 ----
def _find_workspace(start: Path) -> Path:
    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        if (p.parent / "static").exists():
            return p.parent
    return start.resolve().parents[2]

ROOT = Path(__file__).resolve().parents[1]          # .../povi-server/povi-server
WORKSPACE = _find_workspace(Path(__file__).resolve())
STATIC_ROOT = (WORKSPACE / "static").resolve()      # ✅ 프로젝트 루트/static

# bridge.json은 static 또는 shared 아무데나 둘 수 있게 유연 처리
BRIDGE_JSON = (
    (WORKSPACE / "static" / "bridge.json")
    if (WORKSPACE / "static" / "bridge.json").exists()
    else (WORKSPACE / "shared" / "bridge.json")
)

# 기본값 (이제 shots_dir은 static 기준)
_DEFAULTS = {
    "shots_dir": "../static/shots",            # ✅ static/shots
    "vscode_rife_root": "../vscode-rife-starter",
    "default_shot_id": "shot_001",
    "wan_runner": {
        "script": "scripts/wan_runner.py",
        "env_var": "REPLICATE_API_TOKEN",
        "args": {
            "image_rel": "keyframes/0001.png",
            "out_rel": "work/wan_test.mp4",
            "num_frames": 81,
            "resolution": "480p",
            "prompt": ""
        }
    }
}

# bridge.json 병합
cfg = dict(_DEFAULTS)
if BRIDGE_JSON.exists():
    try:
        with open(BRIDGE_JSON, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        def _merge(dst, src):
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    _merge(dst[k], v)
                else:
                    dst[k] = v
        _merge(cfg, user_cfg)
    except Exception as e:
        print(f"[run.py] bridge.json parse error: {e}")

# 상대경로 → WORKSPACE 기준
def _resolve_from_workspace(p: str | os.PathLike) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (WORKSPACE / p).resolve()

# 최종 루트
SHOTS_DIR: Path = _resolve_from_workspace(cfg["shots_dir"])    # ✅ static/shots
VSC_ROOT: Path  = _resolve_from_workspace(cfg["vscode_rife_root"])

# 실행 스크립트
WAN  = VSC_ROOT / "scripts" / "wan_runner.py"
PIPE = VSC_ROOT / "scripts" / "pipeline.py"

print("[debug] WORKSPACE   =", WORKSPACE)
print("[debug] STATIC_ROOT =", STATIC_ROOT, "exists:", STATIC_ROOT.exists())
print("[debug] SHOTS_DIR   =", SHOTS_DIR, "exists:", SHOTS_DIR.exists())
print("[debug] VSC_ROOT    =", VSC_ROOT, "exists:", VSC_ROOT.exists())
print("[debug] WAN         =", WAN, "exists:", WAN.exists())
print("[debug] PIPE        =", PIPE, "exists:", PIPE.exists())

if not WAN.exists() and not PIPE.exists():
    raise FileNotFoundError("scripts/wan_runner.py 및 scripts/pipeline.py 없음")

# ---- 디렉토리/파일 유틸 ----
def _ensure_dirs(shot_id: str):
    sd = SHOTS_DIR / shot_id
    key = sd / "keyframes"; key.mkdir(parents=True, exist_ok=True)
    work = sd / "work";     work.mkdir(parents=True, exist_ok=True)
    out  = sd / "out";      out.mkdir(parents=True, exist_ok=True)
    return sd, key, work, out

def _next_index_png(key_dir: Path) -> Path:
    nums = []
    for p in key_dir.glob("*.png"):
        try: nums.append(int(p.stem))
        except: pass
    idx = (max(nums) + 1) if nums else 1
    return key_dir / f"{idx:04d}.png"

# ---- 입력 이미지 결정 ----
def _coerce_src_image_path(shot_id: str, src_image: str | None) -> Path:
    _, key_dir, *_ = _ensure_dirs(shot_id)

    # 1) 지정 없으면: keyframes 최신 PNG → 없으면 static/out/0001.png로 폴백
    if not src_image:
        pngs = sorted(key_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
        if pngs:
            return pngs[-1]
        default_png = STATIC_ROOT / "out" / "0001.png"            # ✅ 기본 입력
        if default_png.exists():
            # keyframes에 복사해 기록성 유지
            dst = _next_index_png(key_dir)
            shutil.copy2(default_png, dst)
            return dst
        raise FileNotFoundError("입력 이미지가 없습니다 (keyframes 비어 있고 static/out/0001.png 도 없음).")

    s = src_image.strip()

    # 2) data URL(base64)
    if s.startswith("data:image"):
        b64 = s.split(",", 1)[-1]
        data = base64.b64decode(b64)
        dst = _next_index_png(key_dir)
        dst.write_bytes(data)
        return dst

    # 3) URL/절대경로
    if s.startswith("http://") or s.startswith("https://") or s.startswith("/"):
        path = urlparse(s).path

        # /static/shots/* → SHOTS_DIR 매핑
        if "/static/shots/" in path:
            rel = path.split("/static/shots/", 1)[-1]  # shot_001/keyframes/0001.png
            f = (SHOTS_DIR / rel).resolve()
            if not f.exists():
                raise FileNotFoundError(f"이미지 없음: {f}")
            if not str(f).startswith(str((SHOTS_DIR / shot_id).resolve())):
                raise ValueError("허용 디렉터리 밖의 경로")
            return f

        # /static/out/* 직접 참조 지원
        if "/static/out/" in path:
            rel = path.split("/static/", 1)[-1]        # out/0001.png
            f_static = (STATIC_ROOT / rel).resolve()
            if f_static.exists():
                dst = _next_index_png(key_dir)
                shutil.copy2(f_static, dst)
                return dst

        # 마지막 파일명으로 keyframes 내 탐색(보조)
        cand = key_dir / Path(path).name
        if cand.exists():
            return cand

        raise FileNotFoundError(f"URL 매핑 실패: {s}")

    # 4) 로컬 경로 문자열
    p = Path(s)
    if not p.is_absolute():
        p = (SHOTS_DIR / shot_id / p).resolve()
    if not str(p).startswith(str((SHOTS_DIR / shot_id).resolve())):
        raise ValueError("허용 디렉터리 밖의 경로")
    if not p.exists():
        raise FileNotFoundError(f"이미지 없음: {p}")
    return p

# ---- ffmpeg ping-pong ----
def _make_pingpong(src: Path, dst: Path, fps: int = 24):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg가 설치되어 있지 않습니다.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    filt = ("split[vf][vr];"
            "[vr]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[rv];"
            "[vf]setpts=PTS-STARTPTS[fv];"
            "[fv][rv]concat=n=2:v=1:a=0[v]")
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-filter_complex", filt, "-map", "[v]",
        "-r", str(fps), "-pix_fmt", "yuv420p", str(dst)
    ]
    print("[pingpong]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)

# ---- 메인 파이프라인 ----
def run_pipeline(
    shot_id: str,
    base_fps: int = 3,
    target_fps: int = 24,
    pingpong: bool = True,
    src_image: str | None = None,
) -> str | None:
    shot_dir, key_dir, work_dir, out_dir = _ensure_dirs(shot_id)
    img_path = _coerce_src_image_path(shot_id, src_image)
    print(f"[run] source image = {img_path}")

    env = {**os.environ, "SHOTS_DIR": str(SHOTS_DIR)}
    if not env.get("REPLICATE_API_TOKEN"):
        print("[warn] REPLICATE_API_TOKEN 이 설정되지 않았습니다. (wan_runner가 필요로 합니다)")

    gen_out = work_dir / "wan_test.mp4"

    if WAN.exists():
        cmd = [
            sys.executable, str(WAN),
            "--image", str(img_path),
            "--prompt",
            ("locked-off shot; the character looks forward, then slowly shifts gaze to camera-left; "
             "motion limited to eyes only; head stays almost still; mouth remains closed throughout, "
             "no talking, no lip sync, no lip movement, no jaw motion, no teeth visible; "
             "neutral expression; subtle single blink; background unchanged; clean edges; "
             "no jitter, no flicker, no morphing, no warping"),
            "--num-frames", "81", "--resolution", "480p",
            "--out", str(gen_out),
        ]
    elif PIPE.exists():
        cmd = [
            sys.executable, str(PIPE),
            "--shot", shot_id,
            "--shots-dir", str(SHOTS_DIR),
            "--base-fps", str(base_fps),
            "--target-fps", str(target_fps),
        ]
    else:
        raise FileNotFoundError("scripts/wan_runner.py 또는 scripts/pipeline.py 없음")

    print("[gen]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True, env=env)

    if pingpong:
        src = gen_out if gen_out.exists() else sorted(work_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)[-1]
        dst = out_dir / f"{src.stem}_pingpong_FR.mp4"
        _make_pingpong(src, dst, fps=target_fps)
        return str(dst)

    mp4s = sorted(work_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    return str(mp4s[-1]) if mp4s else None
