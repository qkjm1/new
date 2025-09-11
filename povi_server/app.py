# app.py (single-level povi-server layout)
from pathlib import Path
from dotenv import load_dotenv
from fastapi import APIRouter
import sys, subprocess, shutil
import requests

# ✅ .env chain-load
BASE_DIR = Path(__file__).resolve().parent
for name in (".env", ".env.local", ".env.sample"):
    load_dotenv(BASE_DIR / name, override=False)

import os
import uuid
import base64
from typing import Dict, Optional

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel
from openai import OpenAI

from analysis import analyze_voice, OPENAI_MODEL, OPENAI_API_KEY

app = FastAPI(title="Voice → Description → Image Prompt")
router = APIRouter()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Project root is the parent of povi-server (one-level layout)
PROJECT_ROOT = BASE_DIR.parent
STATIC_DIR = (PROJECT_ROOT / "static").resolve()
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

TEMPLATES_DIR = BASE_DIR / "templates"
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# (optional) OpenAI image client
if not os.getenv("OPENAI_API_KEY"):
    print("[app.py] WARNING: OPENAI_API_KEY is not set. /image/render disabled.")
    image_client: Optional[OpenAI] = None
else:
    image_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    idx = TEMPLATES_DIR / "index.html"
    if idx.exists():
        return templates.TemplateResponse("index.html", {"request": request})
    return HTMLResponse("<h3>Server is running. POST /analyze_upload</h3>", status_code=200)

import tempfile

@app.post("/analyze_upload")
async def analyze_upload(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower() or ".wav"
    data = await file.read()
    tmp_path = None
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
        try:
            tmp.write(data)
            tmp.flush()
            tmp_path = tmp.name
        finally:
            tmp.close()
        analysis = analyze_voice(tmp_path)
        feat = analysis.get("features", {})
        if feat.get("is_silent") or (feat.get("duration_sec") or 0) < 0.6:
            return JSONResponse(
                {"ok": False, "error": "목소리가 명확하지 않습니다. 주변 소음을 줄이고 조금 더 길게 녹음해주세요."},
                status_code=400
            )
        payload: Dict = {
            "ok": True,
            "file": {"name": file.filename, "saved_as": None, "path": None, "persisted": False},
            "features": feat,
            "description": analysis.get("description_ko", ""),
            "en_prompt": analysis.get("en_prompt", ""),
            "negative": analysis.get("negative", ""),
            "style_tags": analysis.get("style_tags", ""),
            "palette": analysis.get("palette", []),
            "seed": analysis.get("seed", ""),
            "avatar": analysis.get("avatar", {}),
            "llm_status": analysis.get("llm_status", {}),
        }
        return JSONResponse(payload)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

@app.post("/analyze_api")
async def analyze_api(file: UploadFile = File(...)):
    return await analyze_upload(file)

class ImageReq(BaseModel):
    prompt: str
    negativePrompt: str = ""
    width: int = 768
    height: int = 768


def _save_b64_png(b64: str) -> str:
    out_dir = STATIC_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(b64)
    name = f"{uuid.uuid4().hex}.png"
    p = out_dir / name
    with open(p, "wb") as f: f.write(raw)
    return f"/static/out/{name}"

# === 보조 함수: shot 디렉토리 구성 + 키프레임/scene 강제 갱신 ===
def _setup_shot_dirs_and_keyframe(STATIC: Path, RIFE: Path, shot_id: str) -> None:
    kf_dir   = RIFE / f"project/{shot_id}/keyframes"
    work_dir = RIFE / f"project/{shot_id}/work"
    out_dir  = RIFE / f"project/{shot_id}/out"
    t_dir    = RIFE / f"project/{shot_id}/timing"
    for d in (kf_dir, work_dir, out_dir, t_dir):
        d.mkdir(parents=True, exist_ok=True)

    src_img = STATIC / "out" / "0001.png"
    if not src_img.exists():
        raise FileNotFoundError(f"missing: {src_img}")

    # ✅ 항상 덮어쓰기 (최신 0001.png 보장)
    shutil.copy2(src_img, kf_dir / "0001.png")

    # ✅ ffmpeg concat 경고 제거: scene.txt를 단일 프레임으로 재작성
    (t_dir / "scene.txt").write_text(
        "file '../keyframes/0001.png'\n"
        "duration 1.0\n",
        encoding="utf-8"
    )

@app.post("/run_animation")
def run_animation(shot_id: str = "shot_001"):
    ROOT   = PROJECT_ROOT
    STATIC = ROOT / "static"
    RIFE   = ROOT / "vscode-rife-starter"

    # 0) 최신 키프레임/scene 강제 세팅
    try:
        _setup_shot_dirs_and_keyframe(STATIC, RIFE, shot_id)
    except Exception as e:
        return JSONResponse({"ok": False, "stage": "setup", "error": str(e)}, status_code=400)

    # 1) WAN
    env = os.environ.copy()
    if not env.get("REPLICATE_API_TOKEN"):
        return JSONResponse({"ok": False, "stage": "wan", "error": "REPLICATE_API_TOKEN missing"}, status_code=500)

    wan_cmd = [
        sys.executable, "scripts/wan_runner.py",
        "--image", f"project/{shot_id}/keyframes/0001.png",
        "--prompt", "locked-off shot; the character looks forward, then slowly shifts gaze to camera-left; motion limited to eyes only; head stays almost still; mouth remains closed throughout, no talking, no lip sync, no lip movement, no jaw motion, no teeth visible; neutral expression; subtle single blink; background unchanged; clean edges; no jitter, no flicker, no morphing, no warping; finally, the character transitions into a gentle, soft smile, subtle and natural, like a calm happy person",
        "--num-frames", "81",
        "--resolution", "480p",
        "--out", f"project/{shot_id}/work/wan_raw.mp4",
    ]
    wan = subprocess.run(wan_cmd, cwd=RIFE, env=env, capture_output=True, text=True)
    if wan.returncode != 0:
        return JSONResponse({"ok": False, "stage": "wan", "returncode": wan.returncode, "stderr": wan.stderr[-2000:]}, status_code=500)

    # 파이프라인 표준 입력명으로 복제 (일부 스크립트가 base_rev.mp4를 기대)
    shutil.copyfile(RIFE / f"project/{shot_id}/work/wan_raw.mp4",
                    RIFE / f"project/{shot_id}/work/base_rev.mp4")

    # 2) RIFE (실패해도 폴백)
    rife_cmd = [
        sys.executable, "-u", "scripts/pipeline.py",
        "--shot", shot_id, "--base-fps", "3", "--target-fps", "24",
        "--exp", "auto", "--uhd", "1", "--fit", "auto", "--speed", "1.0"
    ]
    rife = subprocess.run(rife_cmd, cwd=RIFE, capture_output=True, text=True)
    rife_ok = (rife.returncode == 0)

    # 3) 핑퐁 입력 후보 (RIFE 성공 우선, 실패 시 wan_raw 폴백)
    candidates = [
        f"project/{shot_id}/work/rife_rev_24fps_raw.mp4",
        f"project/{shot_id}/work/wan_rife_24.mp4",
        f"project/{shot_id}/out/rife_rev_24fps_raw.mp4",
        f"project/{shot_id}/out/wan_rife_24.mp4",
    ]
    inp = next((c for c in candidates if (RIFE / c).exists()), f"project/{shot_id}/work/wan_raw.mp4")

    # 4) 핑퐁 생성
    ping_cmd = [
        "ffmpeg","-y","-i", inp,
        "-filter_complex",
        "split[vf][vr];[vr]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[vr2];"
        "[vf]setpts=PTS-STARTPTS[vf2];[vf2][vr2]concat=n=2:v=1:a=0[v]",
        "-map","[v]","-r","24","-pix_fmt","yuv420p",
        f"project/{shot_id}/out/pingpong_24.mp4"
    ]
    ping = subprocess.run(ping_cmd, cwd=RIFE, capture_output=True, text=True)
    if ping.returncode != 0:
        return JSONResponse({"ok": False, "stage": "ffmpeg", "returncode": ping.returncode, "stderr": ping.stderr[-2000:], "input": inp}, status_code=500)

    # 5) static 발행
    src = RIFE / f"project/{shot_id}/out/pingpong_24.mp4"
    dst = STATIC / f"shots/{shot_id}/preview.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

    return {
        "ok": True,
        "preview": f"/static/shots/{shot_id}/preview.mp4",
        "rife_ok": rife_ok,
        **({"rife_stderr": rife.stderr[-600:]} if not rife_ok else {})
    }


# ---- 프론트 호환 별칭(없으면 추가) ----
@app.post("/shots/{shot_id}/run")
def shots_run(shot_id: str):
    return run_animation(shot_id)

@app.get("/shots/{shot_id}/preview")
def shots_preview(shot_id: str):
    p = STATIC_DIR / "shots" / shot_id / "preview.mp4"
    if not p.exists():
        return JSONResponse({"ok": False, "error": "preview not found"}, status_code=404)
    return FileResponse(p, media_type="video/mp4")

@app.post("/image/render")
def image_render(req: ImageReq):
    backend = os.getenv("IMAGE_BACKEND", "openai").lower()
    if backend == "webui":
        webui = os.getenv("WEBUI_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
        payload = {
            "prompt": req.prompt,
            "negative_prompt": req.negativePrompt or "",
            "width": req.width,
            "height": req.height,
            "steps": 28,
            "cfg_scale": 7.0,
            "sampler_name": "DPM++ 2M Karras",
        }
        try:
            r = requests.post(f"{webui}/sdapi/v1/txt2img", json=payload, timeout=(10, 900))
            r.raise_for_status()
            js = r.json()
            if not js.get("images"):
                return JSONResponse({"ok": False, "error": "no image from webui"}, status_code=502)
            image_url = _save_b64_png(js["images"][0])
            return {"ok": True, "backend": "webui", "image": image_url}
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"webui error: {e}"}, status_code=502)
    elif backend == "openai":
        return JSONResponse({"detail": "OpenAI image generation is not configured."}, status_code=503)
    else:
        return JSONResponse({"ok": False, "error": f"unknown backend: {backend}"}, status_code=400)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_enabled": bool(OPENAI_API_KEY),
        "llm_model": OPENAI_MODEL if OPENAI_API_KEY else None,
    }

@app.post("/api/refresh_latest_image")
def refresh_latest_image():
    out_dir = STATIC_DIR / "out"
    pngs = sorted(out_dir.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pngs:
        return JSONResponse({"ok": False, "error": "No images found"}, status_code=404)
    latest = pngs[0]
    target = out_dir / "0001.png"
    try:
        if latest.resolve() != target.resolve():
            shutil.copy2(latest, target)
        return {"ok": True, "latest": latest.name, "copied_to": str(target)}
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"copy failed: {e}"}, status_code=500)


@app.get("/_debug/backend")
def dbg_backend():
    return {"IMAGE_BACKEND": os.getenv("IMAGE_BACKEND"), "WEBUI_BASE_URL": os.getenv("WEBUI_BASE_URL")}

@app.get("/_debug/paths")
def dbg_paths():
    return {"BASE_DIR": str(BASE_DIR), "STATIC_DIR": str(STATIC_DIR),
            "OUT_DIR": str(STATIC_DIR / "out"),
            "OUT_LIST": [p.name for p in (STATIC_DIR / "out").glob("*.png")][:10]}

@app.get("/_debug/preview")
def dbg_preview():
    p = STATIC_DIR / "shots" / "shot_001" / "preview.mp4"
    return {"STATIC_DIR": str(STATIC_DIR), "PREVIEW": str(p),
            "exists": p.exists(), "size": (p.stat().st_size if p.exists() else 0)}
    



def _find_pingpong(rife_root: Path, shot_id: str) -> Path | None:
    candidates = [
        rife_root / f"project/{shot_id}/out/pingpong_24.mp4",
        rife_root / f"project/{shot_id}/pingpong_24.mp4",
        rife_root / f"project/{shot_id}/out/pingpong_FR.mp4",
        rife_root / f"project/{shot_id}/pingpong_FR.mp4",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

@app.post("/shots/{shot_id}/publish")
def shots_publish(shot_id: str = "shot_001"):
    ROOT = PROJECT_ROOT
    RIFE = ROOT / "vscode-rife-starter"
    STATIC = ROOT / "static"

    src = _find_pingpong(RIFE, shot_id)
    if not src:
        return JSONResponse(
            {"ok": False, "error": "pingpong not found",
             "searched": [
               f"project/{shot_id}/out/pingpong_24.mp4",
               f"project/{shot_id}/pingpong_24.mp4",
               f"project/{shot_id}/out/pingpong_FR.mp4",
               f"project/{shot_id}/pingpong_FR.mp4",
             ]},
            status_code=404
        )
    dst_dir = STATIC / f"shots/{shot_id}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "preview.mp4"
    shutil.copy2(src, dst)
    return {"ok": True, "src": str(src), "dst": str(dst), "size": dst.stat().st_size}

