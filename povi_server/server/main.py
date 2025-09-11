# povi-server/server/main.py
from fastapi import Response, FastAPI, HTTPException, Body
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
from .run import run_pipeline

app = FastAPI()

# ---- 워크스페이스 자동 탐색: server/main.py 기준 상위에서 'static'을 찾음 ----
def _find_workspace(start: Path) -> Path:
    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        if (p.parent / "static").exists():   # .../povi-project/static 구조
            return p.parent
    # fallback: .../povi-server/povi-server → parent의 parent가 프로젝트 루트
    return start.resolve().parents[2]

ROOT = Path(__file__).resolve().parents[1]          # .../povi-server/povi-server
WORKSPACE = _find_workspace(Path(__file__).resolve())
STATIC_DIR = (WORKSPACE / "static").resolve()       # ✅ 항상 프로젝트 루트/static
TEMPLATES_DIR = ROOT / "templates"
SHOTS_DIR = STATIC_DIR / "shots"                    # ✅ static/shots/*

print("[main] WORKSPACE  =", WORKSPACE)
print("[main] STATIC_DIR =", STATIC_DIR, "exists:", STATIC_DIR.exists())
print("[main] SHOTS_DIR  =", SHOTS_DIR, "exists:", SHOTS_DIR.exists())

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://[::1]:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ 정적 마운트 (항상)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ---- 헬퍼 ----
def _to_web_path(p: Path) -> str | None:
    try:
        rp = p.resolve()
        if rp.is_relative_to(STATIC_DIR):
            rel = rp.relative_to(STATIC_DIR)
            return f"/static/{rel.as_posix()}"
    except Exception:
        pass
    return None

def _shot_dir(shot_id: str) -> Path:
    sd = SHOTS_DIR / shot_id
    for sub in ("keyframes", "work", "out"):
        (sd / sub).mkdir(parents=True, exist_ok=True)
    return sd

# ---- 라우트 ----
@app.post("/shots/{shot_id}/run")
def run_shot(shot_id: str, payload: dict = Body(...)):
    final_path = run_pipeline(
        shot_id=shot_id,
        base_fps=int(payload.get("base_fps", 3)),
        target_fps=int(payload.get("target_fps", 24)),
        pingpong=bool(payload.get("pingpong", True)),
        src_image=payload.get("image"),  # data URL, /static 경로, 로컬경로 모두 허용
    )
    if not final_path:
        return JSONResponse({"ok": False, "error": "pipeline returned no file"}, status_code=500)
    web = _to_web_path(Path(final_path)) or final_path
    return {"ok": True, "final": web}

@app.get("/shots/{shot_id}/preview")
def get_preview(shot_id: str):
    sdir = _shot_dir(shot_id)
    out = sdir / "out"
    mp4s = sorted(out.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    if not mp4s:
        raise HTTPException(status_code=404, detail="No animation yet")
    return FileResponse(mp4s[-1])  # 최신본

@app.head("/shots/{shot_id}/preview", include_in_schema=False)
def head_preview(shot_id: str):
    sdir = _shot_dir(shot_id)
    out = sdir / "out"
    exists = any(out.glob("*.mp4"))
    return Response(status_code=200 if exists else 404)

# (선택) 빠른 디버그
@app.get("/_debug/paths")
def dbg_paths():
    return {
        "WORKSPACE": str(WORKSPACE),
        "STATIC_DIR": str(STATIC_DIR),
        "SHOTS_DIR": str(SHOTS_DIR),
        "OUT_LIST": [p.name for p in (SHOTS_DIR / "shot_001" / "out").glob("*.mp4")] if (SHOTS_DIR / "shot_001" / "out").exists() else [],
    }
