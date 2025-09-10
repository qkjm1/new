# povi-server/server/main.py
from fastapi import Response
from fastapi import FastAPI, HTTPException, Body
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
from .run import run_pipeline




app = FastAPI()

origins = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://[::1]:5500",   # ← 브라우저가 IPv6 로컬을 쓰는 경우
]

# server/main.py 파일 기준으로 "shared" 폴더가 있는 상위 루트를 자동 탐색
def _find_workspace(start: Path) -> Path:
    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        if (p.parent / "shared").exists():   # .../povi-project/shared 구조
            return p.parent
    # fallback: 기존 추정 (server/main.py → .../povi-server/povi-server → parent가 povi-project)
    return (start.resolve().parents[1]).parent

ROOT = Path(__file__).resolve().parents[1]  # 보통 .../povi-server/povi-server
WORKSPACE = _find_workspace(Path(__file__).resolve())
SHARED_DIR = WORKSPACE / "shared"           # ← 항상 프로젝트 루트/shared
STATIC_DIR = ROOT / "static"
TEMPLATES_DIR = ROOT / "templates"
SHARED_SHOTS_DIR = SHARED_DIR / "shots"
SHARED_SHOTS_DIR = SHARED_DIR / "shots"   


# 2) (임시) 디버그 로그 — 정의 이후에 찍어야 NameError가 안 납니다
print("SHARED_DIR =", SHARED_DIR, "exists:", SHARED_DIR.exists())
print("TEST FILE =", (SHARED_DIR / "shots/shot_001/keyframes/0001.png"),
      "exists:", (SHARED_DIR / "shots/shot_001/keyframes/0001.png").exists())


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

# ★ 여기도 수정: 프로젝트 루트의 shared로 마운트
app.mount("/shared", StaticFiles(directory=str(SHARED_DIR)), name="shared")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ==== 헬퍼 ====
def _to_web_path(p: Path) -> str | None:
    try:
        rp = p.resolve()
        if rp.is_relative_to(SHARED_DIR.resolve()):
            rel = rp.relative_to(SHARED_DIR)
            return f"/shared/{rel.as_posix()}"
    except Exception:
        pass
    return None


def _shot_dir(shot_id: str) -> Path:
    sd = SHARED_SHOTS_DIR / shot_id 
    if not sd.exists():
        (sd / "keyframes").mkdir(parents=True, exist_ok=True)
        (sd / "work").mkdir(parents=True, exist_ok=True)
        (sd / "out").mkdir(parents=True, exist_ok=True)
    return sd

def _latest_mp4(sdir: Path) -> Path | None:
    cand = []
    for sub in ("out", "work"):
        p = sdir / sub
        if p.exists():
            cand += list(p.glob("*.mp4"))
    if not cand:
        return None
    cand.sort(key=lambda x: x.stat().st_mtime)
    return cand[-1]



# ==== 라우트 ====
@app.post("/shots/{shot_id}/run")
def run_shot(shot_id: str, payload: dict = Body(...)):
    final_path = run_pipeline(
        shot_id=shot_id,
        base_fps=int(payload.get("base_fps", 3)),
        target_fps=int(payload.get("target_fps", 24)),
        pingpong=bool(payload.get("pingpong", True)),
        src_image=payload.get("image")
    )
    if not final_path:
        return JSONResponse({"ok": False, "error": "pipeline returned no file"}, status_code=500)
    web = _to_web_path(Path(final_path)) or final_path
    return {"ok": True, "final": web}

@app.get("/shots/{shot_id}/preview")
def get_preview(shot_id: str):
    # 가장 최근 mp4를 찾아 반환
    sdir = _shot_dir(shot_id)
    out = sdir / "out"
    mp4s = sorted(out.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    if not mp4s:
        raise HTTPException(status_code=404, detail="No animation yet")
    return FileResponse(mp4s[-1])

# HEAD 프리뷰(콘솔 405 방지)
@app.head("/shots/{shot_id}/preview", include_in_schema=False)
def head_preview(shot_id: str):
    sdir = _shot_dir(shot_id)
    out = sdir / "out"
    exists = any(out.glob("*.mp4"))
    return Response(status_code=200 if exists else 404)
