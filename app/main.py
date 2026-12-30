import asyncio
import base64
import gc
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from deep_translator import GoogleTranslator
from fastapi import Body, Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    authenticate_user,
    change_own_password,
    delete_user_by_id,
    get_user_by_session,
    init_auth_db,
    list_users,
    register_user,
    require_superadmin,
    require_user,
    reset_user_password,
    revoke_session,
    update_user_status,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu").strip().lower()
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "2"))
DEFAULT_WHISPER_HOTWORDS = os.getenv("WHISPER_HOTWORDS", "").strip()
DEFAULT_WHISPER_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

LOCAL_MODEL_PRESETS: dict[str, dict[str, str]] = {
    "quan-transcribe": {
        "repo": "qnguyen3/QUAN-Transcribe-1.0",
        "label": "⚡ QUAN-Transcribe 1.0 (Siêu nhanh x19 · Chuyên Việt · 0 ảo giác)",
        "lang_hint": "vi",
        "backend": "quan",
    },
    "large-v3": {
        "repo": "large-v3",
        "label": "Whisper large-v3 (Chuẩn nhất · Đa ngôn ngữ)",
        "lang_hint": "multi",
        "backend": "whisper",
    },
    "erax-wow-turbo": {
        "repo": "erax-ai/EraX-WoW-Turbo-V1.1-CT2",
        "label": "EraX-WoW-Turbo v1.1 (Chuyên Việt–Anh · Siêu nhanh)",
        "lang_hint": "vi-en",
        "backend": "whisper",
    },
    "phowhisper-large": {
        "repo": "kiendt/PhoWhisper-large-ct2",
        "label": "VinAI PhoWhisper-large (Chuyên Tiếng Việt 3 miền)",
        "lang_hint": "vi",
        "backend": "whisper",
    },
    "large-v3-turbo": {
        "repo": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "label": "Whisper large-v3-turbo (Nhanh x2.5 · Đa ngôn ngữ)",
        "lang_hint": "multi",
        "backend": "whisper",
    },
}

DEFAULT_LOCAL_MODEL_KEY = (
    WHISPER_MODEL_NAME
    if WHISPER_MODEL_NAME in LOCAL_MODEL_PRESETS
    else "large-v3"
)
DEFAULT_GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
DEFAULT_GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MAX_SINGLE_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per live rolling chunk
MAX_PART_BYTES = 25 * 1024 * 1024  # 25 MB per file upload slice
MAX_JOB_TOTAL_BYTES = 350 * 1024 * 1024  # 350 MB max uploaded meeting file
DEFAULT_SEGMENT_SECONDS = 120
AUTO_CLEANUP_HOURS = float(os.getenv("AUTO_CLEANUP_HOURS", "24"))
MAX_TMP_STORAGE_MB = float(os.getenv("MAX_STORAGE_MB", "1024"))

DEFAULT_ARCHIVE_MAX_MB = float(os.getenv("DEFAULT_ARCHIVE_MAX_MB", "200"))
DEFAULT_ARCHIVE_MAX_MEETINGS = int(os.getenv("DEFAULT_ARCHIVE_MAX_MEETINGS", "3"))
ARCHIVE_AUDIO_BITRATE = os.getenv("ARCHIVE_AUDIO_BITRATE", "32k")  # ~14.4 MB/hr -> ~29 MB per 2h meeting

JOBS_ROOT = Path(os.getenv("JOBS_ROOT", "/tmp/vb_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

RECORDINGS_ROOT = Path(os.getenv("RECORDINGS_ROOT", "/data/recordings"))
RECORDINGS_ROOT.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = RECORDINGS_ROOT / "_settings.json"

VN_TZ = timezone(timedelta(hours=7))

app = FastAPI(title="Voice Bridge v3.0 — Secure Long Meeting Recorder & Vault (VI / EN)", version="3.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_loaded = False
_whisper_loaded_key = ""
_whisper_loaded_repo = ""
_quan_model = None
_quan_device_used = ""

_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}

_rec_lock = threading.Lock()


def _unload_quan_unlocked() -> None:
    global _quan_model, _quan_device_used
    if _quan_model is not None:
        _quan_model = None
        _quan_device_used = ""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _unload_whisper_unlocked() -> None:
    global _whisper_model, _whisper_loaded, _whisper_loaded_key, _whisper_loaded_repo
    if _whisper_model is not None:
        _whisper_model = None
        _whisper_loaded = False
        _whisper_loaded_key = ""
        _whisper_loaded_repo = ""
        gc.collect()


def get_quan_model():
    global _quan_model, _quan_device_used, _whisper_loaded, _whisper_loaded_key, _whisper_loaded_repo
    if _quan_model is not None:
        return _quan_model, _quan_device_used
    with _whisper_lock:
        if _quan_model is not None:
            return _quan_model, _quan_device_used
        _unload_whisper_unlocked()
        try:
            import torch
            from quan_transcribe import QuanTranscribe
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Server chưa cài gói QUAN-Transcribe / PyTorch CUDA: {exc}",
            )
        target_dev = "cuda" if (WHISPER_DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
        repo_id = LOCAL_MODEL_PRESETS["quan-transcribe"]["repo"]
        print(f"[voice-bridge] Loading QUAN-Transcribe-1.0 ({repo_id}) on {target_dev}...", flush=True)
        _quan_model = QuanTranscribe.from_pretrained(
            repo_id,
            device=target_dev,
            token=HF_TOKEN or True,
        )
        _quan_device_used = target_dev
        _whisper_loaded = True
        _whisper_loaded_key = "quan-transcribe"
        _whisper_loaded_repo = repo_id
    return _quan_model, _quan_device_used


def resolve_local_model(model_key: Optional[str] = None) -> tuple[str, str]:
    raw = (model_key or "").strip()
    if not raw:
        if WHISPER_MODEL_NAME in LOCAL_MODEL_PRESETS:
            return WHISPER_MODEL_NAME, LOCAL_MODEL_PRESETS[WHISPER_MODEL_NAME]["repo"]
        return WHISPER_MODEL_NAME, WHISPER_MODEL_NAME
    if raw in LOCAL_MODEL_PRESETS:
        return raw, LOCAL_MODEL_PRESETS[raw]["repo"]
    # Allow fallback to env default if unknown key supplied
    if WHISPER_MODEL_NAME in LOCAL_MODEL_PRESETS:
        return WHISPER_MODEL_NAME, LOCAL_MODEL_PRESETS[WHISPER_MODEL_NAME]["repo"]
    return WHISPER_MODEL_NAME, WHISPER_MODEL_NAME


def get_whisper_model(model_key: Optional[str] = None):
    global _whisper_model, _whisper_loaded, _whisper_loaded_key, _whisper_loaded_repo
    resolved_key, repo_id = resolve_local_model(model_key)
    if _whisper_model is not None and _whisper_loaded_repo == repo_id:
        return _whisper_model, resolved_key
    with _whisper_lock:
        if _whisper_model is not None and _whisper_loaded_repo == repo_id:
            return _whisper_model, resolved_key
        # Free previous GPU/CPU model cleanly before loading another preset
        _unload_quan_unlocked()
        if _whisper_model is not None:
            print(f"[voice-bridge] Switching Whisper model: {_whisper_loaded_key} -> {resolved_key} ({repo_id})", flush=True)
            _unload_whisper_unlocked()

        from faster_whisper import WhisperModel

        try:
            if WHISPER_DEVICE == "cuda":
                _whisper_model = WhisperModel(
                    repo_id,
                    device="cuda",
                    compute_type=WHISPER_COMPUTE_TYPE,
                )
            else:
                _whisper_model = WhisperModel(
                    repo_id,
                    device="cpu",
                    compute_type=WHISPER_COMPUTE_TYPE,
                    cpu_threads=WHISPER_CPU_THREADS,
                )
        except Exception as exc:
            print(
                f"[voice-bridge] WARN: Failed to load Whisper '{repo_id}' on {WHISPER_DEVICE} ({exc}), falling back to CPU int8",
                flush=True,
            )
            _whisper_model = WhisperModel(
                repo_id,
                device="cpu",
                compute_type="int8",
                cpu_threads=WHISPER_CPU_THREADS,
            )
        _whisper_loaded = True
        _whisper_loaded_key = resolved_key
        _whisper_loaded_repo = repo_id
    return _whisper_model, resolved_key


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def get_dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


# ================= VPS PERSISTENT RECORDINGS VAULT & QUOTA =================

def load_vault_settings() -> dict[str, Any]:
    defaults = {
        "max_mb": DEFAULT_ARCHIVE_MAX_MB,
        "max_meetings": DEFAULT_ARCHIVE_MAX_MEETINGS,
        "auto_save_live": True,
        "auto_save_uploads": True,
    }
    if not SETTINGS_FILE.exists():
        return defaults
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return {
            "max_mb": max(30.0, min(50000.0, float(data.get("max_mb", defaults["max_mb"])))),
            "max_meetings": max(1, min(200, int(data.get("max_meetings", defaults["max_meetings"])))),
            "auto_save_live": bool(data.get("auto_save_live", True)),
            "auto_save_uploads": bool(data.get("auto_save_uploads", True)),
        }
    except Exception:
        return defaults


def save_vault_settings(new_cfg: dict[str, Any]) -> dict[str, Any]:
    cur = load_vault_settings()
    if "max_mb" in new_cfg:
        cur["max_mb"] = max(30.0, min(50000.0, float(new_cfg["max_mb"])))
    if "max_meetings" in new_cfg:
        cur["max_meetings"] = max(1, min(200, int(new_cfg["max_meetings"])))
    if "auto_save_live" in new_cfg:
        cur["auto_save_live"] = bool(new_cfg["auto_save_live"])
    if "auto_save_uploads" in new_cfg:
        cur["auto_save_uploads"] = bool(new_cfg["auto_save_uploads"])
    SETTINGS_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    enforce_vault_quota()
    return cur


def _recording_dir(rec_id: str) -> Path:
    safe_id = "".join(c for c in rec_id if c.isalnum() or c in ("-", "_"))
    if not safe_id:
        raise HTTPException(status_code=400, detail="Mã cuộc họp không hợp lệ.")
    return RECORDINGS_ROOT / safe_id


def _load_recording_meta(rec_dir: Path) -> Optional[dict[str, Any]]:
    meta_file = rec_dir / "meta.json"
    if not meta_file.exists():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["size_bytes"] = get_dir_size_bytes(rec_dir)
        meta["size_mb"] = round(meta["size_bytes"] / (1024 * 1024), 2)
        meta["has_merged_audio"] = (rec_dir / "meeting.ogg").exists()
        meta["chunk_count"] = len(list((rec_dir / "chunks").glob("chunk_*.ogg"))) if (rec_dir / "chunks").exists() else 0
        return meta
    except Exception:
        return None


def _save_recording_meta(rec_dir: Path, meta: dict[str, Any]) -> None:
    rec_dir.mkdir(parents=True, exist_ok=True)
    # Strip computed fields before saving
    clean = {k: v for k, v in meta.items() if k not in ("size_bytes", "size_mb", "has_merged_audio", "chunk_count")}
    (rec_dir / "meta.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")


def list_all_recordings() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not RECORDINGS_ROOT.exists():
        return items
    for child in RECORDINGS_ROOT.iterdir():
        if child.is_dir() and not child.name.startswith("_"):
            meta = _load_recording_meta(child)
            if meta:
                items.append(meta)
    items.sort(key=lambda m: m.get("created_at", 0), reverse=True)
    return items


def enforce_vault_quota(protect_id: Optional[str] = None) -> int:
    """Auto-evict oldest finished recordings when exceeding max_meetings or max_mb."""
    cfg = load_vault_settings()
    max_bytes = int(cfg["max_mb"] * 1024 * 1024)
    max_meetings = int(cfg["max_meetings"])
    evicted = 0

    with _rec_lock:
        while True:
            recs = list_all_recordings()
            total_bytes = sum(r["size_bytes"] for r in recs)
            evictable = [
                r for r in recs
                if r["id"] != protect_id and r.get("status") != "recording"
            ]
            if not evictable:
                break
            over_count = len(recs) > max_meetings
            over_size = total_bytes > max_bytes
            if not over_count and not over_size:
                break
            oldest = min(evictable, key=lambda r: r.get("created_at", 0))
            shutil.rmtree(RECORDINGS_ROOT / oldest["id"], ignore_errors=True)
            evicted += 1
    return evicted


def encode_to_opus_ogg(input_path: str, output_ogg: str) -> None:
    """Compress audio to crisp mono Opus 32kbps (~14.4 MB/hour, ~29 MB per 2h meeting)."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "libopus",
        "-b:a",
        ARCHIVE_AUDIO_BITRATE,
        "-vbr",
        "on",
        "-application",
        "voip",
        output_ogg,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg opus encode error: {proc.stderr[-300:]}")


def merge_recording_chunks(rec_dir: Path) -> Optional[Path]:
    """Losslessly concatenate chunk_*.ogg into meeting.ogg via ffmpeg concat demuxer (<0.5s)."""
    merged = rec_dir / "meeting.ogg"
    chunks_dir = rec_dir / "chunks"
    if not chunks_dir.exists():
        return merged if merged.exists() else None
    chunk_files = sorted(chunks_dir.glob("chunk_*.ogg"))
    if not chunk_files:
        return merged if merged.exists() else None

    if len(chunk_files) == 1:
        shutil.copy2(chunk_files[0], merged)
        return merged

    concat_list = rec_dir / "concat.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in chunk_files]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(merged),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            # Fallback: re-encode concat if headers differ
            cmd2 = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:a",
                "libopus",
                "-b:a",
                ARCHIVE_AUDIO_BITRATE,
                str(merged),
            ]
            proc2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=300)
            if proc2.returncode != 0:
                raise RuntimeError(f"ffmpeg merge failed: {proc2.stderr[-300:]}")
    finally:
        if concat_list.exists():
            try:
                concat_list.unlink()
            except OSError:
                pass
    return merged if merged.exists() else None


def append_chunk_to_recording(
    rec_id: str,
    input_audio_path: str,
    label: str,
    vi_text: str,
    en_text: str,
    duration_sec: float,
    engine: str,
    detected_language: str,
) -> None:
    rec_dir = _recording_dir(rec_id)
    if not (rec_dir / "meta.json").exists():
        return
    chunks_dir = rec_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    with _rec_lock:
        meta = _load_recording_meta(rec_dir)
        if not meta:
            return
        idx = len(meta.get("segments", [])) + 1
    out_ogg = chunks_dir / f"chunk_{idx:04d}.ogg"
    encode_to_opus_ogg(input_audio_path, str(out_ogg))

    with _rec_lock:
        meta = _load_recording_meta(rec_dir)
        if not meta:
            return
        meta.setdefault("segments", []).append(
            {
                "index": idx,
                "label": label,
                "detected_language": detected_language,
                "vi": vi_text,
                "en": en_text,
                "duration_sec": round(duration_sec, 2),
            }
        )
        meta["duration_sec"] = round(float(meta.get("duration_sec", 0.0)) + float(duration_sec or 0.0), 2)
        meta["engine"] = engine or meta.get("engine", "")
        meta["updated_at"] = time.time()
        _save_recording_meta(rec_dir, meta)

    enforce_vault_quota(protect_id=rec_id)


# ================= AUDIO CONVERSION & TRANSLATION =================

def convert_to_wav_16k(input_path: str, output_path: str) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        output_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Không đọc được định dạng âm thanh (ffmpeg error): {proc.stderr[-300:]}",
        )


def split_audio_to_wav_segments(input_path: str, out_dir: Path, segment_sec: int) -> list[Path]:
    out_pattern = str(out_dir / "chunk_%04d.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "segment",
        "-segment_time",
        str(segment_sec),
        "-reset_timestamps",
        "1",
        out_pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg không thể tách file âm thanh: {proc.stderr[-300:]}")
    chunks = sorted(out_dir.glob("chunk_*.wav"))
    if not chunks:
        raise RuntimeError("Không tìm thấy luồng âm thanh hợp lệ trong file.")
    return chunks


def _split_chunks(text: str, max_len: int) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current = ""
    for part in text.replace("\n", " \n ").split(" "):
        if not part:
            continue
        candidate = (current + " " + part).strip() if current else part
        if len(candidate) > max_len and current:
            chunks.append(current)
            current = part
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _translate_mymemory(text: str, source: str, target: str) -> str:
    src = "en" if source == "en" else ("vi" if source == "vi" else "autodetect")
    if src == "autodetect":
        return ""
    translated_parts: list[str] = []
    with httpx.Client(timeout=12.0) as client:
        for chunk in _split_chunks(text, 450):
            resp = client.get(
                "https://api.mymemory.translated.net/get",
                params={"q": chunk, "langpair": f"{src}|{target}"},
            )
            if resp.status_code != 200:
                return ""
            data = resp.json()
            if data.get("responseStatus") not in (200, "200"):
                return ""
            t = (data.get("responseData") or {}).get("translatedText") or ""
            if not t or "MYMEMORY WARNING" in t.upper():
                return ""
            translated_parts.append(t.strip())
    return " ".join(translated_parts).strip()


def _translate_lingva(text: str, source: str, target: str) -> str:
    src = source if source in ("vi", "en") else "auto"
    mirrors = ["https://lingva.ml", "https://lingva.thedaviddelta.com"]
    with httpx.Client(timeout=12.0) as client:
        for base in mirrors:
            try:
                translated_parts: list[str] = []
                ok = True
                for chunk in _split_chunks(text, 450):
                    encoded = urllib.parse.quote(chunk, safe="")
                    r = client.get(f"{base}/api/v1/{src}/{target}/{encoded}")
                    if r.status_code != 200:
                        ok = False
                        break
                    t = (r.json().get("translation") or "").strip()
                    if not t:
                        ok = False
                        break
                    translated_parts.append(t)
                if ok and translated_parts:
                    return " ".join(translated_parts).strip()
            except Exception:
                continue
    return ""


def translate_text(text: str, source: str, target: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if source == target:
        return cleaned

    try:
        res = _translate_mymemory(cleaned, source, target)
        if res:
            return res
    except Exception:
        pass

    try:
        res = _translate_lingva(cleaned, source, target)
        if res:
            return res
    except Exception:
        pass

    try:
        translated_parts = [
            GoogleTranslator(source=source, target=target).translate(chunk) or chunk
            for chunk in _split_chunks(cleaned, 4000)
        ]
        res = " ".join(translated_parts).strip()
        if res:
            return res
    except Exception:
        pass

    return ""


def normalize_lang(lang: Optional[str]) -> str:
    if not lang:
        return "auto"
    low = lang.lower().strip()
    if low.startswith("vi") or "viet" in low:
        return "vi"
    if low.startswith("en") or "eng" in low:
        return "en"
    return low


_HALLUCINATION_PATTERNS = [
    re.compile(r"hãy\s+subscribe\s+cho\s+kênh\s+[^\n.!?]{0,60}để\s+không\s+bỏ\s+lỡ\s+những\s+video\s+hấp\s+dẫn[.!?\s]*", re.IGNORECASE),
    re.compile(r"subscribe\s+(?:to\s+)?(?:the\s+)?(?:ghiền\s+mì\s+gõ|la\s+la\s+school|lalaschool)[^\n.!?]{0,80}[.!?\s]*", re.IGNORECASE),
    re.compile(r"đăng\s+ký\s+kênh\s+(?:để\s+)?(?:ủng\s+hộ|không\s+bỏ\s+lỡ)[^\n.!?]{0,60}[.!?\s]*", re.IGNORECASE),
    re.compile(r"(?:^|\s)cảm\s+ơn\s+(?:các\s+bạn\s+)?đã\s+theo\s+dõi(?:\s+và\s+hẹn\s+gặp\s+lại)?[.!?\s]*$", re.IGNORECASE),
    re.compile(r"(?:^|\s)chúc\s+các\s+bạn\s+xem\s+video\s+vui\s+vẻ[.!?\s]*$", re.IGNORECASE),
    re.compile(r"(?:^|\s)thank(?:s|\s+you)\s+(?:so\s+much\s+)?for\s+watching[.!?\s]*$", re.IGNORECASE),
]


def _strip_whisper_hallucinations(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    for pat in _HALLUCINATION_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" \t\r\n-•·,;")
    return cleaned


def _transcribe_quan_local(wav_path: str) -> dict:
    asr, dev = get_quan_model()
    duration = 0.0
    try:
        import soundfile as sf

        duration = float(sf.info(wav_path).duration or 0.0)
    except Exception:
        pass

    with _whisper_lock:
        raw_text = asr.transcribe(wav_path, batch_seconds=180.0)
    if isinstance(raw_text, list):
        original_text = " ".join(str(x).strip() for x in raw_text if str(x).strip()).strip()
    else:
        original_text = str(raw_text or "").strip()

    dtype_lbl = "bf16" if dev == "cuda" else "fp32"
    engine_label = f"QUAN-Transcribe 1.0 ({dev}/{dtype_lbl})"
    if not original_text:
        return {
            "detected_language": "vi",
            "original_text": "",
            "vi": "",
            "en": "",
            "duration_sec": round(duration, 2),
            "engine": engine_label,
        }

    en_text = translate_text(original_text, "vi", "en")
    return {
        "detected_language": "vi",
        "original_text": original_text,
        "vi": original_text,
        "en": en_text,
        "duration_sec": round(duration, 2),
        "engine": engine_label,
    }


def transcribe_local(
    wav_path: str,
    source_lang: str,
    local_model: str = "",
    hotwords: str = "",
    initial_prompt: str = "",
) -> dict:
    resolved_key, _ = resolve_local_model(local_model)
    if resolved_key == "quan-transcribe":
        return _transcribe_quan_local(wav_path)
    model, used_key = get_whisper_model(local_model)
    lang_arg = None if source_lang == "auto" else source_lang
    # PhoWhisper is fine-tuned specifically for Vietnamese; default to 'vi' on auto
    if used_key == "phowhisper-large" and lang_arg is None:
        lang_arg = "vi"

    hw = (hotwords or DEFAULT_WHISPER_HOTWORDS).strip()[:400]
    prompt = (initial_prompt or DEFAULT_WHISPER_PROMPT).strip()[:400]
    if hw and not prompt:
        prompt = f"Thuật ngữ và tên riêng: {hw}."
    elif hw and prompt and hw not in prompt:
        prompt = f"{prompt} Thuật ngữ: {hw}."[:500]

    transcribe_kwargs: dict[str, Any] = {
        "language": lang_arg,
        "beam_size": 5,
        "condition_on_previous_text": False,
        "repetition_penalty": 1.1,
        "no_repeat_ngram_size": 3,
        "no_speech_threshold": 0.6,
        "log_prob_threshold": -1.0,
        "compression_ratio_threshold": 2.2,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500, "threshold": 0.45},
    }
    if prompt:
        transcribe_kwargs["initial_prompt"] = prompt
    if hw:
        transcribe_kwargs["hotwords"] = hw

    with _whisper_lock:
        try:
            segments, info = model.transcribe(wav_path, **transcribe_kwargs)
            original_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        except TypeError:
            # Safe fallback if a model/version rejects hotwords or repetition args
            transcribe_kwargs.pop("hotwords", None)
            segments, info = model.transcribe(wav_path, **transcribe_kwargs)
            original_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected = normalize_lang(getattr(info, "language", None) or lang_arg or source_lang)
        duration = float(getattr(info, "duration", 0.0) or 0.0)

    original_text = _strip_whisper_hallucinations(original_text)

    engine_label = f"Local Whisper ({used_key}, {WHISPER_DEVICE}/{WHISPER_COMPUTE_TYPE})"
    if hw:
        engine_label += " + Glossary"

    if not original_text:
        return {
            "detected_language": detected,
            "original_text": "",
            "vi": "",
            "en": "",
            "duration_sec": round(duration, 2),
            "engine": engine_label,
        }

    if detected == "vi":
        vi_text = original_text
        en_text = translate_text(original_text, "vi", "en")
        if not en_text and used_key == "large-v3":
            with _whisper_lock:
                tr_segments, _ = model.transcribe(
                    wav_path,
                    language="vi",
                    task="translate",
                    beam_size=5,
                    condition_on_previous_text=False,
                    vad_filter=True,
                )
                en_text = " ".join(s.text.strip() for s in tr_segments if s.text.strip()).strip()
    elif detected == "en":
        en_text = original_text
        vi_text = translate_text(original_text, "en", "vi") or original_text
    else:
        vi_text = translate_text(original_text, "auto", "vi") or original_text
        en_text = translate_text(original_text, "auto", "en") or original_text

    return {
        "detected_language": detected,
        "original_text": original_text,
        "vi": vi_text,
        "en": en_text,
        "duration_sec": round(duration, 2),
        "engine": engine_label,
    }


async def transcribe_groq(wav_path: str, source_lang: str, api_key: str) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": "whisper-large-v3-turbo",
        "response_format": "verbose_json",
    }
    if source_lang in ("vi", "en"):
        data["language"] = source_lang

    async with httpx.AsyncClient(timeout=90.0) as client:
        with open(wav_path, "rb") as f:
            files = {"file": ("audio.wav", f, "audio/wav")}
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers=headers,
                data=data,
                files=files,
            )
        if resp.status_code != 200:
            raise HTTPException(
                status_code=resp.status_code,
                detail=f"Groq Whisper API lỗi ({resp.status_code}): {resp.text[:300]}",
            )
        payload = resp.json()
        original_text = (payload.get("text") or "").strip()
        detected = normalize_lang(payload.get("language") or source_lang)
        duration = float(payload.get("duration") or 0.0)

        if not original_text:
            return {
                "detected_language": detected,
                "original_text": "",
                "vi": "",
                "en": "",
                "duration_sec": round(duration, 2),
                "engine": "Groq Whisper Large-v3-Turbo",
            }

        target_lang = "en" if detected == "vi" else "vi"
        target_name = "English" if target_lang == "en" else "Vietnamese"

        translated = ""
        used_llm = ""
        for groq_llm in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
            try:
                chat_resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={**headers, "Content-Type": "application/json"},
                    json={
                        "model": groq_llm,
                        "temperature": 0.1,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    f"Translate the user's text accurately and naturally into {target_name}. "
                                    "Output ONLY the translated text without quotes, labels, or explanations."
                                ),
                            },
                            {"role": "user", "content": original_text},
                        ],
                    },
                )
                if chat_resp.status_code == 200:
                    translated = (chat_resp.json()["choices"][0]["message"]["content"] or "").strip()
                    if translated:
                        used_llm = groq_llm
                        break
            except Exception:
                continue

        if not translated:
            translated = translate_text(
                original_text,
                detected if detected in ("vi", "en") else "auto",
                target_lang,
            )

        if detected == "vi":
            vi_text, en_text = original_text, translated
        elif detected == "en":
            en_text, vi_text = original_text, translated
        else:
            vi_text = translate_text(original_text, "auto", "vi") or original_text
            en_text = translate_text(original_text, "auto", "en") or original_text

        return {
            "detected_language": detected,
            "original_text": original_text,
            "vi": vi_text,
            "en": en_text,
            "duration_sec": round(duration, 2),
            "engine": f"Groq Whisper Large-v3-Turbo + {used_llm or 'Fallback Translator'}",
        }


async def transcribe_gemini(wav_path: str, source_lang: str, api_key: str) -> dict:
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("ascii")

    hint = ""
    if source_lang == "vi":
        hint = "The spoken audio is primarily in Vietnamese. "
    elif source_lang == "en":
        hint = "The spoken audio is primarily in English. "

    prompt = (
        f"{hint}Transcribe the provided audio accurately, then provide both the Vietnamese "
        "and English versions of what was said. Return STRICT valid JSON only with keys: "
        '{"detected_language": "vi" or "en", "original_text": "...", "vi": "...", "en": "..."}. '
        "If the audio has no speech, return empty strings for the text fields."
    )

    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    resp = None
    used_model = ""
    last_err = ""
    async with httpx.AsyncClient(timeout=90.0) as client:
        for gem_model in ("gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.1-flash-lite"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent"
            r = await client.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=body,
            )
            if r.status_code == 200:
                resp = r
                used_model = gem_model
                break
            last_err = f"({r.status_code}) {r.text[:300]}"
            if r.status_code not in (404, 400):
                break

    if resp is None:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API lỗi: {last_err}",
        )

    candidates = resp.json().get("candidates") or []
    if not candidates:
        raise HTTPException(status_code=502, detail="Gemini không trả về kết quả.")

    raw_text = candidates[0]["content"]["parts"][0]["text"].strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").lstrip("json").strip()
    parsed = json.loads(raw_text)

    return {
        "detected_language": normalize_lang(parsed.get("detected_language")),
        "original_text": (parsed.get("original_text") or "").strip(),
        "vi": (parsed.get("vi") or "").strip(),
        "en": (parsed.get("en") or "").strip(),
        "duration_sec": 0.0,
        "engine": f"Google Gemini ({used_model})",
    }


async def _call_groq_chat(api_key: str, system_prompt: str, user_text: str, json_mode: bool = False) -> tuple[str, str]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=45.0) as client:
        for model_name in ("llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
            body: dict[str, Any] = {
                "model": model_name,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            try:
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=body,
                )
                if r.status_code == 200:
                    content = (r.json()["choices"][0]["message"]["content"] or "").strip()
                    if content:
                        return content, f"Groq/{model_name}"
            except Exception:
                continue
    return "", ""


async def _call_gemini_chat(api_key: str, system_prompt: str, user_text: str, json_mode: bool = False) -> tuple[str, str]:
    gen_cfg: dict[str, Any] = {"temperature": 0.1}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_text}]}],
        "generationConfig": gen_cfg,
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        for gem_model in ("gemini-2.5-flash", "gemini-flash-latest", "gemini-3-flash-preview"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent"
            try:
                r = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=body,
                )
                if r.status_code == 200:
                    cands = r.json().get("candidates") or []
                    if cands:
                        parts = cands[0].get("content", {}).get("parts") or []
                        txt = "".join(p.get("text", "") for p in parts).strip()
                        if txt:
                            return txt, f"Gemini/{gem_model}"
            except Exception:
                continue
    return "", ""


def _parse_json_object(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        s = s[start : end + 1]
    return json.loads(s)


async def polish_bilingual_with_llm(
    raw_text: str,
    detected_lang: str,
    hotwords: str = "",
    provider: str = "auto",
    groq_key: str = "",
    gemini_key: str = "",
    format_paragraphs: bool = False,
) -> tuple[str, str, str]:
    """
    Level 3 AI Context Polish:
    Fixes ASR phonetic/spelling errors (including Vietnamese-English code-switching),
    restores punctuation & capitalization, and produces clean bilingual VI + EN text.
    Returns (vi_text, en_text, used_provider_label). Returns ("", "", "") on skip/failure.
    """
    text = (raw_text or "").strip()
    prov = (provider or "off").strip().lower()
    if not text or prov in ("off", "none", "false", "0"):
        return "", "", ""

    g_key = (groq_key or DEFAULT_GROQ_KEY).strip()
    gem_key = (gemini_key or DEFAULT_GEMINI_KEY).strip()
    hw = (hotwords or DEFAULT_WHISPER_HOTWORDS).strip()[:500]

    glossary_hint = f"\nDomain glossary / proper nouns to prefer when phonetically similar: {hw}." if hw else ""
    para_hint = (
        " Split into clean, readable paragraphs and preserve any [HH:MM] or [MM:SS] timestamps at line starts."
        if format_paragraphs
        else " Keep it concise and preserve any timestamps if present."
    )

    system_prompt = (
        "You are an expert Vietnamese-English speech transcript editor (ASR post-processor). "
        "Fix phonetic misrecognitions, Vietnamese diacritics/spelling errors, and Vietnamese-English "
        "technical code-switching errors (e.g., 'cóc thực' -> 'code thực', 'căng bản' -> 'căn bản', "
        "'Inherting' -> 'Inheritance') strictly according to context. "
        "Add proper punctuation and capitalization. NEVER invent facts or omit meaning."
        f"{para_hint}{glossary_hint} "
        "Return STRICT valid JSON only with exactly two string keys: "
        '{"vi": "<cleaned natural Vietnamese>", "en": "<accurate natural English translation>"}.'
    )
    user_payload = f"[Detected language: {detected_lang or 'vi'}]\n{text}"

    order: list[str] = []
    if prov == "groq":
        order = ["groq"]
    elif prov == "gemini":
        order = ["gemini"]
    else:
        order = ["groq", "gemini"]

    for p in order:
        raw_out, used_label = "", ""
        if p == "groq" and g_key:
            raw_out, used_label = await _call_groq_chat(g_key, system_prompt, user_payload, json_mode=True)
        elif p == "gemini" and gem_key:
            raw_out, used_label = await _call_gemini_chat(gem_key, system_prompt, user_payload, json_mode=True)
        if raw_out:
            try:
                parsed = _parse_json_object(raw_out)
                vi_clean = (parsed.get("vi") or "").strip()
                en_clean = (parsed.get("en") or "").strip()
                if vi_clean or en_clean:
                    return vi_clean, en_clean, used_label
            except Exception:
                continue
    return "", "", ""


def _split_text_for_polish(text: str, max_chars: int = 3800) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    blocks = text.split("\n\n")
    chunks: list[str] = []
    cur = ""
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if len(cur) + len(b) + 2 <= max_chars:
            cur = f"{cur}\n\n{b}" if cur else b
        else:
            if cur:
                chunks.append(cur)
            if len(b) <= max_chars:
                cur = b
            else:
                lines = b.splitlines()
                sub = ""
                for ln in lines:
                    if len(sub) + len(ln) + 1 <= max_chars:
                        sub = f"{sub}\n{ln}" if sub else ln
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = ln
                cur = sub
    if cur:
        chunks.append(cur)
    return chunks or [text]


async def process_wav_by_mode(
    wav_path: str,
    mode: str,
    source_lang: str,
    api_key: str,
    local_model: str = "",
    hotwords: str = "",
    initial_prompt: str = "",
    polish_provider: str = "off",
) -> dict:
    if mode == "groq":
        key = api_key or DEFAULT_GROQ_KEY
        if not key:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng nhập Groq API Key (hoặc chuyển sang chế độ Nội bộ VPS).",
            )
        return await transcribe_groq(wav_path, source_lang, key)
    if mode == "gemini":
        key = api_key or DEFAULT_GEMINI_KEY
        if not key:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng nhập Gemini API Key (hoặc chuyển sang chế độ Nội bộ VPS).",
            )
        return await transcribe_gemini(wav_path, source_lang, key)

    res = await asyncio.to_thread(transcribe_local, wav_path, source_lang, local_model, hotwords, initial_prompt)
    raw_orig = (res.get("original_text") or "").strip()
    if raw_orig and polish_provider not in ("", "off", "none"):
        vi_p, en_p, used_llm = await polish_bilingual_with_llm(
            raw_orig,
            res.get("detected_language", source_lang),
            hotwords=hotwords,
            provider=polish_provider,
            format_paragraphs=False,
        )
        if used_llm:
            if vi_p:
                res["vi"] = vi_p
            if en_p:
                res["en"] = en_p
            res["engine"] = f"{res.get('engine', 'Local Whisper')} + AI Polish ({used_llm})"
    return res


# ================= TEMP JOB CLEANUP =================

def _delete_job_files(job_id: str) -> None:
    job_dir = JOBS_ROOT / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)


def cleanup_stale_jobs(force_all_finished: bool = False) -> dict:
    now = time.time()
    cutoff = now - AUTO_CLEANUP_HOURS * 3600.0
    removed_jobs = 0

    with _jobs_lock:
        to_delete: list[str] = []
        for jid, job in _jobs.items():
            is_done = job["status"] in ("completed", "failed", "cancelled")
            is_stale_upload = job["status"] == "uploading" and (now - job["updated_at"] > 3600)
            if (force_all_finished and is_done) or (is_done and job["updated_at"] < cutoff) or is_stale_upload:
                to_delete.append(jid)
        for jid in to_delete:
            _jobs.pop(jid, None)
            _delete_job_files(jid)
            removed_jobs += 1

        active_ids = set(_jobs.keys())
        if JOBS_ROOT.exists():
            for child in JOBS_ROOT.iterdir():
                if child.is_dir() and child.name not in active_ids:
                    shutil.rmtree(child, ignore_errors=True)
                    removed_jobs += 1

        while get_dir_size_bytes(JOBS_ROOT) > MAX_TMP_STORAGE_MB * 1024 * 1024:
            done_jobs = [j for j in _jobs.values() if j["status"] in ("completed", "failed", "cancelled")]
            if not done_jobs:
                break
            oldest = min(done_jobs, key=lambda j: j["updated_at"])
            _jobs.pop(oldest["id"], None)
            _delete_job_files(oldest["id"])
            removed_jobs += 1

    return {
        "removed": removed_jobs,
        "used_mb": round(get_dir_size_bytes(JOBS_ROOT) / (1024 * 1024), 2),
        "max_mb": MAX_TMP_STORAGE_MB,
    }


async def _periodic_cleanup_loop():
    while True:
        await asyncio.sleep(600)
        try:
            cleanup_stale_jobs(force_all_finished=False)
            enforce_vault_quota()
        except Exception:
            pass


@app.on_event("startup")
async def on_startup():
    init_auth_db()
    if JOBS_ROOT.exists():
        for child in JOBS_ROOT.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
    enforce_vault_quota()
    asyncio.create_task(_periodic_cleanup_loop())


# ================= ASYNC LARGE-FILE WORKER =================

async def _run_job_worker(job_id: str, api_key: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job["status"] = "splitting"
        job["updated_at"] = time.time()
        raw_path = Path(job["raw_path"])
        job_dir = Path(job["job_dir"])
        mode = job["mode"]
        source_lang = job["source_lang"]
        local_model = job.get("local_model", "")
        hotwords = job.get("hotwords", "")
        initial_prompt = job.get("initial_prompt", "")
        polish_provider = job.get("polish_provider", "off")
        segment_sec = int(job["segment_sec"])
        save_to_vault = bool(job.get("save_to_vault", True))
        retranscribe_rec_id = (job.get("retranscribe_rec_id") or "").strip()
        filename = job["filename"]

    started = time.perf_counter()
    rec_id: Optional[str] = retranscribe_rec_id or None
    is_retranscribe = bool(retranscribe_rec_id)
    try:
        chunks_dir = job_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunk_paths = await asyncio.to_thread(
            split_audio_to_wav_segments, str(raw_path), chunks_dir, segment_sec
        )

        # Save a compact Opus 32kbps archive copy to VPS vault for new uploads (never overwrite/delete original audio on re-transcribe)
        if not is_retranscribe and save_to_vault:
            rec_id = f"up_{uuid.uuid4().hex[:10]}"
            rec_dir = _recording_dir(rec_id)
            rec_dir.mkdir(parents=True, exist_ok=True)
            now = time.time()
            meta = {
                "id": rec_id,
                "title": Path(filename).stem,
                "source": "upload",
                "mode": mode,
                "status": "recording",
                "duration_sec": 0.0,
                "engine": "",
                "segments": [],
                "created_at": now,
                "updated_at": now,
            }
            _save_recording_meta(rec_dir, meta)
            await asyncio.to_thread(encode_to_opus_ogg, str(raw_path), str(rec_dir / "meeting.ogg"))

        if not is_retranscribe:
            try:
                if raw_path.exists():
                    raw_path.unlink()
            except OSError:
                pass

        with _jobs_lock:
            job = _jobs.get(job_id)
            if not job or job.get("cancel_requested"):
                if job:
                    job["status"] = "cancelled"
                    job["updated_at"] = time.time()
                _delete_job_files(job_id)
                if rec_id and not is_retranscribe:
                    shutil.rmtree(_recording_dir(rec_id), ignore_errors=True)
                return
            job["status"] = "processing"
            job["total_chunks"] = len(chunk_paths)
            job["recording_id"] = rec_id or ""
            job["updated_at"] = time.time()

        for idx, chunk_path in enumerate(chunk_paths):
            with _jobs_lock:
                job = _jobs.get(job_id)
                if not job or job.get("cancel_requested"):
                    if job:
                        job["status"] = "cancelled"
                        job["updated_at"] = time.time()
                    _delete_job_files(job_id)
                    if rec_id and not is_retranscribe:
                        shutil.rmtree(_recording_dir(rec_id), ignore_errors=True)
                    return

            start_s = idx * segment_sec
            end_s = (idx + 1) * segment_sec
            label = f"[{format_timestamp(start_s)} - {format_timestamp(end_s)}]"

            try:
                res = await process_wav_by_mode(
                    str(chunk_path),
                    mode,
                    source_lang,
                    api_key,
                    local_model,
                    hotwords,
                    initial_prompt,
                    polish_provider,
                )
            finally:
                try:
                    if chunk_path.exists():
                        chunk_path.unlink()
                except OSError:
                    pass

            seg_obj = {
                "index": idx + 1,
                "label": label,
                "detected_language": res.get("detected_language", ""),
                "vi": res.get("vi", ""),
                "en": res.get("en", ""),
                "duration_sec": res.get("duration_sec", 0.0),
            }

            with _jobs_lock:
                job = _jobs.get(job_id)
                if not job:
                    return
                job["completed_chunks"] = idx + 1
                job["engine"] = res.get("engine") or job.get("engine") or mode
                job["detected_language"] = res.get("detected_language") or job.get("detected_language")
                job["segments"].append(seg_obj)
                job["elapsed_sec"] = round(time.perf_counter() - started, 2)
                job["updated_at"] = time.time()

            if rec_id and not is_retranscribe:
                rec_dir = _recording_dir(rec_id)
                with _rec_lock:
                    meta = _load_recording_meta(rec_dir)
                    if meta:
                        meta.setdefault("segments", []).append(seg_obj)
                        meta["duration_sec"] = round(
                            float(meta.get("duration_sec", 0.0)) + float(res.get("duration_sec") or 0.0), 2
                        )
                        meta["engine"] = res.get("engine") or meta.get("engine", "")
                        meta["updated_at"] = time.time()
                        _save_recording_meta(rec_dir, meta)

        _delete_job_files(job_id)
        if rec_id:
            rec_dir = _recording_dir(rec_id)
            with _jobs_lock:
                final_job = _jobs.get(job_id) or {}
                final_segs = list(final_job.get("segments") or [])
                final_engine = final_job.get("engine") or mode
            with _rec_lock:
                meta = _load_recording_meta(rec_dir)
                if meta:
                    if is_retranscribe:
                        meta["segments"] = final_segs
                        meta["mode"] = mode
                        meta["engine"] = final_engine
                        meta["duration_sec"] = round(
                            sum(float(s.get("duration_sec") or 0.0) for s in final_segs), 2
                        ) or meta.get("duration_sec", 0.0)
                    meta["status"] = "completed"
                    meta["updated_at"] = time.time()
                    _save_recording_meta(rec_dir, meta)
            if not is_retranscribe:
                enforce_vault_quota(protect_id=rec_id)

        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job["status"] = "completed"
                job["elapsed_sec"] = round(time.perf_counter() - started, 2)
                job["updated_at"] = time.time()
    except Exception as exc:
        _delete_job_files(job_id)
        if rec_id and not is_retranscribe:
            shutil.rmtree(_recording_dir(rec_id), ignore_errors=True)
        msg = exc.detail if isinstance(exc, HTTPException) else str(exc)
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job["status"] = "failed"
                job["error"] = msg
                job["elapsed_sec"] = round(time.perf_counter() - started, 2)
                job["updated_at"] = time.time()


def _serialize_job(job: dict[str, Any], include_segments: bool = True) -> dict[str, Any]:
    out = {
        "id": job["id"],
        "filename": job["filename"],
        "mode": job["mode"],
        "source_lang": job["source_lang"],
        "segment_sec": job["segment_sec"],
        "status": job["status"],
        "total_chunks": job["total_chunks"],
        "completed_chunks": job["completed_chunks"],
        "uploaded_bytes": job["uploaded_bytes"],
        "recording_id": job.get("recording_id", ""),
        "engine": job.get("engine", ""),
        "detected_language": job.get("detected_language", ""),
        "elapsed_sec": job.get("elapsed_sec", 0.0),
        "error": job.get("error", ""),
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }
    if include_segments:
        out["segments"] = job["segments"]
        out["vi"] = "\n\n".join(
            f"{s['label']} {s['vi']}".strip() for s in job["segments"] if s.get("vi")
        )
        out["en"] = "\n\n".join(
            f"{s['label']} {s['en']}".strip() for s in job["segments"] if s.get("en")
        )
    return out


# ================= ROUTES =================

@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "3.0.0"}


# ================= AUTH & SUPERADMIN APPROVAL ROUTES =================

@app.post("/api/auth/register")
async def api_register(payload: dict[str, Any] = Body(...)):
    user = register_user(
        username=str(payload.get("username", "")),
        password=str(payload.get("password", "")),
        full_name=str(payload.get("full_name", "")),
    )
    return {
        "message": "Đăng ký thành công! Tài khoản đang chờ Superadmin phê duyệt.",
        "user": user,
    }


@app.post("/api/auth/login")
async def api_login(request: Request, response: Response, payload: dict[str, Any] = Body(...)):
    user, token = authenticate_user(
        username=str(payload.get("username", "")),
        password=str(payload.get("password", "")),
    )
    is_https = (
        request.headers.get("x-forwarded-proto", "").lower() == "https"
        or request.url.scheme == "https"
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )
    return {"user": user}


@app.post("/api/auth/logout")
async def api_logout(
    response: Response,
    vb_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    revoke_session(vb_session)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
async def api_me(user: dict[str, Any] = Depends(require_user)):
    return {"user": user}


@app.post("/api/auth/change-password")
async def api_change_password(
    payload: dict[str, Any] = Body(...),
    user: dict[str, Any] = Depends(require_user),
):
    change_own_password(
        user_id=user["id"],
        old_password=str(payload.get("old_password", "")),
        new_password=str(payload.get("new_password", "")),
    )
    return {"message": "Đổi mật khẩu thành công!"}


@app.get("/api/admin/users")
async def api_admin_list_users(_: dict[str, Any] = Depends(require_superadmin)):
    users = list_users()
    pending_count = sum(1 for u in users if u["status"] == "pending")
    return {"users": users, "pending_count": pending_count}


@app.post("/api/admin/users/{user_id}/approve")
async def api_admin_approve_user(user_id: int, admin: dict[str, Any] = Depends(require_superadmin)):
    return {"user": update_user_status(user_id, "approved", admin["username"])}


@app.post("/api/admin/users/{user_id}/reject")
async def api_admin_reject_user(user_id: int, admin: dict[str, Any] = Depends(require_superadmin)):
    return {"user": update_user_status(user_id, "rejected", admin["username"])}


@app.post("/api/admin/users/{user_id}/disable")
async def api_admin_disable_user(user_id: int, admin: dict[str, Any] = Depends(require_superadmin)):
    return {"user": update_user_status(user_id, "disabled", admin["username"])}


@app.post("/api/admin/users/{user_id}/reset-password")
async def api_admin_reset_password(
    user_id: int,
    payload: dict[str, Any] = Body(...),
    _: dict[str, Any] = Depends(require_superadmin),
):
    reset_user_password(user_id, str(payload.get("new_password", "")))
    return {"message": "Đã đặt lại mật khẩu thành công."}


@app.delete("/api/admin/users/{user_id}")
async def api_admin_delete_user(user_id: int, _: dict[str, Any] = Depends(require_superadmin)):
    delete_user_by_id(user_id)
    return {"deleted": user_id}


@app.get("/api/status")
async def system_status(user: dict[str, Any] = Depends(require_user)):
    tmp_mb = round(get_dir_size_bytes(JOBS_ROOT) / (1024 * 1024), 2)
    vault_cfg = load_vault_settings()
    recs = list_all_recordings()
    vault_mb = round(sum(r["size_bytes"] for r in recs) / (1024 * 1024), 2)
    with _jobs_lock:
        active_count = sum(1 for j in _jobs.values() if j["status"] in ("uploading", "splitting", "processing"))
        total_jobs = len(_jobs)
    pending_users = sum(1 for u in list_users() if u["status"] == "pending") if user["role"] == "superadmin" else 0
    return {
        "status": "ok",
        "version": "3.0.0",
        "local_model": _whisper_loaded_key or DEFAULT_LOCAL_MODEL_KEY,
        "local_default_model": DEFAULT_LOCAL_MODEL_KEY,
        "local_device": WHISPER_DEVICE,
        "local_compute_type": WHISPER_COMPUTE_TYPE,
        "local_model_loaded": _whisper_loaded,
        "local_models": [
            {"key": k, "label": v["label"], "repo": v["repo"], "lang_hint": v["lang_hint"]}
            for k, v in LOCAL_MODEL_PRESETS.items()
        ],
        "server_has_groq_key": bool(DEFAULT_GROQ_KEY),
        "server_has_gemini_key": bool(DEFAULT_GEMINI_KEY),
        "storage_used_mb": tmp_mb,
        "storage_max_mb": MAX_TMP_STORAGE_MB,
        "vault_used_mb": vault_mb,
        "vault_max_mb": vault_cfg["max_mb"],
        "vault_count": len(recs),
        "vault_max_meetings": vault_cfg["max_meetings"],
        "auto_cleanup_hours": AUTO_CLEANUP_HOURS,
        "active_jobs": active_count,
        "total_jobs": total_jobs,
        "pending_users": pending_users,
    }


@app.get("/api/settings")
async def get_settings(_: dict[str, Any] = Depends(require_user)):
    return load_vault_settings()


@app.put("/api/settings")
async def update_settings(
    payload: dict[str, Any] = Body(...),
    _: dict[str, Any] = Depends(require_superadmin),
):
    updated = save_vault_settings(payload)
    recs = list_all_recordings()
    return {
        "settings": updated,
        "vault_used_mb": round(sum(r["size_bytes"] for r in recs) / (1024 * 1024), 2),
        "vault_count": len(recs),
    }


# ----- LIVE MEETING RECORDING SESSIONS (ZERO BROWSER RAM, SAVED CHUNK-BY-CHUNK ON VPS) -----

@app.post("/api/recordings/start")
async def start_recording_session(
    title: str = Form(""),
    mode: Literal["local", "groq", "gemini"] = Form("local"),
    _: dict[str, Any] = Depends(require_user),
):
    now = time.time()
    rec_id = f"rec_{uuid.uuid4().hex[:10]}"
    rec_dir = _recording_dir(rec_id)
    (rec_dir / "chunks").mkdir(parents=True, exist_ok=True)
    default_title = datetime.fromtimestamp(now, tz=VN_TZ).strftime("Cuộc họp %d/%m/%Y %H:%M")
    meta = {
        "id": rec_id,
        "title": title.strip() or default_title,
        "source": "live_mic",
        "mode": mode,
        "status": "recording",
        "duration_sec": 0.0,
        "engine": "",
        "segments": [],
        "created_at": now,
        "updated_at": now,
    }
    _save_recording_meta(rec_dir, meta)
    enforce_vault_quota(protect_id=rec_id)
    return {"recording_id": rec_id, "title": meta["title"]}


@app.post("/api/recordings/{rec_id}/finish")
async def finish_recording_session(rec_id: str, _: dict[str, Any] = Depends(require_user)):
    rec_dir = _recording_dir(rec_id)
    if not (rec_dir / "meta.json").exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên ghi âm.")

    merged = await asyncio.to_thread(merge_recording_chunks, rec_dir)
    if merged and merged.exists():
        shutil.rmtree(rec_dir / "chunks", ignore_errors=True)

    with _rec_lock:
        meta = _load_recording_meta(rec_dir)
        if not meta:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên ghi âm.")
        meta["status"] = "completed"
        meta["updated_at"] = time.time()
        _save_recording_meta(rec_dir, meta)
        final_meta = _load_recording_meta(rec_dir)

    evicted = enforce_vault_quota(protect_id=rec_id)
    return {"recording": final_meta, "evicted_oldest": evicted}


@app.get("/api/recordings")
async def get_recordings(_: dict[str, Any] = Depends(require_user)):
    cfg = load_vault_settings()
    recs = list_all_recordings()
    used_mb = round(sum(r["size_bytes"] for r in recs) / (1024 * 1024), 2)
    summaries = []
    for r in recs:
        summaries.append(
            {
                "id": r["id"],
                "title": r.get("title", r["id"]),
                "source": r.get("source", "live_mic"),
                "mode": r.get("mode", "local"),
                "status": r.get("status", "completed"),
                "duration_sec": r.get("duration_sec", 0.0),
                "segment_count": len(r.get("segments", [])),
                "size_mb": r["size_mb"],
                "has_audio": r["has_merged_audio"] or r["chunk_count"] > 0,
                "engine": r.get("engine", ""),
                "created_at": r.get("created_at", 0),
            }
        )
    return {
        "recordings": summaries,
        "vault_used_mb": used_mb,
        "vault_max_mb": cfg["max_mb"],
        "vault_count": len(summaries),
        "vault_max_meetings": cfg["max_meetings"],
        "settings": cfg,
    }


@app.get("/api/recordings/{rec_id}")
async def get_recording_detail(rec_id: str, _: dict[str, Any] = Depends(require_user)):
    rec_dir = _recording_dir(rec_id)
    meta = _load_recording_meta(rec_dir)
    if not meta:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi cuộc họp.")
    segs = meta.get("segments", [])
    meta["vi"] = "\n\n".join(f"{s['label']} {s['vi']}".strip() for s in segs if s.get("vi"))
    meta["en"] = "\n\n".join(f"{s['label']} {s['en']}".strip() for s in segs if s.get("en"))
    return meta


@app.get("/api/recordings/{rec_id}/audio")
async def download_recording_audio(rec_id: str, download: int = 0, _: dict[str, Any] = Depends(require_user)):
    rec_dir = _recording_dir(rec_id)
    meta = _load_recording_meta(rec_dir)
    if not meta:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi.")
    merged = rec_dir / "meeting.ogg"
    if not merged.exists():
        merged = await asyncio.to_thread(merge_recording_chunks, rec_dir)
    if not merged or not merged.exists():
        raise HTTPException(status_code=404, detail="Chưa có dữ liệu âm thanh cho cuộc họp này.")

    safe_title = "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in meta.get("title", rec_id)).strip().replace(" ", "_") or rec_id
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{safe_title}.ogg"'
    return FileResponse(str(merged), media_type="audio/ogg", headers=headers)


@app.get("/api/recordings/{rec_id}/export")
async def export_recording_markdown(rec_id: str, _: dict[str, Any] = Depends(require_user)):
    rec_dir = _recording_dir(rec_id)
    meta = _load_recording_meta(rec_dir)
    if not meta:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi.")
    segs = meta.get("segments", [])
    vi_txt = "\n\n".join(f"{s['label']} {s['vi']}".strip() for s in segs if s.get("vi"))
    en_txt = "\n\n".join(f"{s['label']} {s['en']}".strip() for s in segs if s.get("en"))
    lines = [
        f"# Biên bản cuộc họp: {meta.get('title', rec_id)}",
        f"- Thời lượng âm thanh: {format_timestamp(meta.get('duration_sec', 0))}",
        f"- Công cụ xử lý: {meta.get('engine') or meta.get('mode')}",
        "",
        "## 🇻🇳 TIẾNG VIỆT",
        vi_txt or "(Trống)",
        "",
        "## 🇬🇧 ENGLISH",
        en_txt or "(Empty)",
        "",
    ]
    safe_title = "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in meta.get("title", rec_id)).strip().replace(" ", "_") or rec_id
    return PlainTextResponse(
        "\n".join(lines),
        headers={"Content-Disposition": f'attachment; filename="{safe_title}_bilingual.md"'},
    )


@app.post("/api/recordings/{rec_id}/retranscribe")
async def retranscribe_recording(
    rec_id: str,
    payload: dict[str, Any] = Body(default={}),
    x_api_key: Optional[str] = Header(default=None),
    _: dict[str, Any] = Depends(require_user),
):
    rec_dir = _recording_dir(rec_id)
    meta = _load_recording_meta(rec_dir)
    if not meta:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi.")
    audio_path = rec_dir / "meeting.ogg"
    if not audio_path.exists():
        raise HTTPException(status_code=400, detail="Bản ghi này chưa có file audio lưu trên ổ cứng.")

    mode = str(payload.get("mode") or "local").strip().lower()
    if mode not in ("local", "groq", "gemini"):
        mode = "local"
    source_lang = str(payload.get("source_lang") or "auto").strip().lower()
    if source_lang not in ("auto", "vi", "en"):
        source_lang = "auto"
    local_model = str(payload.get("local_model") or "").strip()
    hotwords = str(payload.get("hotwords") or "").strip()
    initial_prompt = str(payload.get("initial_prompt") or "").strip()
    polish_provider = str(payload.get("polish_provider") or "off").strip().lower()
    segment_sec = max(60, min(300, int(payload.get("segment_sec") or DEFAULT_SEGMENT_SECONDS)))

    api_key = (x_api_key or "").strip()
    if mode == "groq" and not (api_key or DEFAULT_GROQ_KEY):
        raise HTTPException(status_code=400, detail="Thiếu Groq API Key.")
    if mode == "gemini" and not (api_key or DEFAULT_GEMINI_KEY):
        raise HTTPException(status_code=400, detail="Thiếu Gemini API Key.")

    cleanup_stale_jobs(force_all_finished=False)
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    job = {
        "id": job_id,
        "filename": f"{meta.get('title', rec_id)} (Dịch lại)",
        "mode": mode,
        "source_lang": source_lang,
        "local_model": local_model,
        "hotwords": hotwords,
        "initial_prompt": initial_prompt,
        "polish_provider": polish_provider,
        "segment_sec": segment_sec,
        "save_to_vault": False,
        "retranscribe_rec_id": rec_id,
        "recording_id": rec_id,
        "status": "splitting",
        "total_chunks": 0,
        "completed_chunks": 0,
        "uploaded_bytes": audio_path.stat().st_size,
        "job_dir": str(job_dir),
        "raw_path": str(audio_path),
        "segments": [],
        "engine": "",
        "detected_language": "",
        "elapsed_sec": 0.0,
        "error": "",
        "cancel_requested": False,
        "created_at": now,
        "updated_at": now,
    }
    with _jobs_lock:
        _jobs[job_id] = job

    asyncio.create_task(_run_job_worker(job_id, api_key))
    return {"job_id": job_id, "recording_id": rec_id, "status": "splitting"}


@app.delete("/api/recordings/{rec_id}")
async def delete_recording(rec_id: str, _: dict[str, Any] = Depends(require_user)):
    rec_dir = _recording_dir(rec_id)
    if not rec_dir.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi.")
    with _rec_lock:
        shutil.rmtree(rec_dir, ignore_errors=True)
    recs = list_all_recordings()
    return {
        "deleted": rec_id,
        "vault_used_mb": round(sum(r["size_bytes"] for r in recs) / (1024 * 1024), 2),
        "vault_count": len(recs),
    }


@app.delete("/api/recordings")
async def clear_all_recordings(_: dict[str, Any] = Depends(require_superadmin)):
    removed = 0
    with _rec_lock:
        for r in list_all_recordings():
            if r.get("status") != "recording":
                shutil.rmtree(RECORDINGS_ROOT / r["id"], ignore_errors=True)
                removed += 1
    recs = list_all_recordings()
    return {
        "removed": removed,
        "vault_used_mb": round(sum(r["size_bytes"] for r in recs) / (1024 * 1024), 2),
        "vault_count": len(recs),
    }


# ----- SINGLE-CHUNK TRANSCRIBE (WITH OPTIONAL PERSISTENT VPS ARCHIVE) -----

@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    mode: Literal["local", "groq", "gemini"] = Form("local"),
    source_lang: Literal["auto", "vi", "en"] = Form("auto"),
    local_model: str = Form(""),
    hotwords: str = Form(""),
    initial_prompt: str = Form(""),
    polish_provider: str = Form("off"),
    recording_id: str = Form(""),
    segment_label: str = Form(""),
    x_api_key: Optional[str] = Header(default=None),
    _: dict[str, Any] = Depends(require_user),
):
    started = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File âm thanh trống.")
    if len(raw_bytes) > MAX_SINGLE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Đoạn ghi âm vượt quá 25 MB. Hãy dùng chế độ Tải File Cuộc Họp Dài.",
        )

    suffix = Path(file.filename or "recording.webm").suffix or ".webm"
    with tempfile.TemporaryDirectory(prefix="vb_one_") as tmp_dir:
        in_path = os.path.join(tmp_dir, f"input{suffix}")
        wav_path = os.path.join(tmp_dir, "audio.wav")
        with open(in_path, "wb") as f:
            f.write(raw_bytes)

        await asyncio.to_thread(convert_to_wav_16k, in_path, wav_path)
        result = await process_wav_by_mode(
            wav_path,
            mode,
            source_lang,
            (x_api_key or "").strip(),
            local_model.strip(),
            hotwords.strip(),
            initial_prompt.strip(),
            polish_provider.strip().lower(),
        )

        if recording_id.strip():
            await asyncio.to_thread(
                append_chunk_to_recording,
                recording_id.strip(),
                wav_path,
                segment_label.strip() or "[00:00]",
                result.get("vi", ""),
                result.get("en", ""),
                float(result.get("duration_sec") or 0.0),
                result.get("engine", ""),
                result.get("detected_language", ""),
            )

    result["elapsed_sec"] = round(time.perf_counter() - started, 2)
    return JSONResponse(result)


# ----- CHUNKED LARGE FILE UPLOAD JOBS -----

@app.post("/api/polish")
async def polish_transcript_endpoint(
    payload: dict[str, Any] = Body(...),
    _: dict[str, Any] = Depends(require_user),
):
    started = time.perf_counter()
    vi_in = (payload.get("vi") or "").strip()
    en_in = (payload.get("en") or "").strip()
    hotwords = (payload.get("hotwords") or "").strip()
    provider = (payload.get("provider") or "auto").strip().lower()
    if provider in ("off", "none", ""):
        provider = "auto"

    source_text = vi_in or en_in
    if not source_text:
        raise HTTPException(status_code=400, detail="Chưa có nội dung văn bản để AI sửa chính tả.")
    if len(source_text) > 120000:
        raise HTTPException(status_code=413, detail="Văn bản vượt quá 120.000 ký tự.")
    if provider == "groq" and not DEFAULT_GROQ_KEY:
        raise HTTPException(status_code=400, detail="Server chưa cấu hình GROQ_API_KEY.")
    if provider == "gemini" and not DEFAULT_GEMINI_KEY:
        raise HTTPException(status_code=400, detail="Server chưa cấu hình GEMINI_API_KEY.")
    if not DEFAULT_GROQ_KEY and not DEFAULT_GEMINI_KEY:
        raise HTTPException(status_code=400, detail="Server chưa cấu hình GROQ_API_KEY hoặc GEMINI_API_KEY.")

    detected = "vi" if vi_in else "en"
    chunks = _split_text_for_polish(source_text, max_chars=3800)
    vi_parts: list[str] = []
    en_parts: list[str] = []
    used_label = ""

    for ch in chunks:
        v_clean, e_clean, lbl = await polish_bilingual_with_llm(
            ch,
            detected,
            hotwords=hotwords,
            provider=provider,
            format_paragraphs=True,
        )
        if not lbl:
            vi_parts.append(ch if detected == "vi" else "")
            en_parts.append(ch if detected == "en" else "")
        else:
            used_label = lbl
            vi_parts.append(v_clean or ch)
            en_parts.append(e_clean or "")

    if not used_label:
        raise HTTPException(status_code=502, detail="Không thể gọi AI LLM lúc này (Groq/Gemini đều lỗi hoặc hết quota).")

    return {
        "vi": "\n\n".join(p for p in vi_parts if p).strip(),
        "en": "\n\n".join(p for p in en_parts if p).strip(),
        "provider": used_label,
        "chunks": len(chunks),
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }


@app.post("/api/jobs/init")
async def init_job(
    filename: str = Form(...),
    mode: Literal["local", "groq", "gemini"] = Form("local"),
    source_lang: Literal["auto", "vi", "en"] = Form("auto"),
    local_model: str = Form(""),
    hotwords: str = Form(""),
    initial_prompt: str = Form(""),
    polish_provider: str = Form("off"),
    segment_sec: int = Form(DEFAULT_SEGMENT_SECONDS),
    save_to_vault: bool = Form(True),
    _: dict[str, Any] = Depends(require_user),
):
    cleanup_stale_jobs(force_all_finished=False)
    segment_sec = max(60, min(300, segment_sec))
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "meeting.webm").suffix or ".webm"
    raw_path = job_dir / f"raw{suffix}"

    now = time.time()
    job = {
        "id": job_id,
        "filename": filename or "meeting.webm",
        "mode": mode,
        "source_lang": source_lang,
        "local_model": local_model.strip(),
        "hotwords": hotwords.strip(),
        "initial_prompt": initial_prompt.strip(),
        "polish_provider": polish_provider.strip().lower(),
        "segment_sec": segment_sec,
        "save_to_vault": save_to_vault,
        "recording_id": "",
        "status": "uploading",
        "total_chunks": 0,
        "completed_chunks": 0,
        "uploaded_bytes": 0,
        "job_dir": str(job_dir),
        "raw_path": str(raw_path),
        "segments": [],
        "engine": "",
        "detected_language": "",
        "elapsed_sec": 0.0,
        "error": "",
        "cancel_requested": False,
        "created_at": now,
        "updated_at": now,
    }
    with _jobs_lock:
        _jobs[job_id] = job
    return {"job_id": job_id, "segment_sec": segment_sec}


@app.post("/api/jobs/{job_id}/part")
async def upload_job_part(
    job_id: str,
    part: UploadFile = File(...),
    part_index: int = Form(-1),
    _: dict[str, Any] = Depends(require_user),
):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job["status"] != "uploading":
            raise HTTPException(status_code=404, detail="Job không tồn tại hoặc không ở trạng thái tải lên.")
        raw_path = Path(job["raw_path"])
        job_dir = Path(job["job_dir"])
        current_size = job["uploaded_bytes"]

    data = await part.read()
    if len(data) > MAX_PART_BYTES:
        raise HTTPException(status_code=413, detail="Mỗi phần tải lên tối đa 25 MB.")

    if part_index >= 0:
        parts_dir = job_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        part_file = parts_dir / f"part_{part_index:06d}.bin"
        prev_len = part_file.stat().st_size if part_file.exists() else 0
        if current_size - prev_len + len(data) > MAX_JOB_TOTAL_BYTES:
            _delete_job_files(job_id)
            with _jobs_lock:
                _jobs.pop(job_id, None)
            raise HTTPException(status_code=413, detail="File vượt quá giới hạn 350 MB.")
        tmp_part = parts_dir / f"part_{part_index:06d}.tmp"
        with open(tmp_part, "wb") as f:
            f.write(data)
        tmp_part.replace(part_file)
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["uploaded_bytes"] = current_size - prev_len + len(data)
                _jobs[job_id]["use_parts_dir"] = True
                _jobs[job_id]["updated_at"] = time.time()
                total = _jobs[job_id]["uploaded_bytes"]
            else:
                total = current_size - prev_len + len(data)
    else:
        if current_size + len(data) > MAX_JOB_TOTAL_BYTES:
            _delete_job_files(job_id)
            with _jobs_lock:
                _jobs.pop(job_id, None)
            raise HTTPException(status_code=413, detail="File vượt quá giới hạn 350 MB.")
        with open(raw_path, "ab") as f:
            f.write(data)
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["uploaded_bytes"] += len(data)
                _jobs[job_id]["updated_at"] = time.time()
                total = _jobs[job_id]["uploaded_bytes"]
            else:
                total = current_size + len(data)

    return {"job_id": job_id, "uploaded_bytes": total}


@app.post("/api/jobs/{job_id}/start")
async def start_job(job_id: str, x_api_key: Optional[str] = Header(default=None), _: dict[str, Any] = Depends(require_user)):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        if job["status"] != "uploading":
            raise HTTPException(status_code=400, detail=f"Job đang ở trạng thái {job['status']}.")
        if job["uploaded_bytes"] <= 0:
            raise HTTPException(status_code=400, detail="Chưa có dữ liệu file nào được tải lên.")
        mode = job["mode"]
        use_parts_dir = bool(job.get("use_parts_dir"))
        job_dir = Path(job["job_dir"])
        raw_path = Path(job["raw_path"])

    api_key = (x_api_key or "").strip()
    if mode == "groq" and not (api_key or DEFAULT_GROQ_KEY):
        raise HTTPException(status_code=400, detail="Thiếu Groq API Key.")
    if mode == "gemini" and not (api_key or DEFAULT_GEMINI_KEY):
        raise HTTPException(status_code=400, detail="Thiếu Gemini API Key.")

    if use_parts_dir:
        parts_dir = job_dir / "parts"
        part_files = sorted(parts_dir.glob("part_*.bin"))
        if not part_files:
            raise HTTPException(status_code=400, detail="Không tìm thấy các phần file đã tải lên.")
        with open(raw_path, "wb") as out_f:
            for pf in part_files:
                with open(pf, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=1024 * 1024)
        shutil.rmtree(parts_dir, ignore_errors=True)

    asyncio.create_task(_run_job_worker(job_id, api_key))
    return {"job_id": job_id, "status": "splitting"}


@app.get("/api/jobs")
async def list_jobs(_: dict[str, Any] = Depends(require_user)):
    with _jobs_lock:
        items = sorted(_jobs.values(), key=lambda j: j["created_at"], reverse=True)
        return {
            "jobs": [_serialize_job(j, include_segments=False) for j in items],
            "storage_used_mb": round(get_dir_size_bytes(JOBS_ROOT) / (1024 * 1024), 2),
            "storage_max_mb": MAX_TMP_STORAGE_MB,
        }


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str, _: dict[str, Any] = Depends(require_user)):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job (có thể đã được xóa).")
        return _serialize_job(job, include_segments=True)


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, _: dict[str, Any] = Depends(require_user)):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        job["cancel_requested"] = True
        if job["status"] == "uploading":
            job["status"] = "cancelled"
            _delete_job_files(job_id)
        job["updated_at"] = time.time()
    return {"job_id": job_id, "cancel_requested": True}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, _: dict[str, Any] = Depends(require_user)):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        if job["status"] in ("splitting", "processing"):
            job["cancel_requested"] = True
        _jobs.pop(job_id, None)
    _delete_job_files(job_id)
    return {
        "deleted": job_id,
        "storage_used_mb": round(get_dir_size_bytes(JOBS_ROOT) / (1024 * 1024), 2),
    }


@app.get("/api/jobs/{job_id}/export")
async def export_job(job_id: str, _: dict[str, Any] = Depends(require_user)):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        data = _serialize_job(job, include_segments=True)

    lines = [
        f"# Biên bản cuộc họp: {data['filename']}",
        f"- Chế độ xử lý: {data['engine'] or data['mode']}",
        f"- Tiến độ: {data['completed_chunks']}/{data['total_chunks']} đoạn",
        "",
        "## 🇻🇳 TIẾNG VIỆT",
        data["vi"] or "(Trống)",
        "",
        "## 🇬🇧 ENGLISH",
        data["en"] or "(Empty)",
        "",
    ]
    safe_name = Path(data["filename"]).stem.replace(" ", "_")
    return PlainTextResponse(
        "\n".join(lines),
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_bilingual.md"'},
    )


@app.delete("/api/storage/cleanup")
async def manual_cleanup(_: dict[str, Any] = Depends(require_superadmin)):
    return cleanup_stale_jobs(force_all_finished=True)


# ================= NEURAL TEXT-TO-SPEECH (EDGE-TTS) =================
import io
import re
import edge_tts

TTS_VOICES = {
    "vi-VN-HoaiMyNeural": "Tiếng Việt — Nữ (Hoài My)",
    "vi-VN-NamMinhNeural": "Tiếng Việt — Nam (Nam Minh)",
    "en-US-AvaMultilingualNeural": "English — Female (Ava)",
    "en-US-AndrewMultilingualNeural": "English — Male (Andrew)",
    "en-US-EmmaMultilingualNeural": "English — Female (Emma)",
}
TTS_MAX_CHARS = 500_000
TTS_CHUNK_CHARS = 2_200
TTS_CONCURRENCY = 3
# Stored inside persistent RECORDINGS_ROOT with '_' prefix so meeting retention ignores it
TTS_JOBS_ROOT = RECORDINGS_ROOT / "_tts_library"
TTS_JOBS_ROOT.mkdir(parents=True, exist_ok=True)

_TTS_ID_RE = re.compile(r"^[a-f0-9]{12}$")
_TTS_RATE_RE = re.compile(r"^[+-]?\d{1,2}%$")
_TS_PREFIX_RE = re.compile(r"(?m)^\[\d{2}:\d{2}\s*-\s*\d{2}:\d{2}\]\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…;])\s+")
_tts_jobs: dict[str, dict[str, Any]] = {}
_tts_jobs_lock = threading.Lock()


def _normalize_tts_params(payload: dict[str, Any], max_chars: int = TTS_MAX_CHARS) -> tuple[str, str, str]:
    raw_text = str(payload.get("text") or "").strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Nội dung văn bản đang trống.")
    if len(raw_text) > max_chars:
        raise HTTPException(status_code=400, detail=f"Văn bản tối đa {max_chars:,} ký tự mỗi lần tạo.")

    voice = str(payload.get("voice") or "vi-VN-HoaiMyNeural").strip()
    if voice not in TTS_VOICES:
        raise HTTPException(status_code=400, detail="Giọng đọc không hợp lệ.")

    rate = str(payload.get("rate") or "+0%").strip()
    if not _TTS_RATE_RE.match(rate):
        rate = "+0%"
    if not rate.startswith(("+", "-")):
        rate = "+" + rate

    clean_text = _TS_PREFIX_RE.sub("", raw_text).strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Không có nội dung văn bản để đọc.")
    return clean_text, voice, rate


def _split_tts_chunks(text: str, max_chars: int = TTS_CHUNK_CHARS) -> list[str]:
    """Split long text cleanly along paragraph -> sentence -> word boundaries."""
    chunks: list[str] = []
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    def append_piece(piece: str) -> None:
        nonlocal buf
        piece = piece.strip()
        if not piece:
            return
        if len(piece) <= max_chars:
            candidate = f"{buf}\n{piece}" if buf else piece
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                flush()
                buf = piece
            return
        # Split oversized sentence on whitespace, then hard-slice unspaced tokens
        for word in piece.split():
            while len(word) > max_chars:
                flush()
                chunks.append(word[:max_chars])
                word = word[max_chars:]
            candidate = f"{buf} {word}" if buf else word
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                flush()
                buf = word

    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            append_piece(para)
        else:
            for sent in _SENTENCE_SPLIT_RE.split(para):
                append_piece(sent)
    flush()
    return chunks


def _cleanup_stale_tts_jobs() -> None:
    """Prune only in-memory finished/errored job trackers; saved MP3s stay permanently in _tts_library."""
    now = time.time()
    with _tts_jobs_lock:
        stale = [
            jid for jid, j in _tts_jobs.items()
            if j["status"] in ("done", "error", "canceled") and (now - j["updated_at"]) > 1800
        ]
        for jid in stale:
            _tts_jobs.pop(jid, None)


def _load_saved_tts_meta(job_id: str) -> Optional[dict[str, Any]]:
    if not _TTS_ID_RE.match(job_id):
        return None
    jdir = TTS_JOBS_ROOT / job_id
    meta_file = jdir / "meta.json"
    out_file = jdir / "output.mp3"
    if not meta_file.exists() or not out_file.exists():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["status"] = "done"
        meta["job_dir"] = str(jdir)
        meta["output_path"] = str(out_file)
        meta["size_bytes"] = out_file.stat().st_size
        return meta
    except Exception:
        return None


def _save_tts_meta(job: dict[str, Any]) -> None:
    jdir = Path(job["job_dir"])
    persist = {
        "id": job["id"],
        "owner_id": job["owner_id"],
        "owner_username": job.get("owner_username", ""),
        "voice": job["voice"],
        "voice_label": TTS_VOICES.get(job["voice"], job["voice"]),
        "rate": job["rate"],
        "char_count": job["char_count"],
        "total_chunks": job["total_chunks"],
        "completed_chunks": job["total_chunks"],
        "size_bytes": job["size_bytes"],
        "filename": job["filename"],
        "preview": job.get("preview", ""),
        "error": "",
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }
    (jdir / "meta.json").write_text(json.dumps(persist, ensure_ascii=False, indent=2), encoding="utf-8")


async def _synthesize_chunk_to_file(text: str, voice: str, rate: str, out_path: Path) -> None:
    last_exc: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            buf = io.BytesIO()
            comm = edge_tts.Communicate(text, voice=voice, rate=rate)
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.write(chunk["data"])
            data = buf.getvalue()
            if not data:
                raise RuntimeError("Empty audio response from edge-tts")
            out_path.write_bytes(data)
            return
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                await asyncio.sleep(attempt)
    raise RuntimeError(f"Lỗi tạo đoạn âm thanh sau 3 lần thử: {last_exc}")


def _merge_mp3_chunks(chunk_paths: list[Path], out_path: Path) -> None:
    if len(chunk_paths) == 1:
        shutil.move(str(chunk_paths[0]), str(out_path))
        return
    concat_file = out_path.parent / "concat.txt"
    concat_file.write_text(
        "\n".join(f"file '{p.name}'" for p in chunk_paths) + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(out_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not out_path.exists():
        # Fallback: direct MPEG frame concatenation
        with open(out_path, "wb") as dst:
            for p in chunk_paths:
                dst.write(p.read_bytes())
    for p in chunk_paths:
        p.unlink(missing_ok=True)
    concat_file.unlink(missing_ok=True)


async def _run_tts_job_worker(job_id: str, chunks: list[str], voice: str, rate: str) -> None:
    with _tts_jobs_lock:
        job = _tts_jobs.get(job_id)
        if not job:
            return
        job_dir = Path(job["job_dir"])
        out_path = Path(job["output_path"])

    sem = asyncio.Semaphore(TTS_CONCURRENCY)
    chunk_paths = [job_dir / f"chunk_{i:04d}.mp3" for i in range(len(chunks))]

    async def process_one(idx: int, text_piece: str) -> None:
        async with sem:
            with _tts_jobs_lock:
                cur = _tts_jobs.get(job_id)
                if not cur or cur["cancel_requested"]:
                    raise asyncio.CancelledError()
            await _synthesize_chunk_to_file(text_piece, voice, rate, chunk_paths[idx])
            with _tts_jobs_lock:
                cur = _tts_jobs.get(job_id)
                if cur:
                    cur["completed_chunks"] += 1
                    cur["updated_at"] = time.time()

    try:
        tasks = [asyncio.create_task(process_one(i, c)) for i, c in enumerate(chunks)]
        await asyncio.gather(*tasks)

        with _tts_jobs_lock:
            cur = _tts_jobs.get(job_id)
            if not cur or cur["cancel_requested"]:
                raise asyncio.CancelledError()
            cur["status"] = "merging"
            cur["updated_at"] = time.time()

        await asyncio.to_thread(_merge_mp3_chunks, chunk_paths, out_path)
        size_bytes = out_path.stat().st_size if out_path.exists() else 0

        with _tts_jobs_lock:
            cur = _tts_jobs.get(job_id)
            if cur:
                cur["status"] = "done"
                cur["size_bytes"] = size_bytes
                cur["updated_at"] = time.time()
                snapshot = dict(cur)
            else:
                snapshot = None
        if snapshot:
            _save_tts_meta(snapshot)
    except asyncio.CancelledError:
        shutil.rmtree(job_dir, ignore_errors=True)
        with _tts_jobs_lock:
            cur = _tts_jobs.get(job_id)
            if cur:
                cur["status"] = "canceled"
                cur["error"] = "Đã hủy theo yêu cầu."
                cur["updated_at"] = time.time()
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        with _tts_jobs_lock:
            cur = _tts_jobs.get(job_id)
            if cur:
                cur["status"] = "error"
                cur["error"] = str(exc)
                cur["updated_at"] = time.time()


def _get_tts_job_for_user(job_id: str, user: dict[str, Any]) -> dict[str, Any]:
    if not _TTS_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="Mã tác vụ giọng đọc không hợp lệ.")
    with _tts_jobs_lock:
        job = _tts_jobs.get(job_id)
        data = dict(job) if job else None
    if not data:
        data = _load_saved_tts_meta(job_id)
    if not data:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ giọng đọc.")
    if data["owner_id"] != user["id"] and user.get("role") != "superadmin":
        raise HTTPException(status_code=403, detail="Bạn không có quyền truy cập tác vụ này.")
    return data


def _serialize_tts_job(job: dict[str, Any]) -> dict[str, Any]:
    total = max(1, int(job["total_chunks"]))
    done = int(job["completed_chunks"])
    pct = 100 if job["status"] == "done" else min(99, int(round((done / total) * 100)))
    jid = job["id"]
    return {
        "job_id": jid,
        "status": job["status"],
        "voice": job["voice"],
        "voice_label": TTS_VOICES.get(job["voice"], job["voice"]),
        "rate": job["rate"],
        "char_count": job["char_count"],
        "total_chunks": job["total_chunks"],
        "completed_chunks": done,
        "percent": pct,
        "size_bytes": job["size_bytes"],
        "filename": job["filename"],
        "preview": job.get("preview", ""),
        "owner_username": job.get("owner_username", ""),
        "created_at": job.get("created_at", 0),
        "error": job.get("error", ""),
        "audio_url": f"/api/tts/jobs/{jid}/audio" if job["status"] == "done" else None,
        "download_url": f"/api/tts/jobs/{jid}/audio?download=1" if job["status"] == "done" else None,
    }


@app.get("/api/tts/voices")
async def list_tts_voices(_: dict[str, Any] = Depends(require_user)):
    return {"voices": [{"id": k, "label": v} for k, v in TTS_VOICES.items()]}


@app.get("/api/tts/library")
async def list_tts_library(user: dict[str, Any] = Depends(require_user)):
    items: list[dict[str, Any]] = []
    total_bytes = 0
    if TTS_JOBS_ROOT.exists():
        for child in TTS_JOBS_ROOT.iterdir():
            if not child.is_dir():
                continue
            meta = _load_saved_tts_meta(child.name)
            if not meta:
                continue
            if meta["owner_id"] != user["id"] and user.get("role") != "superadmin":
                continue
            total_bytes += meta["size_bytes"]
            items.append(_serialize_tts_job(meta))
    items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return {
        "items": items,
        "count": len(items),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


@app.post("/api/tts/jobs")
async def create_tts_job(payload: dict[str, Any] = Body(...), user: dict[str, Any] = Depends(require_user)):
    _cleanup_stale_tts_jobs()
    clean_text, voice, rate = _normalize_tts_params(payload, max_chars=TTS_MAX_CHARS)
    chunks = _split_tts_chunks(clean_text, max_chars=TTS_CHUNK_CHARS)
    if not chunks:
        raise HTTPException(status_code=400, detail="Không có nội dung văn bản để đọc.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = TTS_JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    lang_prefix = voice.split("-")[0]
    filename = f"voice_{lang_prefix}_{ts}.mp3"
    out_path = job_dir / "output.mp3"
    preview = " ".join(clean_text[:140].split())

    now = time.time()
    job = {
        "id": job_id,
        "owner_id": user["id"],
        "owner_username": user.get("username", ""),
        "status": "running",
        "voice": voice,
        "rate": rate,
        "char_count": len(clean_text),
        "total_chunks": len(chunks),
        "completed_chunks": 0,
        "size_bytes": 0,
        "filename": filename,
        "preview": preview,
        "job_dir": str(job_dir),
        "output_path": str(out_path),
        "error": "",
        "cancel_requested": False,
        "created_at": now,
        "updated_at": now,
    }
    with _tts_jobs_lock:
        _tts_jobs[job_id] = job

    asyncio.create_task(_run_tts_job_worker(job_id, chunks, voice, rate))
    return _serialize_tts_job(job)


@app.delete("/api/tts/jobs/{job_id}")
async def delete_tts_job(job_id: str, user: dict[str, Any] = Depends(require_user)):
    job = _get_tts_job_for_user(job_id, user)
    with _tts_jobs_lock:
        if job_id in _tts_jobs:
            _tts_jobs[job_id]["cancel_requested"] = True
            _tts_jobs.pop(job_id, None)
    shutil.rmtree(Path(job["job_dir"]), ignore_errors=True)
    return {"deleted": job_id}


@app.get("/api/tts/jobs/{job_id}")
async def get_tts_job(job_id: str, user: dict[str, Any] = Depends(require_user)):
    job = _get_tts_job_for_user(job_id, user)
    return _serialize_tts_job(job)


@app.post("/api/tts/jobs/{job_id}/cancel")
async def cancel_tts_job(job_id: str, user: dict[str, Any] = Depends(require_user)):
    _get_tts_job_for_user(job_id, user)
    with _tts_jobs_lock:
        if job_id in _tts_jobs:
            _tts_jobs[job_id]["cancel_requested"] = True
            _tts_jobs[job_id]["updated_at"] = time.time()
    return {"job_id": job_id, "cancel_requested": True}


@app.get("/api/tts/jobs/{job_id}/audio")
async def get_tts_job_audio(job_id: str, download: int = 0, user: dict[str, Any] = Depends(require_user)):
    job = _get_tts_job_for_user(job_id, user)
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail="File âm thanh chưa sẵn sàng.")
    out_path = Path(job["output_path"])
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="File âm thanh đã hết hạn hoặc bị dọn dẹp.")
    disp = "attachment" if download else "inline"
    return FileResponse(
        str(out_path),
        media_type="audio/mpeg",
        headers={"Content-Disposition": f'{disp}; filename="{job["filename"]}"'},
    )


@app.post("/api/tts")
async def synthesize_tts(payload: dict[str, Any] = Body(...), _: dict[str, Any] = Depends(require_user)):
    clean_text, voice, rate = _normalize_tts_params(payload, max_chars=20_000)

    buf = io.BytesIO()
    try:
        comm = edge_tts.Communicate(clean_text, voice=voice, rate=rate)
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                buf.write(chunk["data"])
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tạo giọng đọc AI: {exc}") from exc

    audio_bytes = buf.getvalue()
    if not audio_bytes:
        raise HTTPException(status_code=502, detail="Không tạo được dữ liệu âm thanh.")

    download = bool(payload.get("download"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    disp = "attachment" if download else "inline"
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={"Content-Disposition": f'{disp}; filename="voice_bridge_{ts}.mp3"'},
    )
