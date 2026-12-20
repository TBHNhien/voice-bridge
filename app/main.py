import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "2"))
DEFAULT_GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
DEFAULT_GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MAX_SINGLE_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB for single-shot /api/transcribe
MAX_PART_BYTES = 25 * 1024 * 1024  # 25 MB per upload slice (safe under Cloudflare 100 MB cap)
MAX_JOB_TOTAL_BYTES = 350 * 1024 * 1024  # 350 MB total file size (~2-3+ hours audio/video)
DEFAULT_SEGMENT_SECONDS = 180  # 3-minute chunks for long files
AUTO_CLEANUP_HOURS = float(os.getenv("AUTO_CLEANUP_HOURS", "24"))
MAX_STORAGE_MB = float(os.getenv("MAX_STORAGE_MB", "1024"))

JOBS_ROOT = Path(os.getenv("JOBS_ROOT", "/tmp/vb_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Voice Bridge v2 — Long Meeting Speech to Text (VI / EN)", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_loaded = False

_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


def get_whisper_model():
    global _whisper_model, _whisper_loaded
    if _whisper_model is not None:
        return _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel

            _whisper_model = WhisperModel(
                WHISPER_MODEL_NAME,
                device="cpu",
                compute_type=WHISPER_COMPUTE_TYPE,
                cpu_threads=WHISPER_CPU_THREADS,
            )
            _whisper_loaded = True
    return _whisper_model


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

    # Tier 1: MyMemory API
    try:
        res = _translate_mymemory(cleaned, source, target)
        if res:
            return res
    except Exception:
        pass

    # Tier 2: Lingva public mirrors (useful if MyMemory daily quota is hit)
    try:
        res = _translate_lingva(cleaned, source, target)
        if res:
            return res
    except Exception:
        pass

    # Tier 3: GoogleTranslator fallback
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


def transcribe_local(wav_path: str, source_lang: str) -> dict:
    model = get_whisper_model()
    lang_arg = None if source_lang == "auto" else source_lang

    with _whisper_lock:
        segments, info = model.transcribe(
            wav_path,
            language=lang_arg,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )
        original_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected = normalize_lang(getattr(info, "language", None) or source_lang)
        duration = float(getattr(info, "duration", 0.0) or 0.0)

    if not original_text:
        return {
            "detected_language": detected,
            "original_text": "",
            "vi": "",
            "en": "",
            "duration_sec": round(duration, 2),
            "engine": f"Local Faster-Whisper ({WHISPER_MODEL_NAME}, {WHISPER_COMPUTE_TYPE})",
        }

    if detected == "vi":
        vi_text = original_text
        en_text = translate_text(original_text, "vi", "en")
        if not en_text:
            with _whisper_lock:
                tr_segments, _ = model.transcribe(
                    wav_path, language="vi", task="translate", beam_size=5, vad_filter=True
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
        "engine": f"Local Faster-Whisper ({WHISPER_MODEL_NAME}, {WHISPER_COMPUTE_TYPE})",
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
        try:
            chat_resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={**headers, "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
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
                translated = chat_resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            translated = ""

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
            "engine": "Groq Whisper Large-v3-Turbo + Llama 3.3",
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

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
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

    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(url, json=body)
    if resp.status_code != 200:
        raise HTTPException(
            status_code=resp.status_code,
            detail=f"Gemini API lỗi ({resp.status_code}): {resp.text[:300]}",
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
        "engine": "Google Gemini 2.5 Flash",
    }


async def process_wav_by_mode(wav_path: str, mode: str, source_lang: str, api_key: str) -> dict:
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
    return await asyncio.to_thread(transcribe_local, wav_path, source_lang)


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

        # Remove orphan directories on disk not tracked in memory
        active_ids = set(_jobs.keys())
        if JOBS_ROOT.exists():
            for child in JOBS_ROOT.iterdir():
                if child.is_dir() and child.name not in active_ids:
                    shutil.rmtree(child, ignore_errors=True)
                    removed_jobs += 1

        # Enforce MAX_STORAGE_MB cap by evicting oldest completed jobs
        while get_dir_size_bytes(JOBS_ROOT) > MAX_STORAGE_MB * 1024 * 1024:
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
        "max_mb": MAX_STORAGE_MB,
    }


async def _periodic_cleanup_loop():
    while True:
        await asyncio.sleep(600)
        try:
            cleanup_stale_jobs(force_all_finished=False)
        except Exception:
            pass


@app.on_event("startup")
async def on_startup():
    # Wipe leftover temp folders from prior container runs
    if JOBS_ROOT.exists():
        for child in JOBS_ROOT.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
    asyncio.create_task(_periodic_cleanup_loop())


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
        segment_sec = int(job["segment_sec"])

    started = time.perf_counter()
    try:
        chunks_dir = job_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunk_paths = await asyncio.to_thread(
            split_audio_to_wav_segments, str(raw_path), chunks_dir, segment_sec
        )

        # Immediately delete original large raw upload to free disk space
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
                return
            job["status"] = "processing"
            job["total_chunks"] = len(chunk_paths)
            job["updated_at"] = time.time()

        for idx, chunk_path in enumerate(chunk_paths):
            with _jobs_lock:
                job = _jobs.get(job_id)
                if not job or job.get("cancel_requested"):
                    if job:
                        job["status"] = "cancelled"
                        job["updated_at"] = time.time()
                    _delete_job_files(job_id)
                    return

            start_s = idx * segment_sec
            end_s = (idx + 1) * segment_sec
            label = f"[{format_timestamp(start_s)} - {format_timestamp(end_s)}]"

            try:
                res = await process_wav_by_mode(str(chunk_path), mode, source_lang, api_key)
            finally:
                # Immediately delete processed chunk wav so disk usage stays near zero
                try:
                    if chunk_path.exists():
                        chunk_path.unlink()
                except OSError:
                    pass

            with _jobs_lock:
                job = _jobs.get(job_id)
                if not job:
                    return
                job["completed_chunks"] = idx + 1
                job["engine"] = res.get("engine") or job.get("engine") or mode
                job["detected_language"] = res.get("detected_language") or job.get("detected_language")
                job["segments"].append(
                    {
                        "index": idx + 1,
                        "label": label,
                        "detected_language": res.get("detected_language", ""),
                        "vi": res.get("vi", ""),
                        "en": res.get("en", ""),
                    }
                )
                job["elapsed_sec"] = round(time.perf_counter() - started, 2)
                job["updated_at"] = time.time()

        _delete_job_files(job_id)
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job["status"] = "completed"
                job["elapsed_sec"] = round(time.perf_counter() - started, 2)
                job["updated_at"] = time.time()
    except Exception as exc:
        _delete_job_files(job_id)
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


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health():
    used_mb = round(get_dir_size_bytes(JOBS_ROOT) / (1024 * 1024), 2)
    with _jobs_lock:
        active_count = sum(1 for j in _jobs.values() if j["status"] in ("uploading", "splitting", "processing"))
        total_jobs = len(_jobs)
    return {
        "status": "ok",
        "version": "2.0.0",
        "local_model": WHISPER_MODEL_NAME,
        "local_model_loaded": _whisper_loaded,
        "server_has_groq_key": bool(DEFAULT_GROQ_KEY),
        "server_has_gemini_key": bool(DEFAULT_GEMINI_KEY),
        "storage_used_mb": used_mb,
        "storage_max_mb": MAX_STORAGE_MB,
        "auto_cleanup_hours": AUTO_CLEANUP_HOURS,
        "active_jobs": active_count,
        "total_jobs": total_jobs,
    }


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    mode: Literal["local", "groq", "gemini"] = Form("local"),
    source_lang: Literal["auto", "vi", "en"] = Form("auto"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Fast single-segment endpoint (used for short recordings and 2-min live rolling chunks)."""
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
        result = await process_wav_by_mode(wav_path, mode, source_lang, (x_api_key or "").strip())

    result["elapsed_sec"] = round(time.perf_counter() - started, 2)
    return JSONResponse(result)


@app.post("/api/jobs/init")
async def init_job(
    filename: str = Form(...),
    mode: Literal["local", "groq", "gemini"] = Form("local"),
    source_lang: Literal["auto", "vi", "en"] = Form("auto"),
    segment_sec: int = Form(DEFAULT_SEGMENT_SECONDS),
):
    """Initialize a chunked upload job for long meetings (supports up to 350 MB / 2-3+ hours)."""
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
        "segment_sec": segment_sec,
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
):
    """Append a <=25 MB binary slice of a large meeting file (bypasses Cloudflare 100 MB request cap)."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job["status"] != "uploading":
            raise HTTPException(status_code=404, detail="Job không tồn tại hoặc không ở trạng thái tải lên.")
        raw_path = Path(job["raw_path"])
        current_size = job["uploaded_bytes"]

    data = await part.read()
    if len(data) > MAX_PART_BYTES:
        raise HTTPException(status_code=413, detail="Mỗi phần tải lên tối đa 25 MB.")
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
async def start_job(
    job_id: str,
    x_api_key: Optional[str] = Header(default=None),
):
    """Start async ffmpeg splitting & chunk-by-chunk transcription."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        if job["status"] != "uploading":
            raise HTTPException(status_code=400, detail=f"Job đang ở trạng thái {job['status']}.")
        if job["uploaded_bytes"] <= 0:
            raise HTTPException(status_code=400, detail="Chưa có dữ liệu file nào được tải lên.")
        mode = job["mode"]

    api_key = (x_api_key or "").strip()
    if mode == "groq" and not (api_key or DEFAULT_GROQ_KEY):
        raise HTTPException(status_code=400, detail="Thiếu Groq API Key.")
    if mode == "gemini" and not (api_key or DEFAULT_GEMINI_KEY):
        raise HTTPException(status_code=400, detail="Thiếu Gemini API Key.")

    asyncio.create_task(_run_job_worker(job_id, api_key))
    return {"job_id": job_id, "status": "splitting"}


@app.get("/api/jobs")
async def list_jobs():
    with _jobs_lock:
        items = sorted(_jobs.values(), key=lambda j: j["created_at"], reverse=True)
        return {
            "jobs": [_serialize_job(j, include_segments=False) for j in items],
            "storage_used_mb": round(get_dir_size_bytes(JOBS_ROOT) / (1024 * 1024), 2),
            "storage_max_mb": MAX_STORAGE_MB,
        }


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job (có thể đã được xóa).")
        return _serialize_job(job, include_segments=True)


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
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
async def delete_job(job_id: str):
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
async def export_job(job_id: str):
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
async def manual_cleanup():
    """Manually wipe all finished/cancelled jobs and orphan temp files on VPS."""
    return cleanup_stale_jobs(force_all_finished=True)
