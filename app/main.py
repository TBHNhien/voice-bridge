import base64
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal, Optional

import httpx
from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "2"))
DEFAULT_GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
DEFAULT_GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

app = FastAPI(title="Voice Bridge — Speech to Text (VI / EN)", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_loaded = False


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


def convert_to_wav_16k(input_path: str, output_path: str) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        output_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Không đọc được định dạng âm thanh (ffmpeg error): {proc.stderr[-300:]}",
        )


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


def translate_text(text: str, source: str, target: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if source == target:
        return cleaned

    # Tier 1: MyMemory API (reliable from datacenter IPs)
    try:
        res = _translate_mymemory(cleaned, source, target)
        if res:
            return res
    except Exception:
        pass

    # Tier 2: GoogleTranslator fallback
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
            # Offline fallback using Whisper's built-in translate-to-English task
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

    async with httpx.AsyncClient(timeout=60.0) as client:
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
                translated = (
                    chat_resp.json()["choices"][0]["message"]["content"].strip()
                )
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

    async with httpx.AsyncClient(timeout=60.0) as client:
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


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "local_model": WHISPER_MODEL_NAME,
        "local_model_loaded": _whisper_loaded,
        "server_has_groq_key": bool(DEFAULT_GROQ_KEY),
        "server_has_gemini_key": bool(DEFAULT_GEMINI_KEY),
    }


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    mode: Literal["local", "groq", "gemini"] = Form("local"),
    source_lang: Literal["auto", "vi", "en"] = Form("auto"),
    x_api_key: Optional[str] = Header(default=None),
):
    started = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File âm thanh trống.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File vượt quá giới hạn 25 MB.")

    suffix = Path(file.filename or "recording.webm").suffix or ".webm"
    with tempfile.TemporaryDirectory(prefix="vb_") as tmp_dir:
        in_path = os.path.join(tmp_dir, f"input{suffix}")
        wav_path = os.path.join(tmp_dir, "audio.wav")
        with open(in_path, "wb") as f:
            f.write(raw_bytes)

        convert_to_wav_16k(in_path, wav_path)

        if mode == "groq":
            api_key = (x_api_key or "").strip() or DEFAULT_GROQ_KEY
            if not api_key:
                raise HTTPException(
                    status_code=400,
                    detail="Vui lòng nhập Groq API Key trong ô cài đặt (hoặc chuyển sang chế độ Nội bộ VPS).",
                )
            result = await transcribe_groq(wav_path, source_lang, api_key)
        elif mode == "gemini":
            api_key = (x_api_key or "").strip() or DEFAULT_GEMINI_KEY
            if not api_key:
                raise HTTPException(
                    status_code=400,
                    detail="Vui lòng nhập Gemini API Key trong ô cài đặt (hoặc chuyển sang chế độ Nội bộ VPS).",
                )
            result = await transcribe_gemini(wav_path, source_lang, api_key)
        else:
            result = transcribe_local(wav_path, source_lang)

    result["elapsed_sec"] = round(time.perf_counter() - started, 2)
    return JSONResponse(result)
