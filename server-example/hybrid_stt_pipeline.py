#!/usr/bin/env python3
"""
Patrón de referencia: Pipeline STT Híbrido de 2 Pasadas + Gate de Confirmación
==============================================================================

Diseñado para operar asistentes por voz sin errores de transcripción ni ejecuciones
accidentales, incluso en un VPS sin GPU (`faster-whisper small` CPU + Gemini árbitro).

Arquitectura de 2 pasadas complementarias:
  0. Filtro de silencio por duración y RMS (evita alucinaciones sobre audio mudo).
  1. Pasada 1 (Ancla acústica): Whisper local (`faster-whisper`) con `initial_prompt`
     de vocabulario propio y `condition_on_previous_text=False` + filtro anti-bucles.
  2. Pasada 2 (Árbitro multimodal): Gemini escucha el MISMO audio crudo usando el
     borrador de Whisper como referencia acústica para no comerse palabras rápidas
     y corregir nombres propios/técnicos según glosario y contexto reciente.
     Si la nube falla o tarda más del timeout, cae directo al borrador de Whisper.
  3. Gate fail-closed: toda acción sensible/irreversible se guarda por 120 s y exige
     confirmación explícita ("sí, confirmo") en un turno aparte de un solo uso.
"""

import base64
import io
import json
import math
import os
import re
import struct
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# 0. Filtro de silencio (duración + RMS) y detector anti-alucinación Whisper
# ---------------------------------------------------------------------------

WHISPER_HALLUCINATION_PATTERNS = [
    r"subtítulos?\s+(realizados|por|de)\s+la\s+comunidad",
    r"gracias\s+por\s+ver\s+(el\s+video|este\s+video)",
    r"suscr[íi]bete\s+al\s+canal",
    r"^[\s\.,\!\?\-…]+$",
]


def is_silence_wav(wav_bytes: bytes, min_duration_s: float = 0.35, min_rms: float = 120.0) -> bool:
    """Descarta audios vacíos, demasiado cortos o mudos antes de gastar STT."""
    if len(wav_bytes) < 44:
        return True
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            sampwidth = wf.getsampwidth()
            if frames == 0 or (frames / rate) < min_duration_s:
                return True
            raw = wf.readframes(frames)
    except wave.Error:
        return False

    if sampwidth != 2 or len(raw) < 2:
        return False

    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    return rms < min_rms


def clean_whisper_hallucinations(text: str) -> str:
    """Elimina frases alucinadas típicas de Whisper o bucles repetitivos."""
    t = (text or "").strip()
    if not t:
        return ""
    low = t.lower()
    for pat in WHISPER_HALLUCINATION_PATTERNS:
        if re.search(pat, low):
            return ""
    # Detector simple de bucle: misma frase de 3+ palabras repetida 3+ veces seguidas
    if re.search(r"(\b\w+(?:\s+\w+){2,6}\b)(?:\s+\1){2,}", low):
        return re.sub(r"(\b\w+(?:\s+\w+){2,6}\b)(?:\s+\1){2,}", r"\1", t, flags=re.IGNORECASE).strip()
    return t


# ---------------------------------------------------------------------------
# 1. Pasada 1: Ancla acústica local (faster-whisper)
# ---------------------------------------------------------------------------

def transcribe_whisper_local(
    wav_bytes: bytes,
    glossary: list[str],
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
) -> Optional[str]:
    """
    Corre `faster-whisper` localmente con VAD y glosario inicial.
    En VPS sin GPU, `small` + `int8` + `vad_filter=True` tarda ~1-3 s para audios cortos.
    """
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    initial_prompt = (
        "Transcripción en español rioplatense. "
        f"Términos frecuentes: {', '.join(glossary)}."
        if glossary
        else "Transcripción en español rioplatense."
    )
    segments, _ = model.transcribe(
        io.BytesIO(wav_bytes),
        language="es",
        beam_size=2,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
    )
    raw_text = " ".join(seg.text.strip() for seg in segments).strip()
    cleaned = clean_whisper_hallucinations(raw_text)
    return cleaned or None


# ---------------------------------------------------------------------------
# 2. Pasada 2: Árbitro multimodal con Gemini (audio crudo + ancla Whisper)
# ---------------------------------------------------------------------------

def arbitrate_with_gemini(
    wav_bytes: bytes,
    whisper_draft: Optional[str],
    glossary: list[str],
    recent_context: str = "",
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash",
    timeout_s: float = 12.0,
) -> Optional[str]:
    """
    Escucha el audio original junto con el borrador de Whisper como ancla acústica.
    No compara palabra por palabra ni pide repetir: arbitra directamente oyendo el audio.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return None

    glossary_block = (
        f"\nGlosario de nombres propios y términos del dominio (usá estas grafías exactas "
        f"SÓLO si en el audio suena fonéticamente similar; nunca inventes palabras por ruido): "
        f"{', '.join(glossary)}."
        if glossary
        else ""
    )
    context_block = (
        f"\nContexto reciente del hilo (solo para desambiguar referencias):\n{recent_context}"
        if recent_context
        else ""
    )
    anchor_block = (
        f'\nReferencia acústica previa (Whisper sobre el mismo audio): "{whisper_draft}"\n'
        "Usala para no omitir palabras rápidas y corregí errores fonéticos escuchando el audio real."
        if whisper_draft
        else ""
    )

    prompt = (
        "Transcribí con precisión este audio en español (rioplatense si aplica). "
        "Devolvé únicamente la transcripción final limpia, sin comentarios ni comillas."
        f"{glossary_block}{context_block}{anchor_block}"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "audio/wav",
                            "data": base64.b64encode(wav_bytes).decode("ascii"),
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except Exception:
        return None


def transcribe_hybrid(
    wav_bytes: bytes,
    glossary: Optional[list[str]] = None,
    recent_context: str = "",
) -> dict:
    """Pipeline completo: silencio -> Pasada 1 Whisper -> Pasada 2 Gemini árbitro."""
    if is_silence_wav(wav_bytes):
        return {"ok": True, "ignored": True, "reason": "silence", "text": ""}

    terms = glossary or []
    t0 = time.monotonic()
    whisper_draft = transcribe_whisper_local(wav_bytes, terms)
    t_whisper = round((time.monotonic() - t0) * 1000)

    t1 = time.monotonic()
    gemini_text = arbitrate_with_gemini(
        wav_bytes=wav_bytes,
        whisper_draft=whisper_draft,
        glossary=terms,
        recent_context=recent_context,
    )
    t_gemini = round((time.monotonic() - t1) * 1000)

    final_text = gemini_text or whisper_draft or ""
    return {
        "ok": bool(final_text),
        "ignored": False,
        "text": final_text,
        "whisper_draft": whisper_draft,
        "source": "hybrid_gemini" if gemini_text else ("whisper_fallback" if whisper_draft else "none"),
        "timings_ms": {"whisper": t_whisper, "gemini": t_gemini},
    }


# ---------------------------------------------------------------------------
# 3. Gate de confirmación fail-closed para acciones irreversibles (TTL 120 s)
# ---------------------------------------------------------------------------

@dataclass
class PendingAction:
    summary: str
    execute: Callable[[], str]
    created_at: float = field(default_factory=time.monotonic)
    ttl_s: float = 120.0

    def is_expired(self) -> bool:
        return (time.monotonic() - self.created_at) > self.ttl_s


class ConfirmationGate:
    """
    Bloquea acciones irreversibles (deploy, borrar datos, mandar mails/pagos)
    hasta recibir un "sí, confirmo" explícito en un turno posterior dentro de 120 s.
    """

    CONFIRM_RE = re.compile(r"^\s*(s[íi],?\s*)?confirmo\b", re.IGNORECASE)
    CANCEL_RE = re.compile(r"^\s*(cancelar|no|dejalo|fren[áa])\b", re.IGNORECASE)

    def __init__(self) -> None:
        self._pending: dict[str, PendingAction] = {}

    def handle_turn(self, session_id: str, transcript: str) -> Optional[str]:
        """Si hay una acción pendiente en la sesión, procesa confirmación/cancelación."""
        pending = self._pending.get(session_id)
        if not pending:
            return None
        if pending.is_expired():
            del self._pending[session_id]
            return "La confirmación anterior venció (pasaron 120 segundos). Pedime la acción de nuevo si querés ejecutarla."
        if self.CONFIRM_RE.search(transcript):
            del self._pending[session_id]  # un solo uso
            return pending.execute()
        if self.CANCEL_RE.search(transcript):
            del self._pending[session_id]
            return "Acción cancelada, no se ejecutó nada."
        return None

    def stage_irreversible(self, session_id: str, summary: str, execute: Callable[[], str]) -> str:
        """Guarda la acción y devuelve el pedido de confirmación en voz alta."""
        self._pending[session_id] = PendingAction(summary=summary, execute=execute)
        return f"Entendí que querés {summary}. Como no tiene vuelta atrás, decime sí confirmo en los próximos dos minutos para ejecutarlo."
