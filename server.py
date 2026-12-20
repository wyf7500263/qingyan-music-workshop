"""Qingyan Music Workshop MCP server (Streamable HTTP transport).

Renders simple piano demos - a melody line plus a chord accompaniment - into
16-bit mono WAV files, and serves the rendered files for download over HTTP.
"""

from __future__ import annotations

import math
import os
import re
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route

APP_NAME = "Qingyan Music Workshop"
SAMPLE_RATE = 44100
CHANNELS = 1
SAMPLE_WIDTH = 2
HARMONICS = 6
DEFAULT_OUTPUT_DIR = "/app/output"

OUT_DIR = Path(os.environ.get("QINGYAN_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAFE_WAV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.wav$")
NOTE_RE = re.compile(r"^([A-G])([#b]?)([0-8])$")

# Semitone offset of every note name, sharps and flats both supported.
NOTE_SEMITONES = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

TRIAD_QUALITIES = ["major", "minor", "dim", "aug"]

CHORD_INTERVALS = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10],
    "add9": [0, 4, 7, 14],
}

REST_NOTES = {"REST", "R", "-", "PAUSE", "SILENCE", ""}

mcp = FastMCP(APP_NAME)


def midi_frequency(midi: int) -> float:
    """Return the frequency in Hz of a MIDI note number (A4 = 69 = 440 Hz)."""
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def parse_note(note: Any) -> int:
    """Parse a note name in the range C0-B8 into a MIDI note number."""
    if not isinstance(note, str):
        raise ValueError("note must be a string such as 'C4', 'F#3' or 'Bb5'")
    match = NOTE_RE.match(note.strip().upper())
    if not match:
        raise ValueError("Unsupported note: {0!r}, expected C0-B8".format(note))
    octave = int(match.group(3))
    key = match.group(1) + match.group(2)
    if key not in NOTE_SEMITONES:
        raise ValueError("Unsupported note: {0!r}".format(note))
    midi = 12 * (octave + 1) + NOTE_SEMITONES[key]
    if midi &lt; 0 or midi &gt; 127:
        raise ValueError("Note out of MIDI range: {0!r}".format(note))
    return midi


def add_note(base_midi: int, semitones: int) -> int:
    """Add an interval in semitones to a MIDI note number."""
    midi = int(base_midi) + int(semitones)
    if midi &lt; 0:
        midi = 0
    elif midi &gt; 127:
        midi = 127
    return midi


def piano_tone(freq: float, duration: float, velocity: float = 0.8) -> np.ndarray:
    """Render a piano-like tone with decaying harmonics, attack and release."""
    n = int(round(SAMPLE_RATE * float(duration)))
    if n &lt;= 0:
        return np.zeros(0, dtype=np.float64)
    freq = max(float(freq), 1.0)
    velocity = min(max(float(velocity), 0.0), 1.0)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    tone = np.zeros(n, dtype=np.float64)
    for index in range(1, HARMONICS + 1):
        partial = freq * index
        if partial &gt;= SAMPLE_RATE / 2.0:
            break
        amplitude = 1.0 / (index ** 1.6)
        detune = 1.0 + 0.0004 * index
        tone = tone + amplitude * np.sin(2.0 * math.pi * partial * detune * t)
    attack = min(int(SAMPLE_RATE * 0.008), n)
    release = min(int(SAMPLE_RATE * 0.06), n)
    envelope = np.ones(n, dtype=np.float64)
    if attack &gt; 0:
        envelope[:attack] = np.linspace(0.0, 1.0, attack)
    if release &gt; 0:
        envelope[-release:] = envelope[-release:] * np.linspace(1.0, 0.0, release)
    decay = np.exp(-3.0 * t)
    return tone * envelope * decay * velocity * 0.3


def chord_notes(root_note: Any, quality: Any = "major") -> list[int]:
    """Return the MIDI notes of a chord, e.g. 'C4' played as 'maj7'."""
    root = parse_note(root_note)
    key = str(quality or "major").strip().lower()
    if key not in CHORD_INTERVALS:
        raise ValueError("Unsupported chord quality: {0!r}".format(quality))
    return [add_note(root, interval) for interval in CHORD_INTERVALS[key]]


def _coerce_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def _safe_slug(title: Any) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(title or "demo").lower()).strip("-")
    return slug[:48] or "demo"


def _beats_to_samples(beats: float, bpm: int) -> int:
    seconds = float(beats) * 60.0 / float(bpm)
    return max(0, int(round(seconds * SAMPLE_RATE)))


def _fit(chunk: np.ndarray, length: int) -> np.ndarray:
    data = np.asarray(chunk, dtype=np.float64)
    if len(data) == length:
        return data
    if len(data) &gt; length:
        return data[:length]
    return np.pad(data, (0, length - len(data)))


def _mix_into(target: np.ndarray, start: int, chunk: np.ndarray) -> None:
    if len(chunk) == 0:
        return
    end = min(start + len(chunk), len(target))
    if start &gt;= end:
        return
    target[start:end] += chunk[: end - start]


def _write_wav(path: Path, samples: np.ndarray) -> None:
    clipped = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("&lt;i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


@mcp.tool()
def render_piano_demo(
    title: str,
    bpm: int,
    melody: list[dict[str, Any]],
    chords: list[dict[str, Any]],
    bars_per_chord: int = 1,
    melody_octave_shift: int = 0,
) -> dict[str, Any]:
    """Render a piano demo of a melody with chord accompaniment into a WAV file.

    Melody entries use "note" ("REST" means silence), "beats" and an optional
    "velocity"; chord entries use "chord" (for example "C4 maj7") and "beats".
    """
    bpm_int = int(bpm)
    if bpm_int &lt; 40 or bpm_int &gt; 180:
        raise ValueError("bpm must be between 40 and 180")
    if not isinstance(melody, list) or len(melody) == 0:
        raise ValueError("melody must be a non-empty list")
    if not isinstance(chords, list) or len(chords) == 0:
        raise ValueError("chords must be a non-empty list")
    bars = int(bars_per_chord) if bars_per_chord else 1
    if bars &lt; 1:
        bars = 1
    shift = max(-3, min(3, int(melody_octave_shift or 0)))

    melody_events: list[tuple[int, np.ndarray]] = []
    melody_note_count = 0
    cursor = 0
    for item in melody:
        if not isinstance(item, dict):
            raise ValueError("each melody entry must be an object")
        beats = _coerce_float(item.get("beats", 1), 1.0)
        if beats &lt;= 0:
            beats = 1.0
        length = _beats_to_samples(beats, bpm_int)
        velocity = min(max(_coerce_float(item.get("velocity", 0.8), 0.8), 0.05), 1.0)
        note = str(item.get("note", "")).strip().upper()
        if note in REST_NOTES:
            melody_events.append((cursor, np.zeros(length, dtype=np.float64)))
        else:
            midi = add_note(parse_note(note), 12 * shift)
            tone = piano_tone(midi_frequency(midi), length / float(SAMPLE_RATE), velocity)
            melody_events.append((cursor, _fit(tone, length)))
            melody_note_count += 1
        cursor += length

    chord_events: list[tuple[int, np.ndarray]] = []
    chord_count = 0
    chord_cursor = 0
    for item in chords:
        if not isinstance(item, dict):
            raise ValueError("each chord entry must be an object")
        beats = _coerce_float(item.get("beats", bars), float(bars))
        if beats &lt;= 0:
            beats = float(bars)
        length = _beats_to_samples(beats, bpm_int)
        parts = str(item.get("chord", "")).strip().split()
        if not parts:
            chord_events.append((chord_cursor, np.zeros(length, dtype=np.float64)))
            chord_cursor += length
            continue
        quality = parts[1] if len(parts) &gt; 1 else "major"
        bed = np.zeros(length, dtype=np.float64)
        for midi in chord_notes(parts[0], quality):
            tone = piano_tone(midi_frequency(midi), length / float(SAMPLE_RATE), 0.42)
            _mix_into(bed, 0, _fit(tone, length))
        chord_events.append((chord_cursor, bed))
        chord_count += 1
        chord_cursor += length

    total_samples = max(cursor, chord_cursor)
    if total_samples &lt;= 0:
        raise ValueError("the score is too short to render")

    mixed = np.zeros(total_samples, dtype=np.float64)
    for start, chunk in melody_events:
        _mix_into(mixed, start, chunk)
    for start, chunk in chord_events:
        _mix_into(mixed, start, chunk)

    filename = "{0}-{1}.wav".format(_safe_slug(title), uuid.uuid4().hex[:12])
    path = OUT_DIR / filename
    _write_wav(path, mixed)

    base_url = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
    download_url = "{0}/downloads/{1}".format(base_url, filename) if base_url else "/downloads/{0}".format(filename)
    duration_seconds = round(float(total_samples) / float(SAMPLE_RATE), 3)

    return {
        "title": str(title or APP_NAME),
        "file": filename,
        "download_url": download_url,
        "format": "wav",
        "sample_rate": SAMPLE_RATE,
        "duration_seconds": duration_seconds,
        "bpm": bpm_int,
        "melody_note_count": melody_note_count,
        "chord_count": chord_count,
        "note": "Rendered 16-bit mono piano demo with melody and chord accompaniment.",
    }


@mcp.tool()
def get_score_format() -> dict[str, Any]:
    """Describe the score format accepted by render_piano_demo."""
    return {
        "server": APP_NAME,
        "example": {
            "title": "Twinkle Twinkle",
            "bpm": 96,
            "melody": [
                {"note": "C4", "beats": 1, "velocity": 0.9},
                {"note": "C4", "beats": 1},
                {"note": "G4", "beats": 1},
                {"note": "REST", "beats": 1},
            ],
            "chords": [
                {"chord": "C4 major", "beats": 2},
                {"chord": "G3 maj7", "beats": 2},
            ],
            "bars_per_chord": 2,
            "melody_octave_shift": 0,
        },
        "supported_chords": sorted(CHORD_INTERVALS.keys()),
        "triad_qualities": TRIAD_QUALITIES,
        "note_range": "C0-B8, sharps and flats both accepted",
        "rest": "REST (silence)",
        "velocity": "optional melody dynamics between 0 and 1, default 0.8",
        "bpm_range": [40, 180],
        "output": "16-bit mono WAV at 44100 Hz",
    }


async def download_file(request: Any) -> Any:
    """Serve a rendered WAV file created by render_piano_demo."""
 filename = str(request.path_params.get("filename", ""))
    if not SAFE_WAV_RE.match(filename):
        return JSONResponse({"error": "Invalid file name"}, status_code=400)
    path = OUT_DIR / filename
    if not path.is_file():
        return JSONResponse({"error": "File not found", "file": filename}, status_code=404)
    return FileResponse(str(path), media_type="audio/wav", filename=filename)


async def health(request: Any) -> Any:
    """Health check endpoint."""
    return PlainTextResponse("ok")


app = mcp.streamable_http_app()
app.routes.append(Route("/downloads/{filename}", download_file, methods=["GET"]))
app.routes.append(Route("/health", health, methods=["GET"]))


if __name__ == "__main__":
    import uvicorn

 port = int(os.environ.get("PORT", "8000"))
 uvicorn.run(app, host="0.0.0.0", port=port)
