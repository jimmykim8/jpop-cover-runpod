# -*- coding: utf-8 -*-
"""
RunPod Serverless Worker: J-Pop Cover Studio (2026-11-30)

Supported tasks (`job["input"]["task"]`):
  1. "EXTRACT":
     - Input : {"task": "EXTRACT", "audio_b64": "...", "tempo": 128}
     - Action: 3-pass Mel-Band RoFormer (Vocals/MR -> Karaoke Lead -> DeReverb Dry) + SOME Vocal-to-MIDI
     - Output: {"mr_mp3_b64": ..., "dry_vocal_flac_b64": ..., "dry_ref18s_flac_b64": ..., "midi_b64": ..., "duration_sec": ...}

  2. "PREPARE_REF":
     - Input : {"task": "PREPARE_REF", "audio_b64": "...", "start_sec": 40.0, "dur_sec": 18.0}
     - Action: Slices segment & runs 3-pass Mel-Band RoFormer to extract a dry solo vocal reference for Seed-VC
     - Output: {"ref_flac_b64": ..., "seconds": ...}

  3. "SYNTH_AND_VC":
     - Input : {
         "task": "SYNTH_AND_VC",
         "phrases": [[{"start_sec": 12.2, "end_sec": 12.5, "pitch": 66, "lyric": "か"}, ...], ...],  # OR "synth_vocal_b64"
         "total_duration_sec": 205.0,
         "ref_voice_b64": "...",
         "diffusion_steps": 40,
         "cfg_rate": 0.7,
         "singer_preference": "波音リツ"
       }
     - Action: Synthesizes native Japanese singing via VOICEVOX Song API (if `phrases` given) ->
               converts timbre to realistic human singer via Seed-VC 44.1kHz F0-conditioned model ->
               applies smooth silence gating on instrumental gaps so interludes are 100% noise-free.
     - Output: {"vocal_seedvc_flac_b64": ..., "vocal_raw_vv_flac_b64": ..., "singer_used": ..., "gen_seconds": ...}
"""
from __future__ import annotations

import base64
import io
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import requests
import runpod
import scipy.ndimage
import soundfile as sf
import torch

from audio_separator.separator import Separator

ROFORMER_DIR = os.environ.get("ROFORMER_MODEL_DIR", "/models/roformer")
SOME_DIR = pathlib.Path(os.environ.get("SOME_DIR", "/app/SOME"))
SEEDVC_DIR = pathlib.Path(os.environ.get("SEEDVC_DIR", "/app/seed-vc"))
VV_URL = "http://127.0.0.1:50021"
VV_FPS = 93.75  # VOICEVOX Song standard frame rate

VOCAL_MODEL = "vocals_mel_band_roformer.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"

SOME_CKPTS = list(pathlib.Path("/models/some").rglob("*.ckpt"))
if not SOME_CKPTS:
    raise RuntimeError("Missing baked SOME .ckpt in /models/some")
SOME_CKPT = SOME_CKPTS[0]

print(f"[init] CUDA={torch.cuda.is_available()} | SOME={SOME_CKPT}", flush=True)

# Map final kana character -> pure Katakana vowel for '+' melisma slurs & 'ー' long vowels
VOWEL_TAIL_MAP = {
    **{c: "ア" for c in "あかさたなはまやらわがざだばぱゃぁアカサタナハマヤラワガザダバパャァ"},
    **{c: "イ" for c in "いきしちにひみりぎじぢびぴぃイキシチニヒミリギジヂビピィ"},
    **{c: "ウ" for c in "うくすつぬふむゆるぐずづぶぷゅぅウクスツヌフムユルグズヅブプュゥヴ"},
    **{c: "エ" for c in "えけせてねへめれげぜでべぺぇエケセテネヘメレゲゼデベペェ"},
    **{c: "オ" for c in "おこそとのほもよろをごぞどぼぽょぉオコソトノホモヨロヲゴゾドボポョォ"},
    "ん": "ン",
    "ン": "ン",
}


def hira_to_kata(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    s = "".join(out)
    # Normalize archaic/orthographic kana to OpenJTalk singing phoneme katakana
    return s.replace("ヲ", "オ").replace("ヂ", "ジ").replace("ヅ", "ズ")


def sanitize_vv_lyric(raw_lyric: str, prev_vowel: str) -> Tuple[str, str]:
    s = raw_lyric.strip()
    if s in ("+", "ー", "-", "〜", "~") or not s:
        return prev_vowel, prev_vowel
    kata = hira_to_kata(s)
    last_ch = kata[-1]
    next_vowel = VOWEL_TAIL_MAP.get(last_ch, prev_vowel)
    return kata, next_vowel


def resolve_vv_singers(prefer_name: str = "波音リツ") -> Tuple[int, int, str]:
    singers = requests.get(f"{VV_URL}/singers", timeout=10).json()
    sing_id = None
    dec_id = None
    chosen_label = ""

    # Teacher ID (typically Namine Ritsu singing_teacher = 6000)
    for s in singers:
        for st in s.get("styles", []):
            if st.get("type") in ("singing_teacher", "sing"):
                if prefer_name in s.get("name", "") or sing_id is None:
                    sing_id = st["id"]

    # Frame decode ID (prefer prefer_name, otherwise first warm female frame_decode voice)
    preferred_order = [prefer_name, "四国めたん", "九州そら", "春日部つむぎ", "冥鳴ひまり"]
    for pref in preferred_order:
        for s in singers:
            if pref in s.get("name", ""):
                for st in s.get("styles", []):
                    if st.get("type") == "frame_decode":
                        dec_id = st["id"]
                        chosen_label = f"{s.get('name')}:{st.get('name')}({dec_id})"
                        break
            if dec_id is not None:
                break
        if dec_id is not None:
            break

    if dec_id is None:
        for s in singers:
            for st in s.get("styles", []):
                if st.get("type") == "frame_decode":
                    dec_id = st["id"]
                    chosen_label = f"{s.get('name')}:{st.get('name')}({dec_id})"
                    break
            if dec_id is not None:
                break

    if sing_id is None or dec_id is None:
        raise RuntimeError(f"Could not find VOICEVOX sing/frame_decode styles in {singers}")
    return sing_id, dec_id, chosen_label


def pick_stem(files: List[str], base_dir: pathlib.Path, include_kw: str, exclude_kw: str = "") -> pathlib.Path:
    for f in files:
        p = pathlib.Path(f) if pathlib.Path(f).is_absolute() else (base_dir / f)
        low = p.name.lower()
        if include_kw in low and (not exclude_kw or exclude_kw not in low):
            return p
    raise FileNotFoundError(f"Stem '{include_kw}' not found in {files}")


def run_three_pass_roformer(src_wav: pathlib.Path, work: pathlib.Path) -> Tuple[pathlib.Path, pathlib.Path]:
    sep = Separator(model_file_dir=ROFORMER_DIR, output_dir=str(work), output_format="WAV")

    sep.load_model(model_filename=VOCAL_MODEL)
    o1 = sep.separate(str(src_wav))
    voc_raw = pick_stem(o1, work, "vocal", "instrumental")
    mr_clean = pick_stem(o1, work, "instrumental")

    sep.load_model(model_filename=KARAOKE_MODEL)
    o2 = sep.separate(str(voc_raw))
    voc_lead = pick_stem(o2, work, "vocal", "instrumental")

    sep.load_model(model_filename=DEREVERB_MODEL)
    o3 = sep.separate(str(voc_lead))
    voc_dry = pick_stem(o3, work, "noreverb") if any("noreverb" in f.lower() for f in o3) else pick_stem(o3, work, "dry")
    return mr_clean, voc_dry


def encode_flac_b64(wav_path: pathlib.Path, sr: int = 44100, mono: bool = True) -> str:
    out_flac = wav_path.with_suffix(".flac")
    ac = "1" if mono else "2"
    subprocess.check_call(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-ar", str(sr), "-ac", ac, "-sample_fmt", "s16", "-compression_level", "8", str(out_flac)]
    )
    return base64.b64encode(out_flac.read_bytes()).decode()


def encode_mp3_b64(wav_path: pathlib.Path, bitrate: str = "320k") -> str:
    out_mp3 = wav_path.with_suffix(".mp3")
    subprocess.check_call(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-b:a", bitrate, str(out_mp3)]
    )
    return base64.b64encode(out_mp3.read_bytes()).decode()


def find_best_18s_window(voc_dry_path: pathlib.Path, win_sec: float = 18.0) -> pathlib.Path:
    y, sr = sf.read(str(voc_dry_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    win = int(win_sec * sr)
    if len(y) <= win:
        out = voc_dry_path.with_name("ref18s.wav")
        sf.write(str(out), y, sr)
        return out
    hop = sr  # 1s step
    best_i, best_rms = 0, -1.0
    for i in range(0, len(y) - win, hop):
        rms = float(np.sqrt(np.mean(y[i : i + win] ** 2)))
        if rms > best_rms:
            best_rms, best_i = rms, i
    out = voc_dry_path.with_name("ref18s.wav")
    sf.write(str(out), y[best_i : best_i + win], sr)
    return out


def synthesize_phrases_voicevox(
    phrases: List[List[Dict]],
    total_duration_sec: float,
    prefer_singer: str = "波音リツ",
    sr_out: int = 44100,
) -> Tuple[np.ndarray, str]:
    sing_id, dec_id, label = resolve_vv_singers(prefer_singer)
    total_samples = int(round((total_duration_sec + 2.0) * sr_out))
    timeline = np.zeros(total_samples, dtype=np.float32)

    lead_rest_frames = 15
    tail_rest_frames = 15
    lead_rest_sec = lead_rest_frames / VV_FPS

    for p_notes in phrases:
        if not p_notes:
            continue
        p_notes = sorted(p_notes, key=lambda x: float(x["start_sec"]))
        phrase_t0 = float(p_notes[0]["start_sec"])

        vv_notes = [{"key": None, "frame_length": lead_rest_frames, "lyric": ""}]
        cur_t = phrase_t0
        prev_vowel = "ア"

        for idx, n in enumerate(p_notes):
            ns = float(n["start_sec"])
            ne = float(n["end_sec"])
            if idx + 1 < len(p_notes):
                ne = min(ne, float(p_notes[idx + 1]["start_sec"]))

            # Insert breath rest if gap > 120ms inside phrase
            gap = ns - cur_t
            if gap >= 0.12:
                gap_frames = max(4, int(round(gap * VV_FPS)))
                vv_notes.append({"key": None, "frame_length": gap_frames, "lyric": ""})
                cur_t = ns

            dur = max(0.09, ne - ns)
            frames = max(9, int(round(dur * VV_FPS)))
            kata_lyric, prev_vowel = sanitize_vv_lyric(str(n["lyric"]), prev_vowel)
            vv_notes.append({"key": int(n["pitch"]), "frame_length": frames, "lyric": kata_lyric})
            cur_t = ns + frames / VV_FPS

        vv_notes.append({"key": None, "frame_length": tail_rest_frames, "lyric": ""})

        q = requests.post(f"{VV_URL}/sing_frame_audio_query?speaker={sing_id}", json={"notes": vv_notes}, timeout=60)
        if q.status_code != 200:
            raise RuntimeError(f"VOICEVOX query error ({q.status_code}): {q.text[:400]} | notes={vv_notes[:6]}")
        aq = q.json()
        aq["outputSamplingRate"] = sr_out
        aq["outputStereo"] = False

        w = requests.post(f"{VV_URL}/frame_synthesis?speaker={dec_id}", json=aq, timeout=90)
        if w.status_code != 200:
            raise RuntimeError(f"VOICEVOX synthesis error ({w.status_code}): {w.text[:400]}")

        seg_wav, seg_sr = sf.read(io.BytesIO(w.content), dtype="float32")
        if seg_wav.ndim > 1:
            seg_wav = seg_wav.mean(axis=1)
        if seg_sr != sr_out:
            seg_wav = librosa.resample(seg_wav, orig_sr=seg_sr, target_sr=sr_out)

        # Strip the 15-frame leading rest so note onset lands at exact phrase_t0
        trim_idx = int(round(lead_rest_sec * sr_out))
        seg_trimmed = seg_wav[trim_idx:] if len(seg_wav) > trim_idx else seg_wav
        # Apply gentle 15ms fade-in/out to prevent clicks
        fade = min(int(0.015 * sr_out), len(seg_trimmed) // 4)
        if fade > 4:
            seg_trimmed[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg_trimmed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        dst0 = max(0, int(round(phrase_t0 * sr_out)))
        dst1 = min(total_samples, dst0 + len(seg_trimmed))
        if dst1 > dst0:
            timeline[dst0:dst1] += seg_trimmed[: dst1 - dst0]

    peak = float(np.max(np.abs(timeline)))
    if peak > 0.98:
        timeline = timeline * (0.95 / peak)
    return timeline[: int(round(total_duration_sec * sr_out))], label


def apply_smooth_activity_gate(clean_guide: np.ndarray, vc_audio: np.ndarray, sr: int = 44100) -> np.ndarray:
    """Silences multi-second instrumental interludes so diffusion vocoders leave 0.0 hiss during rests."""
    n = min(len(clean_guide), len(vc_audio))
    out = np.zeros(len(clean_guide), dtype=np.float32)
    hop = int(0.02 * sr)  # 20ms frames
    n_frames = n // hop
    if n_frames < 4:
        out[:n] = vc_audio[:n]
        return out
    rms = np.array([np.sqrt(np.mean(clean_guide[i * hop : (i + 1) * hop] ** 2)) for i in range(n_frames)])
    active = rms > 0.0025
    # Dilate active mask by +/- 10 frames (+/- 200ms) so breaths & natural tails stay untouched
    dilated = scipy.ndimage.binary_dilation(active, iterations=10).astype(np.float32)
    # Smooth with 6-frame (~120ms) Gaussian window for click-free transitions
    smooth_frames = scipy.ndimage.gaussian_filter1d(dilated, sigma=2.5)
    sample_env = np.interp(np.arange(n), np.arange(n_frames) * hop + hop // 2, smooth_frames).astype(np.float32)
    out[:n] = vc_audio[:n] * sample_env
    return out


def handle_extract(inp: Dict, work: pathlib.Path) -> Dict:
    t0 = time.time()
    raw_bytes = base64.b64decode(inp["audio_b64"])
    in_file = work / "input_audio"
    in_file.write_bytes(raw_bytes)

    src_wav = work / "src_44k.wav"
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(in_file), "-ar", "44100", "-ac", "2", str(src_wav)])
    info = sf.info(str(src_wav))
    dur_sec = round(info.duration, 3)

    mr_clean, voc_dry = run_three_pass_roformer(src_wav, work)

    tempo = float(inp.get("tempo", 120.0))
    mid_out = work / "lead_melody.mid"
    subprocess.check_call(
        ["python", "infer.py", "--model", str(SOME_CKPT), "--wav", str(voc_dry), "--midi", str(mid_out), "--tempo", str(tempo)],
        cwd=str(SOME_DIR),
    )

    ref18 = find_best_18s_window(voc_dry, 18.0)
    mr_bitrate = "320k" if dur_sec <= 250 else "256k"

    return {
        "mr_mp3_b64": encode_mp3_b64(mr_clean, bitrate=mr_bitrate),
        "dry_vocal_flac_b64": encode_flac_b64(voc_dry, sr=44100, mono=True),
        "dry_ref18s_flac_b64": encode_flac_b64(ref18, sr=44100, mono=True),
        "midi_b64": base64.b64encode(mid_out.read_bytes()).decode(),
        "duration_sec": dur_sec,
        "gen_seconds": round(time.time() - t0, 2),
    }


def handle_prepare_ref(inp: Dict, work: pathlib.Path) -> Dict:
    t0 = time.time()
    in_file = work / "ref_in"
    in_file.write_bytes(base64.b64decode(inp["audio_b64"]))
    start_s = float(inp.get("start_sec", 0.0))
    dur_s = float(inp.get("dur_sec", 18.0))
    sliced = work / "slice_44k.wav"
    subprocess.check_call(
        ["ffmpeg", "-y", "-v", "error", "-ss", str(start_s), "-t", str(dur_s), "-i", str(in_file), "-ar", "44100", "-ac", "2", str(sliced)]
    )
    _, voc_dry = run_three_pass_roformer(sliced, work)
    info = sf.info(str(voc_dry))
    return {
        "ref_flac_b64": encode_flac_b64(voc_dry, sr=44100, mono=True),
        "seconds": round(info.duration, 2),
        "gen_seconds": round(time.time() - t0, 2),
    }


def handle_synth_and_vc(inp: Dict, work: pathlib.Path) -> Dict:
    t0 = time.time()
    sr = 44100
    singer_used = "external_wav"

    src_voc_wav = work / "guide_jp_44k.wav"
    if inp.get("synth_vocal_b64"):
        tmp_in = work / "synth_in"
        tmp_in.write_bytes(base64.b64decode(inp["synth_vocal_b64"]))
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_in), "-ar", "44100", "-ac", "1", str(src_voc_wav)])
        guide_arr, _ = sf.read(str(src_voc_wav), dtype="float32")
    else:
        phrases = inp["phrases"]
        total_dur = float(inp["total_duration_sec"])
        prefer = str(inp.get("singer_preference", "波音リツ"))
        guide_arr, singer_used = synthesize_phrases_voicevox(phrases, total_dur, prefer_singer=prefer, sr_out=sr)
        sf.write(str(src_voc_wav), guide_arr, sr, subtype="PCM_16")

    ref_in = work / "ref_in"
    ref_in.write_bytes(base64.b64decode(inp["ref_voice_b64"]))
    ref_wav = work / "ref_20s_44k.wav"
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(ref_in), "-t", "20", "-ar", "44100", "-ac", "1", str(ref_wav)])

    steps = int(inp.get("diffusion_steps", 40))
    cfg = float(inp.get("cfg_rate", 0.7))
    st_shift = int(inp.get("semitone_shift", 0))
    vc_out_dir = work / "vc_out"
    vc_out_dir.mkdir(parents=True, exist_ok=True)

    subprocess.check_call(
        [
            "python",
            "inference.py",
            "--source",
            str(src_voc_wav),
            "--target",
            str(ref_wav),
            "--output",
            str(vc_out_dir),
            "--diffusion-steps",
            str(steps),
            "--length-adjust",
            "1.0",
            "--inference-cfg-rate",
            str(cfg),
            "--f0-condition",
            "True",
            "--auto-f0-adjust",
            "False",
            "--semi-tone-shift",
            str(st_shift),
            "--fp16",
            "True",
        ],
        cwd=str(SEEDVC_DIR),
    )

    wavs = sorted(vc_out_dir.glob("*.wav"), key=lambda f: f.stat().st_mtime, reverse=True)
    if not wavs:
        raise RuntimeError("Seed-VC produced no output WAV")

    vc_arr, vc_sr = sf.read(str(wavs[0]), dtype="float32")
    if vc_arr.ndim > 1:
        vc_arr = vc_arr.mean(axis=1)
    if vc_sr != sr:
        vc_arr = librosa.resample(vc_arr, orig_sr=vc_sr, target_sr=sr)

    gated_arr = apply_smooth_activity_gate(guide_arr, vc_arr, sr=sr)
    final_vc_wav = work / "vocal_seedvc_gated.wav"
    sf.write(str(final_vc_wav), gated_arr, sr, subtype="PCM_16")

    return {
        "vocal_seedvc_flac_b64": encode_flac_b64(final_vc_wav, sr=44100, mono=True),
        "vocal_raw_vv_flac_b64": encode_flac_b64(src_voc_wav, sr=44100, mono=True),
        "singer_used": singer_used,
        "gen_seconds": round(time.time() - t0, 2),
    }


def handler(job):
    inp = job.get("input") or {}
    task = str(inp.get("task", "EXTRACT")).upper()
    work = pathlib.Path(tempfile.mkdtemp(prefix="jpop_"))
    try:
        if task == "EXTRACT":
            return handle_extract(inp, work)
        elif task == "PREPARE_REF":
            return handle_prepare_ref(inp, work)
        elif task == "SYNTH_AND_VC":
            return handle_synth_and_vc(inp, work)
        else:
            return {"error": f"Unknown task: {task}"}
    except Exception as e:
        import traceback
        return {"error": str(e), "trace": traceback.format_exc()[-3500:]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


runpod.serverless.start({"handler": handler})
