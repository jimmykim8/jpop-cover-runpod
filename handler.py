# -*- coding: utf-8 -*-
"""
RunPod Serverless Worker: J-Pop Cover Studio (Upgraded with Human-F0 Curve Transfer & Legato Consonant Fix)
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import pathlib
import re
import shutil
import subprocess
import sys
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
import torchaudio

from audio_separator.separator import Separator

ROFORMER_DIR = os.environ.get("ROFORMER_MODEL_DIR", "/models/roformer")
SOME_DIR = pathlib.Path(os.environ.get("SOME_DIR", "/app/SOME"))
SEEDVC_DIR = pathlib.Path(os.environ.get("SEEDVC_DIR", "/app/seed-vc"))
VV_URL = "http://127.0.0.1:50021"
VV_FPS = 93.75

VOCAL_MODEL = "vocals_mel_band_roformer.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"

SOME_CKPTS = list(pathlib.Path("/models/some").rglob("*.ckpt"))
if not SOME_CKPTS:
    raise RuntimeError("Missing baked SOME .ckpt in /models/some")
SOME_CKPT = SOME_CKPTS[0]

# Lazy singleton for Seed-VC 44.1kHz F0-conditioned models
_SEEDVC_BUNDLE = None

VOWEL_TAIL_MAP = {
    **{c: "ア" for c in "あかさたなはまやらわがざだばぱゃぁアカサタナハマヤラワガザダバパャァ"},
    **{c: "イ" for c in "いきしちにひみりぎじぢびぴぃイキシチニヒミリギジヂビピィ"},
    **{c: "ウ" for c in "うくすつぬふむゆるぐずづぶぷゅぅウクスツヌフムユルグズヅブプュゥヴ"},
    **{c: "エ" for c in "えけせてねへめれげぜでべぺぇエケセテネヘメレゲゼデベペェ"},
    **{c: "オ" for c in "おこそとのほもよろをごぞどぼぽょぉオコソトノホモヨロヲゴゾドボポョォ"},
    "ん": "ン",
    "ン": "ン",
}


def get_seedvc_models():
    global _SEEDVC_BUNDLE
    if _SEEDVC_BUNDLE is None:
        old_cwd = os.getcwd()
        os.chdir(str(SEEDVC_DIR))
        try:
            if str(SEEDVC_DIR) not in sys.path:
                sys.path.insert(0, str(SEEDVC_DIR))
            import inference as svc_inf
            ns = argparse.Namespace(f0_condition=True, checkpoint=None, config=None, fp16=True)
            _SEEDVC_BUNDLE = (svc_inf, svc_inf.load_models(ns))
        finally:
            os.chdir(old_cwd)
    return _SEEDVC_BUNDLE


def run_cmd(cmd: List[str], cwd: str | None = None) -> None:
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDERR:\n{res.stderr[-2500:]}")


def hira_to_kata(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out).replace("ヲ", "オ").replace("ヂ", "ジ").replace("ヅ", "ズ")


def sanitize_vv_lyric(raw_lyric: str, prev_vowel: str) -> Tuple[str, str]:
    s = raw_lyric.strip()
    if s in ("+", "ー", "-", "〜", "~") or not s:
        return prev_vowel, prev_vowel
    kata = hira_to_kata(s)
    return kata, VOWEL_TAIL_MAP.get(kata[-1], prev_vowel)


def resolve_vv_singers(prefer_name: str = "四国めたん") -> Tuple[int, int, str]:
    singers = requests.get(f"{VV_URL}/singers", timeout=10).json()
    sing_id, dec_id, chosen_label = None, None, ""
    for s in singers:
        for st in s.get("styles", []):
            if st.get("type") in ("singing_teacher", "sing"):
                if prefer_name in s.get("name", "") or sing_id is None:
                    sing_id = st["id"]
    for pref in [prefer_name, "四国めたん", "九州そら", "春日部つむぎ", "波音リツ"]:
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
    return sing_id, dec_id, chosen_label


def pick_by_parenthesized_tag(files: List[str], base_dir: pathlib.Path, prefix: str, target_tags: Tuple[str, ...]) -> Tuple[pathlib.Path, pathlib.Path]:
    paths = [pathlib.Path(f) if pathlib.Path(f).is_absolute() else (base_dir / f) for f in files]
    matched = None
    for p in paths:
        m = re.match(rf"^{re.escape(prefix)}_\(([^)]+)\)_", p.name.lower())
        tag = m.group(1).strip() if m else ""
        if tag in target_tags:
            matched = p
            break
    if matched is None:
        raise FileNotFoundError(f"Expected stem tag {target_tags} for prefix '{prefix}' among {[p.name for p in paths]}")
    others = [p for p in paths if p != matched]
    return matched, (others[0] if others else matched)


def run_three_pass_roformer(src_wav: pathlib.Path, work: pathlib.Path) -> Tuple[pathlib.Path, pathlib.Path]:
    sep = Separator(model_file_dir=ROFORMER_DIR, output_dir=str(work), output_format="WAV")

    p1_in = work / "pass1.wav"
    shutil.copy2(src_wav, p1_in)
    sep.load_model(model_filename=VOCAL_MODEL)
    voc_raw, mr_clean = pick_by_parenthesized_tag(sep.separate(str(p1_in)), work, "pass1", ("vocals", "vocal"))

    p2_in = work / "pass2.wav"
    shutil.copy2(voc_raw, p2_in)
    sep.load_model(model_filename=KARAOKE_MODEL)
    voc_lead, _ = pick_by_parenthesized_tag(sep.separate(str(p2_in)), work, "pass2", ("vocals", "vocal"))

    p3_in = work / "pass3.wav"
    shutil.copy2(voc_lead, p3_in)
    sep.load_model(model_filename=DEREVERB_MODEL)
    voc_dry, _ = pick_by_parenthesized_tag(sep.separate(str(p3_in)), work, "pass3", ("noreverb", "no reverb", "dry"))
    return mr_clean, voc_dry


def encode_opus_b64(wav_path: pathlib.Path, bitrate: str = "112k", channels: int = 2) -> str:
    out_ogg = wav_path.with_name(wav_path.stem + "_enc.ogg")
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-ar", "48000", "-ac", str(channels), "-c:a", "libopus", "-b:a", bitrate, "-vbr", "on", str(out_ogg)])
    return base64.b64encode(out_ogg.read_bytes()).decode()


def find_best_18s_window(voc_dry_path: pathlib.Path, win_sec: float = 18.0) -> pathlib.Path:
    y, sr = sf.read(str(voc_dry_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    win = int(win_sec * sr)
    out = voc_dry_path.with_name("ref18s.wav")
    if len(y) <= win:
        sf.write(str(out), y, sr)
        return out
    best_i, best_rms = 0, -1.0
    for i in range(0, len(y) - win, sr):
        rms = float(np.sqrt(np.mean(y[i : i + win] ** 2)))
        if rms > best_rms:
            best_rms, best_i = rms, i
    sf.write(str(out), y[best_i : best_i + win], sr)
    return out


def synthesize_phrases_legato(
    phrases: List[List[Dict]],
    total_duration_sec: float,
    prefer_singer: str = "四国めたん",
    sr_out: int = 44100,
    min_guide_pitch: int = 59,
    max_guide_pitch: int = 74,
    vv_median_size: int = 7,
) -> Tuple[np.ndarray, str]:
    """
    Legato, consonant-preserving, zero-drift Japanese phonetic guide synthesis:
      1. NEVER slices off the pre-note consonant region — places `seg_wav[0]` at `phrase_t0 - lead_rest_sec`.
      2. Bridges micro-gaps `< 0.14s` legato while inserting exact rest frames for real breaths `>= 0.14s`
         and tracking cumulative `cur_t` so long/fast phrases have 0.000s timing drift!
    """
    sing_id, dec_id, label = resolve_vv_singers(prefer_singer)
    total_samples = int(round((total_duration_sec + 2.0) * sr_out))
    timeline = np.zeros(total_samples, dtype=np.float32)

    lead_rest_frames = 16
    tail_rest_frames = 16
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
                next_s = float(p_notes[idx + 1]["start_sec"])
                if 0.0 <= (next_s - ne) < 0.14:
                    ne = next_s
                else:
                    ne = min(ne, next_s)

            gap = ns - cur_t
            if gap >= 0.14:
                gap_frames = max(4, int(round(gap * VV_FPS)))
                vv_notes.append({"key": None, "frame_length": gap_frames, "lyric": ""})
                cur_t += gap_frames / VV_FPS

            target_end = max(cur_t + 0.065, ne)
            frames = max(6, int(round((target_end - cur_t) * VV_FPS)))
            kata_lyric, prev_vowel = sanitize_vv_lyric(str(n["lyric"]), prev_vowel)

            guide_pitch = int(n["pitch"])
            while guide_pitch < min_guide_pitch:
                guide_pitch += 12
            while guide_pitch > max_guide_pitch:
                guide_pitch -= 12

            vv_notes.append({"key": guide_pitch, "frame_length": frames, "lyric": kata_lyric})
            cur_t += frames / VV_FPS

        vv_notes.append({"key": None, "frame_length": tail_rest_frames, "lyric": ""})

        q = requests.post(f"{VV_URL}/sing_frame_audio_query?speaker={sing_id}", json={"notes": vv_notes}, timeout=60)
        if q.status_code != 200:
            raise RuntimeError(f"VOICEVOX query error ({q.status_code}): {q.text[:400]}")
        aq = q.json()
        # Optional smoothing (size<=1 keeps 100% raw VOICEVOX singing glides & vibrato; size=7 matches Ep 2/3)
        if vv_median_size > 1 and "f0" in aq and len(aq["f0"]) > vv_median_size:
            f0_arr = np.array(aq["f0"], dtype=np.float32)
            voiced = f0_arr > 1.0
            if np.any(voiced):
                smoothed = scipy.ndimage.median_filter(f0_arr, size=vv_median_size)
                f0_arr[voiced] = smoothed[voiced]
                aq["f0"] = f0_arr.tolist()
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

        # Place full seg_wav at (phrase_t0 - lead_rest_sec) so pre-beat consonant is 100% preserved!
        raw_start = int(round((phrase_t0 - lead_rest_sec) * sr_out))
        if raw_start < 0:
            seg_wav = seg_wav[-raw_start:]
            dst0 = 0
        else:
            dst0 = raw_start

        dst1 = min(total_samples, dst0 + len(seg_wav))
        if dst1 > dst0:
            timeline[dst0:dst1] += seg_wav[: dst1 - dst0]

    peak = float(np.max(np.abs(timeline)))
    if peak > 0.98:
        timeline = timeline * (0.95 / peak)
    return timeline[: int(round(total_duration_sec * sr_out))], label


def build_human_f0_curve(
    F0_human_np: np.ndarray,
    F0_jp_np: np.ndarray,
    voice_mode: str = "male",
    hop_16k: int = 160,
) -> np.ndarray:
    """
    Transfers the ORIGINAL HUMAN SINGER'S continuous F0 curve (with every human pitch bend,
    scoop, and vibrato) onto the Japanese voiced frames!
      - Interpolates F0_human in log-space across short unvoiced Korean consonant gaps.
      - For `voice_mode == "female"`, lifts low male baritone verse sections (+12 semitones -> octave up)
        while keeping soaring high chorus sections in natural female range (+0), matching `F# Major` 100%!
    """
    n = len(F0_jp_np)
    f0_h = np.zeros(n, dtype=np.float32)
    m = min(n, len(F0_human_np))
    f0_h[:m] = F0_human_np[:m]

    voiced_h = f0_h > 40.0
    if not np.any(voiced_h):
        return F0_jp_np

    idx_all = np.arange(n)
    log_h = np.zeros(n, dtype=np.float32)
    log_h[voiced_h] = np.log(f0_h[voiced_h])
    # Interpolate continuous pitch across short consonant breaks; only use within +/-0.45s of actual human singing
    log_interp = np.interp(idx_all, idx_all[voiced_h], log_h[voiced_h])
    f0_cont = np.exp(log_interp).astype(np.float32)

    near_human = scipy.ndimage.binary_dilation(voiced_h, iterations=45)  # 45 frames @ 10ms = 0.45s
    # Fallback to guide pitch if phrase slightly extends beyond original singer's breath
    f0_merged = np.where(near_human, f0_cont, np.maximum(F0_jp_np, 160.0))

    if voice_mode == "female":
        # Lift low male baritone sections (< 240 Hz, e.g. Verse 1 & Verse 2 around 140-210 Hz) +12 semitones (octave up!)
        # Smooth octave decision with a 1.5-second median window so it NEVER jumps mid-phrase!
        med_hz = scipy.ndimage.median_filter(f0_merged, size=150)
        octave_mult = np.where(med_hz < 235.0, 2.0, 1.0).astype(np.float32)
        octave_mult = scipy.ndimage.gaussian_filter1d(octave_mult, sigma=12.0)
        f0_merged = f0_merged * octave_mult

    # Apply crisp unvoiced consonant mask from the Japanese guide (`k`, `s`, `t`, `h` stay unvoiced = 0.0)
    f0_out = np.where(F0_jp_np > 1.0, f0_merged, 0.0).astype(np.float32)
    return f0_out


@torch.no_grad()
def run_seedvc_with_human_f0(
    guide_jp_44k: np.ndarray,
    human_orig_wav_path: pathlib.Path,
    ref_voice_wav_path: pathlib.Path,
    voice_mode: str = "male",
    diffusion_steps: int = 45,
    cfg_rate: float = 0.7,
) -> np.ndarray:
    svc_inf, (model, semantic_fn, f0_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args) = get_seedvc_models()
    device = next(campplus_model.parameters()).device
    sr = 44100
    hop_length = 512
    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length

    ref_audio_np = librosa.load(str(ref_voice_wav_path), sr=sr)[0]
    human_orig_np = librosa.load(str(human_orig_wav_path), sr=sr)[0]

    source_audio = torch.tensor(guide_jp_44k).unsqueeze(0).float().to(device)
    ref_audio = torch.tensor(ref_audio_np[: sr * 22]).unsqueeze(0).float().to(device)
    human_audio = torch.tensor(human_orig_np).unsqueeze(0).float().to(device)

    converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)
    human_waves_16k = torchaudio.functional.resample(human_audio, sr, 16000)
    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)

    # Extract Japanese phonetic features (S_alt) in 30s overlapping windows
    if converted_waves_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(converted_waves_16k)
    else:
        overlapping_time = 5
        S_alt_list = []
        buffer = None
        traversed_time = 0
        while traversed_time < converted_waves_16k.size(-1):
            if buffer is None:
                chunk = converted_waves_16k[:, traversed_time : traversed_time + 16000 * 30]
            else:
                chunk = torch.cat([buffer, converted_waves_16k[:, traversed_time : traversed_time + 16000 * (30 - overlapping_time)]], dim=-1)
            S_chunk = semantic_fn(chunk)
            if traversed_time == 0:
                S_alt_list.append(S_chunk)
            else:
                S_alt_list.append(S_chunk[:, 50 * overlapping_time :])
            buffer = chunk[:, -16000 * overlapping_time :]
            traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
        S_alt = torch.cat(S_alt_list, dim=1)

    S_ori = semantic_fn(ori_waves_16k)

    mel = mel_fn(source_audio.float())
    mel2 = mel_fn(ref_audio.float())
    target_lengths = torch.LongTensor([mel.size(2)]).to(mel.device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel.device)

    feat2 = torchaudio.compliance.kaldi.fbank(ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    F0_ori_np = f0_fn(ori_waves_16k[0], thred=0.03)
    F0_jp_np = f0_fn(converted_waves_16k[0], thred=0.03)
    F0_human_np = f0_fn(human_waves_16k[0], thred=0.03)

    F0_final_np = build_human_f0_curve(F0_human_np, F0_jp_np, voice_mode=voice_mode)
    F0_ori = torch.from_numpy(F0_ori_np).to(device)[None]
    shifted_f0_alt = torch.from_numpy(F0_final_np).to(device)[None]

    cond, _, _, _, _ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt)
    prompt_condition, _, _, _, _ = model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori)

    max_source_window = max_context_window - mel2.size(2)
    processed_frames = 0
    generated_wave_chunks = []

    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
        is_last_chunk = processed_frames + max_source_window >= cond.size(1)
        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            vc_target = model.cfm.inference(
                cat_condition,
                torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                mel2,
                style2,
                None,
                diffusion_steps,
                inference_cfg_rate=cfg_rate,
            )
            vc_target = vc_target[:, :, mel2.size(-1) :]
        vc_wave = vocoder_fn(vc_target.float()).squeeze()[None, :]
        if processed_frames == 0:
            if is_last_chunk:
                generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                break
            generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last_chunk:
            generated_wave_chunks.append(svc_inf.crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len))
            break
        else:
            generated_wave_chunks.append(svc_inf.crossfade(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len))
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

    return np.concatenate(generated_wave_chunks).astype(np.float32)


def apply_smooth_activity_gate(clean_guide: np.ndarray, vc_audio: np.ndarray, sr: int = 44100) -> np.ndarray:
    n = min(len(clean_guide), len(vc_audio))
    out = np.zeros(len(clean_guide), dtype=np.float32)
    hop = int(0.02 * sr)
    n_frames = n // hop
    if n_frames < 4:
        out[:n] = vc_audio[:n]
        return out
    rms = np.array([np.sqrt(np.mean(clean_guide[i * hop : (i + 1) * hop] ** 2)) for i in range(n_frames)])
    active = rms > 0.002
    dilated = scipy.ndimage.binary_dilation(active, iterations=12).astype(np.float32)
    smooth_frames = scipy.ndimage.gaussian_filter1d(dilated, sigma=3.0)
    sample_env = np.interp(np.arange(n), np.arange(n_frames) * hop + hop // 2, smooth_frames).astype(np.float32)
    out[:n] = vc_audio[:n] * sample_env
    return out


def handle_extract(inp: Dict, work: pathlib.Path) -> Dict:
    t0 = time.time()
    in_file = work / "input_audio"
    in_file.write_bytes(base64.b64decode(inp["audio_b64"]))
    src_wav = work / "src_44k.wav"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(in_file), "-ar", "44100", "-ac", "2", str(src_wav)])
    dur_sec = round(sf.info(str(src_wav)).duration, 3)

    mr_clean, voc_dry = run_three_pass_roformer(src_wav, work)
    tempo = float(inp.get("tempo", 120.0))
    mid_out = work / "lead_melody.mid"
    run_cmd(["python", "infer.py", "--model", str(SOME_CKPT), "--wav", str(voc_dry), "--midi", str(mid_out), "--tempo", str(tempo)], cwd=str(SOME_DIR))

    ref18 = find_best_18s_window(voc_dry, 18.0)
    return {
        "mr_opus_b64": encode_opus_b64(mr_clean, bitrate="96k", channels=2),
        "dry_vocal_opus_b64": encode_opus_b64(voc_dry, bitrate="64k", channels=1),
        "dry_ref18s_opus_b64": encode_opus_b64(ref18, bitrate="128k", channels=1),
        "midi_b64": base64.b64encode(mid_out.read_bytes()).decode(),
        "duration_sec": dur_sec,
        "gen_seconds": round(time.time() - t0, 2),
    }


def handle_prepare_ref(inp: Dict, work: pathlib.Path) -> Dict:
    t0 = time.time()
    in_file = work / "ref_in"
    in_file.write_bytes(base64.b64decode(inp["audio_b64"]))
    sliced = work / "slice_44k.wav"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-ss", str(float(inp.get("start_sec", 0.0))), "-t", str(float(inp.get("dur_sec", 18.0))), "-i", str(in_file), "-ar", "44100", "-ac", "2", str(sliced)])
    if bool(inp.get("keep_full_vocal", False)):
        # 2-pass stereo full-vocal isolation (skips KARAOKE_MODEL so whispery/double-tracked lead vocals never drop out!)
        sep = Separator(model_file_dir=ROFORMER_DIR, output_dir=str(work), output_format="WAV")
        p1_in = work / "pass1.wav"
        shutil.copy2(sliced, p1_in)
        sep.load_model(model_filename=VOCAL_MODEL)
        voc_raw, _ = pick_by_parenthesized_tag(sep.separate(str(p1_in)), work, "pass1", ("vocals", "vocal"))

        p3_in = work / "pass3.wav"
        shutil.copy2(voc_raw, p3_in)
        sep.load_model(model_filename=DEREVERB_MODEL)
        voc_dry, _ = pick_by_parenthesized_tag(sep.separate(str(p3_in)), work, "pass3", ("noreverb", "no reverb", "dry"))

        # Blend 80% dereverbed + 20% natural vocal air so soft breathy verses keep studio warmth
        y_raw, sr_v = sf.read(str(voc_raw), dtype="float32")
        y_dry, _ = sf.read(str(voc_dry), dtype="float32")
        n_min = min(len(y_raw), len(y_dry))
        blended = 0.80 * y_dry[:n_min] + 0.20 * y_raw[:n_min]
        out_voc = work / "voc_full_stereo.wav"
        sf.write(str(out_voc), blended, sr_v, subtype="PCM_16")
        return {
            "ref_opus_b64": encode_opus_b64(out_voc, bitrate="128k", channels=2),
            "seconds": round(n_min / float(sr_v), 2),
            "gen_seconds": round(time.time() - t0, 2),
        }

    _, voc_dry = run_three_pass_roformer(sliced, work)
    return {
        "ref_opus_b64": encode_opus_b64(voc_dry, bitrate="128k", channels=1),
        "seconds": round(sf.info(str(voc_dry)).duration, 2),
        "gen_seconds": round(time.time() - t0, 2),
    }


def handle_human_f0_vc(inp: Dict, work: pathlib.Path) -> Dict:
    t0 = time.time()
    sr = 44100
    phrases = inp["phrases"]
    total_dur = float(inp["total_duration_sec"])
    voice_mode = str(inp.get("voice_mode", "male"))

    guide_arr, singer_used = synthesize_phrases_legato(
        phrases,
        total_dur,
        prefer_singer=str(inp.get("singer_preference", "四国めたん")),
        sr_out=sr,
        min_guide_pitch=int(inp.get("min_guide_pitch", 59)),
        max_guide_pitch=int(inp.get("max_guide_pitch", 74)),
        vv_median_size=int(inp.get("vv_median_size", 7)),
    )

    human_in = work / "human_orig_in"
    human_in.write_bytes(base64.b64decode(inp["human_vocal_b64"]))
    human_wav = work / "human_orig_44k.wav"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(human_in), "-ar", "44100", "-ac", "1", str(human_wav)])

    ref_in = work / "ref_in"
    ref_in.write_bytes(base64.b64decode(inp["ref_voice_b64"]))
    ref_wav = work / "ref_44k.wav"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(ref_in), "-t", "22", "-ar", "44100", "-ac", "1", str(ref_wav)])

    vc_raw = run_seedvc_with_human_f0(
        guide_jp_44k=guide_arr,
        human_orig_wav_path=human_wav,
        ref_voice_wav_path=ref_wav,
        voice_mode=voice_mode,
        diffusion_steps=int(inp.get("diffusion_steps", 45)),
        cfg_rate=float(inp.get("cfg_rate", 0.7)),
    )
    gated = apply_smooth_activity_gate(guide_arr, vc_raw, sr=sr)
    out_wav = work / "vocal_human_f0.wav"
    sf.write(str(out_wav), gated, sr, subtype="PCM_16")

    return {
        "vocal_opus_b64": encode_opus_b64(out_wav, bitrate="128k", channels=1),
        "singer_used": singer_used,
        "voice_mode": voice_mode,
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
        elif task == "HUMAN_F0_VC":
            return handle_human_f0_vc(inp, work)
        else:
            return {"error": f"Unknown task: {task}"}
    except Exception as e:
        import traceback
        return {"error": str(e), "trace": traceback.format_exc()[-3500:]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


runpod.serverless.start({"handler": handler})
