# RunPod Serverless Worker: J-Pop Cover Studio (Mel-Band RoFormer x3 + SOME + VOICEVOX Song + Seed-VC 44.1kHz)
FROM voicevox/voicevox_engine:cpu-latest AS vv

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    HF_HOME=/models/hf_cache \
    HF_HUB_CACHE=/models/hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ROFORMER_MODEL_DIR=/models/roformer \
    SOME_DIR=/app/SOME \
    SEEDVC_DIR=/app/seed-vc

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ffmpeg rubberband-cli libsndfile1 flac git curl unzip gosu ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy self-contained VOICEVOX Engine (includes Japanese singing teacher & frame_decode voices)
COPY --from=vv /opt/voicevox_engine /opt/voicevox_engine

# Install Python audio/ML packages in ~15s via uv while preserving CUDA 12.4 torch==2.6.0
RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache \
        torchaudio==2.6.0 \
        runpod requests numpy==1.26.4 scipy==1.13.1 soundfile==0.12.1 librosa==0.10.2 \
        "huggingface-hub>=0.28.1" transformers==4.46.3 accelerate \
        audio-separator==0.30.2 onnxruntime \
        mido click praat-parselmouth==0.4.3 tqdm h5py matplotlib \
        munch==4.0.0 einops==0.8.0 pydub==0.25.1 pyyaml python-dotenv && \
    uv pip install --system --no-cache --no-deps descript-audio-codec==1.0.0 && \
    python - <<'PY'
import pathlib, site
for sp in site.getsitepackages():
    dac_init = pathlib.Path(sp) / "dac" / "__init__.py"
    if dac_init.exists():
        dac_init.write_text("__version__ = '1.0.0'\nfrom . import nn\n", encoding="utf-8")
    nn_init = pathlib.Path(sp) / "dac" / "nn" / "__init__.py"
    if nn_init.exists():
        nn_init.write_text("from . import layers, quantize\n", encoding="utf-8")
from dac.nn.quantize import VectorQuantize
import torch
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda, "DAC VectorQuantize OK")
assert torch.version.cuda is not None
PY

# 1. Clone OpenVPI SOME, strip training-only lightning imports, bake checkpoint & smoke-test MIDI extraction
RUN git clone --depth 1 https://github.com/openvpi/SOME.git /app/SOME && \
    python - <<'PY'
import json, math, pathlib, subprocess, urllib.request, wave, struct, zipfile

# Strip unused training-only lightning imports from SOME utils
u_init = pathlib.Path("/app/SOME/utils/__init__.py")
u_init.write_text(u_init.read_text(encoding="utf-8").replace("from utils.training_utils import get_latest_checkpoint_path", ""), encoding="utf-8")
c_util = pathlib.Path("/app/SOME/utils/config_utils.py")
c_txt = "\n".join(l for l in c_util.read_text(encoding="utf-8").splitlines() if "lightning" not in l)
c_util.write_text(c_txt + "\n", encoding="utf-8")

wdir = pathlib.Path("/models/some")
wdir.mkdir(parents=True, exist_ok=True)
req = urllib.request.Request("https://api.github.com/repos/openvpi/SOME/releases", headers={"User-Agent": "jpop-cover-runpod"})
releases = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
dl_url, name = None, None
for rel in releases:
    for a in rel.get("assets", []):
        if a["name"].endswith(".zip"):
            dl_url, name = a["browser_download_url"], a["name"]
            break
    if dl_url:
        break
assert dl_url, "No SOME zip release found"
zpath = wdir / name
urllib.request.urlretrieve(dl_url, zpath)
with zipfile.ZipFile(zpath, "r") as zf:
    zf.extractall(wdir)
zpath.unlink()
ckpts = list(wdir.rglob("*.ckpt"))
print("Baked SOME checkpoint:", ckpts)
assert len(ckpts) >= 1

# Smoke-test SOME infer.py on CPU with a 2s 440Hz test wave
test_wav = pathlib.Path("/tmp/some_smoke.wav")
test_mid = pathlib.Path("/tmp/some_smoke.mid")
sr = 44100
with wave.open(str(test_wav), "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
    wf.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr))) for i in range(sr * 2)))
subprocess.check_call(["python", "infer.py", "--model", str(ckpts[0]), "--wav", str(test_wav), "--midi", str(test_mid), "--tempo", "120"], cwd="/app/SOME")
assert test_mid.exists() and test_mid.stat().st_size > 10
test_wav.unlink(); test_mid.unlink()
print("SOME smoke test passed!")
PY

# 2. Bake 3 Studio Mel-Band RoFormer checkpoints (with 5x retry against GitHub CDN 504s)
RUN python - <<'PY'
import os, time
from audio_separator.separator import Separator
os.makedirs("/models/roformer", exist_ok=True)
sep = Separator(model_file_dir="/models/roformer")
for m in [
    "vocals_mel_band_roformer.ckpt",
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
]:
    for attempt in range(1, 6):
        try:
            print(f"Downloading RoFormer ({attempt}/5):", m, flush=True)
            sep.download_model_files(m)
            break
        except Exception as e:
            if attempt == 5:
                raise
            print("Retry after transient download error:", e, flush=True)
            time.sleep(5 * attempt)
print("Baked RoFormer files:", os.listdir("/models/roformer"))
PY

# 3. Clone Plachtaa/seed-vc, patch HF_HUB_CACHE, and bake 44.1kHz Singing VC weights
RUN git clone --depth 1 https://github.com/Plachtaa/seed-vc.git /app/seed-vc && \
    python - <<'PY'
import pathlib
inf_py = pathlib.Path("/app/seed-vc/inference.py")
txt = inf_py.read_text(encoding="utf-8")
txt = txt.replace("os.environ['HF_HUB_CACHE'] = './checkpoints/hf_cache'", "os.environ.setdefault('HF_HUB_CACHE', '/models/hf_cache')")
inf_py.write_text(txt, encoding="utf-8")
PY

RUN cd /app/seed-vc && python - <<'PY'
import os, sys, yaml
os.environ["HF_HUB_CACHE"] = "/models/hf_cache"
os.environ["HF_HOME"] = "/models/hf_cache"
sys.path.insert(0, "/app/seed-vc")
from hf_utils import load_custom_model_from_hf
from transformers import AutoFeatureExtractor, WhisperModel
from modules.bigvgan import bigvgan

dit_ckpt, dit_cfg = load_custom_model_from_hf(
    "Plachta/Seed-VC",
    "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
    "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
)
load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", None)

cfg = yaml.safe_load(open(dit_cfg, "r"))
w_name = cfg["model_params"]["speech_tokenizer"]["name"]
WhisperModel.from_pretrained(w_name)
AutoFeatureExtractor.from_pretrained(w_name)
bv_name = cfg["model_params"]["vocoder"]["name"]
bigvgan.BigVGAN.from_pretrained(bv_name, use_cuda_kernel=False)

# Smoke-test full Seed-VC module import & model construction
import argparse, inference
args = argparse.Namespace(f0_condition=True, checkpoint=None, config=None, fp16=False)
inference.load_models(args)
print("Baked & smoke-tested all Seed-VC 44.1kHz Singing weights into /models/hf_cache")
PY

# 4. Build-time smoke test of VOICEVOX Song Engine (/singers + /sing_frame_audio_query + /frame_synthesis)
RUN python - <<'PY'
import subprocess, time, requests

proc = subprocess.Popen(["/opt/voicevox_engine/run", "--host", "127.0.0.1", "--port", "50021"])
try:
    singers = None
    for _ in range(45):
        try:
            r = requests.get("http://127.0.0.1:50021/singers", timeout=2)
            if r.status_code == 200:
                singers = r.json()
                break
        except Exception:
            pass
        time.sleep(1)
    assert singers, "VOICEVOX /singers did not come up in 45s"
    print("VOICEVOX Singers count:", len(singers))
    sing_id, dec_id = None, None
    for s in singers:
        for st in s.get("styles", []):
            if st.get("type") in ("sing", "singing_teacher") and sing_id is None:
                sing_id = st["id"]
            if st.get("type") == "frame_decode" and dec_id is None:
                dec_id = st["id"]
    print("Selected smoke-test sing_id:", sing_id, "dec_id:", dec_id)
    assert sing_id is not None and dec_id is not None
    notes = {
        "notes": [
            {"key": None, "frame_length": 15, "lyric": ""},
            {"key": 66, "frame_length": 30, "lyric": "ラ"},
            {"key": None, "frame_length": 15, "lyric": ""},
        ]
    }
    q = requests.post(f"http://127.0.0.1:50021/sing_frame_audio_query?speaker={sing_id}", json=notes, timeout=30)
    assert q.status_code == 200, q.text
    w = requests.post(f"http://127.0.0.1:50021/frame_synthesis?speaker={dec_id}", json=q.json(), timeout=30)
    assert w.status_code == 200 and len(w.content) > 1000
    print("VOICEVOX Song synthesis verified! WAV bytes:", len(w.content))
finally:
    proc.terminate()
PY

COPY handler.py /app/handler.py
COPY start.sh /app/start.sh
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh

WORKDIR /app
ENTRYPOINT []
CMD ["/app/start.sh"]
