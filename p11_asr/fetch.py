"""Download the models, voices and training audio, at pinned versions.

What it is: a list of files with a revision for each model, so that a rerun next
year gets the same bytes. Everything goes in data/p11_models and
data/p11_librispeech. The usual Hugging Face cache in the home folder is not
touched. Licences are in NOTICE.md.

Why it exists in a voice agent: "we used wav2vec2" is not enough to repeat a
result. The exact revision is.
"""
from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

from p11_asr import MODEL_DIR, TRAIN_DIR

# name -> (repository, revision, weight file, size in MB)
MODELS = {
    "base-960h": ("facebook/wav2vec2-base-960h", "22aad52d435eb6dbaf354bdad9b0da84ce7d6156", "model.safetensors", 378),
    "wav2vec2": ("facebook/wav2vec2-base", "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8", "pytorch_model.bin", 380),
    "hubert": ("facebook/hubert-base-ls960", "dba3bb02fda4248b6e082697eee756de8fe8aa8a", "pytorch_model.bin", 378),
    "wavlm": ("microsoft/wavlm-base", "efa81aae7ff777e464159e0f877d54eac5b84f81", "pytorch_model.bin", 378),
}
SMALL_FILES = ("config.json", "preprocessor_config.json")
TOKENIZER_FILES = ("vocab.json", "tokenizer_config.json", "special_tokens_map.json")
VOICE_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
VOICE_REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"        # the same as P5
DEV_VOICES = ("af_sarah", "am_michael", "bf_isabella")
TEST_VOICES = ("af_heart", "af_bella", "am_fenrir", "am_puck", "bf_emma", "bm_george")
VOICE_DIR = MODEL_DIR / "kokoro_voices"
TRAIN_URL = "https://dl.fbaipublicfiles.com/librilight/data/librispeech_finetuning.tgz"
TRAIN_MB = 598
TRAIN_SHA256 = "5d1efdc777b548194d7e09ba89126e2188026df9fd57aa57eb14408d2b2342af"


def model_folder(name: str) -> Path:
    """The local folder of a downloaded model. Never goes online."""
    repo, revision, _, _ = MODELS[name]
    folder = MODEL_DIR / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    if not folder.exists():
        raise FileNotFoundError(f"{repo}. Run: ./vl -m p11_asr fetch --only {name}")
    return folder


def fetch_model(name: str) -> None:
    from huggingface_hub import hf_hub_download
    repo, revision, weights, _ = MODELS[name]
    for file in (*SMALL_FILES, *(TOKENIZER_FILES if name == "base-960h" else ()), weights):
        hf_hub_download(repo, file, revision=revision, cache_dir=MODEL_DIR, token=False)


def _download(url: str, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)


def fetch_voices() -> None:
    for voice in DEV_VOICES + TEST_VOICES:
        _download(f"https://huggingface.co/{VOICE_REPO}/resolve/{VOICE_REVISION}/voices/{voice}.bin",
                  VOICE_DIR / f"{voice}.bin")


def file_hash(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_train() -> None:
    archive = TRAIN_DIR.parent / "librispeech_finetuning.tgz"
    if TRAIN_DIR.exists():
        return
    _download(TRAIN_URL, archive)
    found = file_hash(archive)
    if TRAIN_SHA256 and found != TRAIN_SHA256:
        raise ValueError(f"the training archive has changed: SHA-256 {found}")
    print(f"SHA-256 {found}")
    with tarfile.open(archive) as tar:
        tar.extractall(TRAIN_DIR.parent, filter="data")
    archive.unlink()


def plan() -> list[tuple[str, str, int]]:
    """(name, source, MB) of everything this build downloads."""
    rows = [(n, f"{repo}@{rev[:12]}", mb) for n, (repo, rev, _, mb) in MODELS.items()]
    return rows + [("voices", f"{VOICE_REPO}@{VOICE_REVISION[:12]}", 5), ("train", TRAIN_URL, TRAIN_MB)]


def fetch(name: str) -> None:
    {"voices": fetch_voices, "train": fetch_train}.get(name, lambda: fetch_model(name))()
