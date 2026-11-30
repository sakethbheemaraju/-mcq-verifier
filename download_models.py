"""Run ONCE on a new computer (needs internet): downloads the two AI models into the local cache.
After that the app runs fully offline.

    python download_models.py

If a download hangs at 0 MB or fails with a certificate error, the network is blocking
Hugging Face (common on campus Wi-Fi). Use another network, e.g. a phone hotspot.
"""

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"   # the newer "Xet" downloader hangs on some networks
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import snapshot_download

from core.embed import EMBED_MODEL, NLI_MODEL

for model in (EMBED_MODEL, NLI_MODEL):
    print(f"Downloading {model} ...")
    path = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "1_Pooling/*"])
    print(f"  ready: {path}")
print("All models ready. Start the app with:  streamlit run app.py")
