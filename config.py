import os, warnings, logging

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# reproducibility
SEED = 42

# keras tokenizer / sequence settings
VOCAB_SIZE = 10000
MAX_LEN    = 250
EMBED_DIM  = 128

# all trained models and session files go here
SAVE_DIR = "ai_detector_saves"
os.makedirs(SAVE_DIR, exist_ok=True)

THEMES = {
    "dark": {
        "bg":          "#0d0d17", "surface":     "#13131f", "card":        "#1a1a2e",
        "card2":       "#1f1f35", "border":      "#2a2a45", "accent":      "#6366f1",
        "accent_h":    "#818cf8", "accent2":     "#22d3ee", "success":     "#34d399",
        "danger":      "#f87171", "warning":     "#fbbf24", "text":        "#f1f5f9",
        "text2":       "#94a3b8", "text3":       "#475569", "sidebar":     "#0f0f1e",
        "sidebar_sel": "#1e1e3a", "input_bg":    "#0d0d1a", "plot_bg":     "#13131f",
        "plot_grid":   "#1f1f35", "btn_fg":      "#ffffff",
    },
    "light": {
        "bg":          "#f1f5f9", "surface":     "#ffffff",  "card":        "#ffffff",
        "card2":       "#f8fafc", "border":      "#e2e8f0",  "accent":      "#6366f1",
        "accent_h":    "#4f46e5", "accent2":     "#0891b2",  "success":     "#059669",
        "danger":      "#dc2626", "warning":     "#d97706",  "text":        "#0f172a",
        "text2":       "#475569", "text3":       "#94a3b8",  "sidebar":     "#1e1b4b",
        "sidebar_sel": "#312e81", "input_bg":    "#f8fafc",  "plot_bg":     "#ffffff",
        "plot_grid":   "#f1f5f9", "btn_fg":      "#ffffff",
    },
}

# TinyLlama doesnt require a HF token — good for quick local testing
LLAMA_MODEL_OPTIONS = {
    "TinyLlama 1.1B Chat  (no token, ~650 MB ✓)": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Llama 3.2 · 1B Instruct  (~2 GB, token req)": "meta-llama/Llama-3.2-1B-Instruct",
    "Llama 3.2 · 3B Instruct  (~6 GB, token req)": "meta-llama/Llama-3.2-3B-Instruct",
    "Llama 3.1 · 8B Instruct  (~16 GB, token req)": "meta-llama/Llama-3.1-8B-Instruct",
}

# try importing torch — if it fails the LLaMA tab shows install instructions instead
TORCH_OK = False
try:
    import torch
    from torch.utils.data import Dataset as TorchDataset

    class EmailTorchDataset(TorchDataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels    = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    TORCH_OK = True
except ImportError:
    pass