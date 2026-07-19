import os, re, threading, multiprocessing

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import numpy as np
import pandas as pd
import seaborn as sns
import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog

import tensorflow as tf
from tensorflow.keras.preprocessing.text     import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.model_selection    import train_test_split
from sklearn.metrics            import (classification_report, confusion_matrix,
                                        roc_auc_score, roc_curve,
                                        accuracy_score, f1_score,
                                        precision_score, recall_score)
from sklearn.utils.class_weight import compute_class_weight

from config       import (SEED, VOCAB_SIZE, MAX_LEN, EMBED_DIM, SAVE_DIR,
                           THEMES, LLAMA_MODEL_OPTIONS, TORCH_OK)
from data_utils   import parse_bodies, parse_meta, clean, load_ds
from models       import MODELS, LiveCB
from llama_worker import llama_worker_fn


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Email Detector")
        self.geometry("1440x860")
        self.minsize(1100, 700)

        self._mode = "dark"
        self._T    = THEMES["dark"]
        self._stop = [False]
        self._page = "train"

        # keras state
        self.model       = None
        self.tokenizer   = None
        self.df          = None
        self.human_meta  = []
        self.ai_meta     = []
        self.Xte = self.yte = None
        self._train_hist = {}

        # llama state
        self.llama_model     = None
        self.llama_tokenizer = None
        self.llama_trained   = False
        self._llama_hist     = {}
        self._llama_process  = None
        self._llama_queue    = None
        self._llama_stop_ev  = None

        self.v_human  = tk.StringVar()
        self.v_ai     = tk.StringVar()
        self.v_model  = tk.StringVar(value=list(MODELS.keys())[3])
        self.v_epochs = tk.IntVar(value=25)
        self.v_batch  = tk.IntVar(value=32)
        self.v_status = tk.StringVar(value="Ready  ·  Load your dataset files to begin")
        self.v_src    = tk.StringVar(value="human")

        self.v_llama_model  = tk.StringVar(value=list(LLAMA_MODEL_OPTIONS.keys())[0])
        self.v_llama_token  = tk.StringVar()
        self.v_llama_epochs = tk.IntVar(value=3)
        self.v_llama_batch  = tk.IntVar(value=4)
        self.v_llama_lr     = tk.StringVar(value="2e-4")
        self.v_llama_r      = tk.IntVar(value=8)
        self.v_llama_alpha  = tk.IntVar(value=16)
        self.v_llama_maxlen = tk.IntVar(value=256)

        self.configure(bg=self._T["bg"])
        self._build()
        # restore any previous session after the window is up
        self.after(300, self._try_restore_session)

    # ------------------------------------------------------------------ build

    def _build(self):
        T = self._T
        self._widgets = {}

        self._sidebar = tk.Frame(self, bg=T["sidebar"], width=230)
        self._sidebar.pack(side="left", fill="y")
        self._sidebar.pack_propagate(False)
        self._build_sidebar()

        right = tk.Frame(self, bg=T["bg"])
        right.pack(side="left", fill="both", expand=True)

        self._topbar = tk.Frame(right, bg=T["surface"], height=58)
        self._topbar.pack(fill="x")
        self._topbar.pack_propagate(False)
        self._build_topbar()

        self._content = tk.Frame(right, bg=T["bg"])
        self._content.pack(fill="both", expand=True)

        sb = tk.Frame(right, bg=T["surface"], height=28)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        tk.Label(sb, textvariable=self.v_status, bg=T["surface"], fg=T["text2"],
                 font=("Segoe UI", 8), anchor="w").pack(side="left", padx=16)

        self._pages = {}
        for name in ("train", "analyse", "results", "llama"):
            f = tk.Frame(self._content, bg=T["bg"])
            f.place(relx=0, rely=0, relwidth=1, relheight=1)
            self._pages[name] = f

        self._build_train(self._pages["train"])
        self._build_analyse(self._pages["analyse"])
        self._build_results(self._pages["results"])
        self._build_llama(self._pages["llama"])
        self._show("train")

    # ------------------------------------------------------------------ sidebar

    def _build_sidebar(self):
        T = self._T
        s = self._sidebar
        self._nav_items = {}

        lf = tk.Frame(s, bg=T["sidebar"], height=78)
        lf.pack(fill="x")
        lf.pack_propagate(False)
        tk.Label(lf, text="⚡", font=("Segoe UI", 24), bg=T["sidebar"],
                 fg=T["accent"]).place(x=18, y=18)
        tk.Label(lf, text="AI Detector", font=("Segoe UI", 13, "bold"),
                 bg=T["sidebar"], fg=T["text"]).place(x=52, y=16)
        tk.Label(lf, text="Email Classifier", font=("Segoe UI", 8),
                 bg=T["sidebar"], fg=T["text2"]).place(x=52, y=38)

        tk.Frame(s, bg=T["border"], height=1).pack(fill="x", padx=18)

        for key, icon, txt in [("train",   "🏋",  "Train Model"),
                                ("analyse", "🔍",  "Analyse Email"),
                                ("results", "📊",  "Results & Plots"),
                                ("llama",   "🦙",  "LLaMA Fine-Tune")]:
            self._nav_btn(s, key, icon, txt)

        tk.Frame(s, bg=T["border"], height=1).pack(fill="x", padx=18, side="bottom", pady=(0, 8))
        bi = tk.Frame(s, bg=T["sidebar_sel"], pady=10)
        bi.pack(fill="x", padx=14, pady=8, side="bottom")
        tk.Label(bi, text="DATASET", font=("Segoe UI", 7, "bold"),
                 bg=T["sidebar_sel"], fg=T["text3"]).pack(anchor="w", padx=10)
        self._sidebar_info = tk.Label(bi, text="No data loaded",
                                       font=("Segoe UI", 8), bg=T["sidebar_sel"],
                                       fg=T["text2"], justify="left", anchor="w",
                                       wraplength=190)
        self._sidebar_info.pack(anchor="w", padx=10, pady=(4, 0))

    def _nav_btn(self, parent, key, icon, text):
        T   = self._T
        row = tk.Frame(parent, bg=T["sidebar"], cursor="hand2", pady=1)
        row.pack(fill="x", padx=10, pady=2)
        il  = tk.Label(row, text=icon, font=("Segoe UI", 13),
                        bg=T["sidebar"], fg=T["text2"], width=3)
        il.pack(side="left", pady=8, padx=(8, 0))
        tl  = tk.Label(row, text=text, font=("Segoe UI", 10),
                        bg=T["sidebar"], fg=T["text2"], anchor="w")
        tl.pack(side="left", pady=8)
        self._nav_items[key] = (row, il, tl)

        def hover_on(e):
            if self._page != key:
                row.config(bg=T["sidebar_sel"])
                il.config(bg=T["sidebar_sel"])
                tl.config(bg=T["sidebar_sel"])

        def hover_off(e):
            if self._page != key:
                row.config(bg=T["sidebar"])
                il.config(bg=T["sidebar"])
                tl.config(bg=T["sidebar"])

        def click(e): self._show(key)

        for w in (row, il, tl):
            w.bind("<Enter>",    hover_on)
            w.bind("<Leave>",    hover_off)
            w.bind("<Button-1>", click)

    def _show(self, key):
        T = self._T
        self._page = key
        for k, (row, il, tl) in self._nav_items.items():
            if k == key:
                row.config(bg=T["sidebar_sel"])
                il.config(bg=T["sidebar_sel"], fg=T["accent"])
                tl.config(bg=T["sidebar_sel"], fg=T["text"], font=("Segoe UI", 10, "bold"))
            else:
                row.config(bg=T["sidebar"])
                il.config(bg=T["sidebar"], fg=T["text2"])
                tl.config(bg=T["sidebar"], fg=T["text2"], font=("Segoe UI", 10))
        self._pages[key].lift()

    # ------------------------------------------------------------------ topbar

    def _build_topbar(self):
        T = self._T
        b = self._topbar
        tk.Label(b, text="AI Email Detector", font=("Segoe UI", 13, "bold"),
                 bg=T["surface"], fg=T["text"]).pack(side="left", padx=20)
        self._theme_btn = tk.Button(
            b, text="☀  Light" if self._mode == "dark" else "🌙  Dark",
            font=("Segoe UI", 9), bg=T["card2"], fg=T["text2"],
            relief="flat", padx=14, pady=5, cursor="hand2", bd=0,
            activebackground=T["border"], command=self._toggle)
        self._theme_btn.pack(side="right", padx=16, pady=14)
        self._mbadge = tk.Label(b, text="No model trained",
                                 font=("Segoe UI", 8), bg=T["card2"],
                                 fg=T["text3"], padx=10, pady=4)
        self._mbadge.pack(side="right", padx=8, pady=14)

    def _toggle(self):
        self._mode = "light" if self._mode == "dark" else "dark"
        self._T    = THEMES[self._mode]
        plt.close("all")
        for w in self.winfo_children():
            w.destroy()
        self._pages = {}
        self._nav_items = {}
        self.configure(bg=self._T["bg"])
        self._build()

    # ------------------------------------------------------------------ train page

    def _build_train(self, root):
        T = self._T
        left  = tk.Frame(root, bg=T["bg"], width=370)
        left.pack(side="left", fill="y", padx=(18, 8), pady=18)
        left.pack_propagate(False)
        right = tk.Frame(root, bg=T["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(8, 18), pady=18)

        self._slabel(left, "DATASET FILES")
        fc = self._card(left)
        self._frow(fc, "Human emails", self.v_human)
        tk.Frame(fc, bg=T["border"], height=1).pack(fill="x", pady=8)
        self._frow(fc, "AI emails", self.v_ai)

        self._slabel(left, "ARCHITECTURE")
        mc = self._card(left)
        for n in MODELS:
            tk.Radiobutton(mc, text=n, variable=self.v_model, value=n,
                           bg=T["card"], fg=T["text"], selectcolor=T["card2"],
                           activebackground=T["card"], activeforeground=T["accent"],
                           font=("Segoe UI", 9)).pack(anchor="w", pady=2)

        self._slabel(left, "HYPERPARAMETERS")
        hc = self._card(left)
        self._srow(hc, "Max Epochs", self.v_epochs, 5, 100)
        tk.Frame(hc, bg=T["border"], height=1).pack(fill="x", pady=6)
        self._srow(hc, "Batch Size", self.v_batch, 8, 128)

        btnrow = tk.Frame(left, bg=T["bg"])
        btnrow.pack(fill="x", pady=2)
        self._load_btn = tk.Button(btnrow, text="📂  Load Saved",
                                    font=("Segoe UI", 9, "bold"),
                                    bg=T["card"], fg=T["text"], relief="flat",
                                    pady=9, cursor="hand2", bd=0,
                                    activebackground=T["card2"],
                                    command=self._load_keras_session)
        self._load_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._train_btn = tk.Button(btnrow, text="▶  Train",
                                     font=("Segoe UI", 10, "bold"),
                                     bg=T["accent"], fg=T["btn_fg"], relief="flat",
                                     pady=9, cursor="hand2", bd=0,
                                     activebackground=T["accent_h"],
                                     command=self._start)
        self._train_btn.pack(side="left", fill="x", expand=True)
        self._stop_btn = self._bbtn(left, "⬛   Stop Training", T["danger"],
                                     self._stop_train, "disabled")

        self._slabel(left, "SUMMARY")
        sc = self._card(left)
        self._info_lbl = tk.Label(sc, text="Load files and press Train",
                                   bg=T["card"], fg=T["text2"],
                                   font=("Segoe UI", 8), justify="left", anchor="w")
        self._info_lbl.pack(fill="x")

        pc = tk.Frame(right, bg=T["card"])
        pc.pack(fill="both", expand=True, pady=(0, 10))
        hdr = tk.Frame(pc, bg=T["card"])
        hdr.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(hdr, text="Live Training Progress", font=("Segoe UI", 11, "bold"),
                 bg=T["card"], fg=T["text"]).pack(side="left")
        self._ep_lbl = tk.Label(hdr, text="", font=("Segoe UI", 9),
                                 bg=T["card"], fg=T["accent"])
        self._ep_lbl.pack(side="right")

        self._tfig, self._taxes = plt.subplots(1, 2, figsize=(9, 3.5))
        self._sfig(self._tfig, self._taxes)
        for ax in self._taxes:
            ax.text(0.5, 0.5, "Train a model to see live progress",
                    ha="center", va="center", color=T["text3"],
                    fontsize=9, transform=ax.transAxes)
        self._tcanvas = FigureCanvasTkAgg(self._tfig, master=pc)
        self._tcanvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        lc = tk.Frame(right, bg=T["card"])
        lc.pack(fill="x")
        tk.Label(lc, text="Training Log", font=("Segoe UI", 10, "bold"),
                 bg=T["card"], fg=T["text2"]).pack(anchor="w", padx=16, pady=(10, 4))
        self._logbox = scrolledtext.ScrolledText(
            lc, height=7, bg=T["input_bg"], fg=T["success"],
            font=("Consolas", 8), relief="flat", state="disabled", bd=0)
        self._logbox.pack(fill="x", padx=10, pady=(0, 10))

    # ------------------------------------------------------------------ analyse page

    def _build_analyse(self, root):
        T = self._T
        left  = tk.Frame(root, bg=T["bg"], width=390)
        left.pack(side="left", fill="y", padx=(18, 8), pady=18)
        left.pack_propagate(False)
        right = tk.Frame(root, bg=T["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(8, 18), pady=18)

        self._slabel(left, "EMAIL BROWSER")
        sc = self._card(left)
        tk.Label(sc, text="Source dataset:", font=("Segoe UI", 9),
                 bg=T["card"], fg=T["text2"]).pack(anchor="w")
        sr = tk.Frame(sc, bg=T["card"])
        sr.pack(fill="x", pady=(6, 0))
        for val, txt in [("human", "Human"), ("ai", "AI")]:
            tk.Radiobutton(sr, text=txt, variable=self.v_src, value=val,
                           bg=T["card"], fg=T["text"], selectcolor=T["card2"],
                           activebackground=T["card"], font=("Segoe UI", 9),
                           command=self._refresh_list).pack(side="left", padx=(0, 14))

        lc = tk.Frame(left, bg=T["card"])
        lc.pack(fill="both", expand=True, pady=(8, 0))
        tk.Label(lc, text="Select email:", font=("Segoe UI", 9),
                 bg=T["card"], fg=T["text2"]).pack(anchor="w", padx=16, pady=(12, 4))
        lf = tk.Frame(lc, bg=T["card"])
        lf.pack(fill="both", expand=True, padx=10, pady=(0, 4))
        sb2 = tk.Scrollbar(lf, bg=T["border"], troughcolor=T["card"],
                            relief="flat", bd=0, width=6)
        sb2.pack(side="right", fill="y")
        self._listbox = tk.Listbox(lf, bg=T["input_bg"], fg=T["text"],
                                    selectbackground=T["accent"], selectforeground="#fff",
                                    font=("Consolas", 8), relief="flat", bd=0,
                                    activestyle="none", highlightthickness=0,
                                    yscrollcommand=sb2.set)
        self._listbox.pack(side="left", fill="both", expand=True)
        sb2.config(command=self._listbox.yview)
        self._bbtn(lc, "Load Selected →", T["accent"], self._load_email, pady=8)

        self._slabel(right, "EMAIL INPUT")
        ic = self._card(right)
        tk.Label(ic, text="Paste, type, or load any email  —  then click Analyse",
                 font=("Segoe UI", 9), bg=T["card"], fg=T["text2"]).pack(anchor="w", pady=(0, 6))
        self._ebox = scrolledtext.ScrolledText(
            ic, height=9, bg=T["input_bg"], fg=T["text"],
            insertbackground=T["text"], font=("Segoe UI", 10),
            relief="flat", wrap="word", bd=0)
        self._ebox.pack(fill="x", pady=(0, 6))
        br = tk.Frame(ic, bg=T["card"])
        br.pack(fill="x")
        tk.Button(br, text="🗑  Clear", font=("Segoe UI", 9),
                  bg=T["card2"], fg=T["text2"], relief="flat",
                  padx=10, pady=5, cursor="hand2", bd=0,
                  activebackground=T["border"],
                  command=lambda: self._ebox.delete("1.0", "end")).pack(side="right", padx=(8, 0))
        tk.Button(br, text="🔍  Analyse This Email",
                  font=("Segoe UI", 10, "bold"),
                  bg=T["accent"], fg="#fff", relief="flat",
                  padx=18, pady=5, cursor="hand2", bd=0,
                  activebackground=T["accent_h"],
                  command=self._analyse).pack(side="right")

        self._slabel(right, "RESULT")
        rc = self._card(right)
        self._verdict = tk.Label(rc, text="— run analysis to see result —",
                                  font=("Segoe UI", 20, "bold"),
                                  bg=T["card"], fg=T["text3"])
        self._verdict.pack(pady=(18, 4))
        self._conf_l = tk.Label(rc, text="", font=("Segoe UI", 10),
                                 bg=T["card"], fg=T["text2"])
        self._conf_l.pack(pady=(0, 10))

        bof = tk.Frame(rc, bg=T["card"])
        bof.pack(fill="x", padx=28, pady=(0, 4))
        tk.Label(bof, text="Human",        font=("Segoe UI", 8), bg=T["card"], fg=T["success"]).pack(side="left")
        tk.Label(bof, text="AI-Generated", font=("Segoe UI", 8), bg=T["card"], fg=T["danger"]).pack(side="right")
        self._bar = tk.Canvas(rc, height=14, bg=T["card2"],
                               relief="flat", highlightthickness=0, bd=0)
        self._bar.pack(fill="x", padx=28, pady=(0, 14))

        sr2 = tk.Frame(rc, bg=T["card"])
        sr2.pack(fill="x", padx=16, pady=(0, 16))
        self._stats = {}
        for key, lbl in [("words", "Words"), ("avgwl", "Avg Word Len"),
                          ("sents", "Sentences"), ("formal", "Formal Markers")]:
            col = tk.Frame(sr2, bg=T["card2"], padx=10, pady=8)
            col.pack(side="left", expand=True, fill="x", padx=4)
            v = tk.Label(col, text="—", font=("Segoe UI", 15, "bold"),
                         bg=T["card2"], fg=T["accent"])
            v.pack()
            tk.Label(col, text=lbl, font=("Segoe UI", 7),
                     bg=T["card2"], fg=T["text3"]).pack()
            self._stats[key] = v

    # ------------------------------------------------------------------ results page

    def _build_results(self, root):
        T = self._T
        top = tk.Frame(root, bg=T["bg"])
        top.pack(fill="x", padx=20, pady=(18, 8))
        tk.Label(top, text="Evaluation Report", font=("Segoe UI", 14, "bold"),
                 bg=T["bg"], fg=T["text"]).pack(side="left")
        tk.Button(top, text="⚖  Compare All 4 Models",
                  font=("Segoe UI", 9, "bold"),
                  bg=T["card"], fg=T["text"], relief="flat",
                  padx=12, pady=6, cursor="hand2", bd=0,
                  activebackground=T["card2"],
                  command=self._compare).pack(side="right", padx=(8, 0))
        tk.Button(top, text="📊  Generate Report",
                  font=("Segoe UI", 9, "bold"),
                  bg=T["accent"], fg="#fff", relief="flat",
                  padx=12, pady=6, cursor="hand2", bd=0,
                  activebackground=T["accent_h"],
                  command=self._gen_results).pack(side="right")

        pc = tk.Frame(root, bg=T["card"])
        pc.pack(fill="both", expand=True, padx=20, pady=(0, 8))
        self._rfig = plt.figure(figsize=(14, 7))
        self._rfig.patch.set_facecolor(T["plot_bg"])
        self._rcanvas = FigureCanvasTkAgg(self._rfig, master=pc)
        self._rcanvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        mc = tk.Frame(root, bg=T["card"])
        mc.pack(fill="x", padx=20, pady=(0, 18))
        self._mbox = scrolledtext.ScrolledText(mc, height=6,
                                                bg=T["input_bg"], fg=T["success"],
                                                font=("Consolas", 8), relief="flat",
                                                state="disabled", bd=0)
        self._mbox.pack(fill="x", padx=10, pady=10)

    # ------------------------------------------------------------------ llama page

    def _build_llama(self, root):
        T = self._T

        if not TORCH_OK:
            cf = tk.Frame(root, bg=T["bg"])
            cf.pack(expand=True)
            tk.Label(cf, text="🦙  LLaMA Fine-Tuning", font=("Segoe UI", 18, "bold"),
                     bg=T["bg"], fg=T["accent"]).pack(pady=(0, 12))
            msg = ("PyTorch and HuggingFace libraries are not installed.\n\n"
                   "Run the following in your terminal to enable this tab:\n\n"
                   "    pip install torch transformers peft accelerate\n\n"
                   "Then restart the application.")
            tk.Label(cf, text=msg, font=("Consolas", 10), bg=T["bg"],
                     fg=T["text2"], justify="left").pack()
            return

        left  = tk.Frame(root, bg=T["bg"], width=400)
        left.pack(side="left", fill="y", padx=(18, 8), pady=18)
        left.pack_propagate(False)
        right = tk.Frame(root, bg=T["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(8, 18), pady=18)

        self._slabel(left, "DATASET FILES  (shared with Train tab)")
        dc = self._card(left)
        self._frow(dc, "Human emails", self.v_human)
        tk.Frame(dc, bg=T["border"], height=1).pack(fill="x", pady=6)
        self._frow(dc, "AI emails", self.v_ai)

        self._slabel(left, "LLAMA MODEL  (runs 100% locally after download)")
        mc = self._card(left)
        for n in LLAMA_MODEL_OPTIONS:
            tk.Radiobutton(mc, text=n, variable=self.v_llama_model, value=n,
                           bg=T["card"], fg=T["text"], selectcolor=T["card2"],
                           activebackground=T["card"], activeforeground=T["accent"],
                           font=("Segoe UI", 8), wraplength=340,
                           justify="left").pack(anchor="w", pady=3)

        self._slabel(left, "HUGGINGFACE TOKEN  (required for meta-llama models)")
        tc = self._card(left)
        tk.Label(tc, text="Get yours at huggingface.co/settings/tokens",
                 font=("Segoe UI", 7), bg=T["card"], fg=T["text3"]).pack(anchor="w", pady=(0, 4))
        tk.Entry(tc, textvariable=self.v_llama_token, show="*",
                 bg=T["input_bg"], fg=T["text"], insertbackground=T["text"],
                 relief="flat", font=("Segoe UI", 9), bd=0).pack(fill="x", ipady=5)

        self._slabel(left, "LORA HYPERPARAMETERS")
        lc2 = self._card(left)
        self._srow(lc2, "LoRA rank (r)", self.v_llama_r, 4, 64)
        tk.Frame(lc2, bg=T["border"], height=1).pack(fill="x", pady=4)
        self._srow(lc2, "LoRA alpha", self.v_llama_alpha, 8, 128)

        self._slabel(left, "TRAINING HYPERPARAMETERS")
        hc2 = self._card(left)
        self._srow(hc2, "Epochs",      self.v_llama_epochs,  1, 10)
        tk.Frame(hc2, bg=T["border"], height=1).pack(fill="x", pady=4)
        self._srow(hc2, "Batch size",  self.v_llama_batch,   1, 16)
        tk.Frame(hc2, bg=T["border"], height=1).pack(fill="x", pady=4)
        self._srow(hc2, "Max seq len", self.v_llama_maxlen, 64, 512)
        tk.Frame(hc2, bg=T["border"], height=1).pack(fill="x", pady=4)
        lrf = tk.Frame(hc2, bg=T["card"])
        lrf.pack(fill="x", pady=2)
        tk.Label(lrf, text="Learning rate", font=("Segoe UI", 9),
                 bg=T["card"], fg=T["text2"], width=14, anchor="w").pack(side="left")
        tk.Entry(lrf, textvariable=self.v_llama_lr, width=10,
                 bg=T["input_bg"], fg=T["text"], insertbackground=T["text"],
                 relief="flat", font=("Segoe UI", 9), bd=0).pack(side="left", ipady=4, padx=4)

        self._llama_train_btn = self._bbtn(left, "🦙   Fine-Tune LLaMA Locally",
                                            T["accent"], self._llama_start)
        self._llama_stop_btn  = self._bbtn(left, "⬛   Stop Training",
                                            T["danger"], self._llama_stop_train, "disabled")

        pc2 = tk.Frame(right, bg=T["card"])
        pc2.pack(fill="both", expand=True, pady=(0, 10))
        hdr2 = tk.Frame(pc2, bg=T["card"])
        hdr2.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(hdr2, text="LLaMA Training Progress  (LoRA fine-tuning loss)",
                 font=("Segoe UI", 11, "bold"), bg=T["card"], fg=T["text"]).pack(side="left")
        self._llama_ep_lbl = tk.Label(hdr2, text="", font=("Segoe UI", 9),
                                       bg=T["card"], fg=T["accent"])
        self._llama_ep_lbl.pack(side="right")

        self._lfig, self._lax = plt.subplots(1, 1, figsize=(9, 3.5))
        self._sfig(self._lfig, [self._lax])
        self._lax.text(0.5, 0.5, "Fine-tune a model to see loss curve",
                       ha="center", va="center", color=T["text3"],
                       fontsize=9, transform=self._lax.transAxes)
        self._lcanvas = FigureCanvasTkAgg(self._lfig, master=pc2)
        self._lcanvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        self._llama_metrics_frame = tk.Frame(right, bg=T["card"])
        self._llama_metrics_frame.pack(fill="x", pady=(0, 8))
        mhdr = tk.Frame(self._llama_metrics_frame, bg=T["card"])
        mhdr.pack(fill="x", padx=16, pady=(10, 4))
        tk.Label(mhdr, text="Evaluation Metrics  (test set)",
                 font=("Segoe UI", 10, "bold"), bg=T["card"], fg=T["text2"]).pack(side="left")
        self._llama_analyse_btn = tk.Button(
            mhdr, text="🔍  Classify Email Below",
            font=("Segoe UI", 9, "bold"), bg=T["accent"], fg="#fff",
            relief="flat", padx=10, pady=4, cursor="hand2", bd=0,
            activebackground=T["accent_h"], command=self._llama_analyse, state="disabled")
        self._llama_analyse_btn.pack(side="right")
        self._llama_met_labels = {}
        mrow = tk.Frame(self._llama_metrics_frame, bg=T["card"])
        mrow.pack(fill="x", padx=16, pady=(0, 10))
        for key, lbl in [("acc", "Accuracy"), ("prec", "Precision"),
                          ("rec", "Recall"), ("f1", "F1"), ("auc", "AUC")]:
            box = tk.Frame(mrow, bg=T["card2"], padx=10, pady=6)
            box.pack(side="left", expand=True, fill="x", padx=4)
            v = tk.Label(box, text="—", font=("Segoe UI", 14, "bold"),
                         bg=T["card2"], fg=T["accent"])
            v.pack()
            tk.Label(box, text=lbl, font=("Segoe UI", 7),
                     bg=T["card2"], fg=T["text3"]).pack()
            self._llama_met_labels[key] = v

        self._slabel(right, "CLASSIFY WITH TRAINED LLAMA")
        qc = self._card(right)
        tk.Label(qc, text="Paste an email to classify using the fine-tuned LLaMA model:",
                 font=("Segoe UI", 9), bg=T["card"], fg=T["text2"]).pack(anchor="w", pady=(0, 4))
        self._llama_ebox = scrolledtext.ScrolledText(
            qc, height=4, bg=T["input_bg"], fg=T["text"],
            insertbackground=T["text"], font=("Segoe UI", 10),
            relief="flat", wrap="word", bd=0)
        self._llama_ebox.pack(fill="x", pady=(0, 4))
        self._llama_verdict = tk.Label(qc, text="", font=("Segoe UI", 13, "bold"),
                                        bg=T["card"], fg=T["text3"])
        self._llama_verdict.pack(pady=(4, 0))

        llc = tk.Frame(right, bg=T["card"])
        llc.pack(fill="x")
        tk.Label(llc, text="Training Log", font=("Segoe UI", 10, "bold"),
                 bg=T["card"], fg=T["text2"]).pack(anchor="w", padx=16, pady=(10, 4))
        self._llama_logbox = scrolledtext.ScrolledText(
            llc, height=5, bg=T["input_bg"], fg=T["success"],
            font=("Consolas", 8), relief="flat", state="disabled", bd=0)
        self._llama_logbox.pack(fill="x", padx=10, pady=(0, 10))

    # ------------------------------------------------------------------ widget helpers

    def _slabel(self, parent, text):
        T = self._T
        tk.Label(parent, text=text, font=("Segoe UI", 7, "bold"),
                 bg=T["bg"], fg=T["text3"]).pack(anchor="w", pady=(12, 2))

    def _card(self, parent, pady=6):
        T = self._T
        f = tk.Frame(parent, bg=T["card"], padx=16, pady=14)
        f.pack(fill="x", pady=(0, pady))
        return f

    def _frow(self, parent, lbl, var):
        # file path row with a Browse button
        T = self._T
        f = tk.Frame(parent, bg=T["card"])
        f.pack(fill="x", pady=2)
        tk.Label(f, text=lbl, font=("Segoe UI", 9), bg=T["card"],
                 fg=T["text2"], width=12, anchor="w").pack(side="left")
        tk.Entry(f, textvariable=var, bg=T["input_bg"], fg=T["text"],
                 insertbackground=T["text"], relief="flat",
                 font=("Segoe UI", 8), bd=0).pack(side="left", fill="x",
                                                    expand=True, ipady=5, padx=(8, 4))
        tk.Button(f, text="Browse", font=("Segoe UI", 8),
                  bg=T["card2"], fg=T["text2"], relief="flat",
                  padx=8, pady=4, cursor="hand2", bd=0,
                  activebackground=T["border"],
                  command=lambda v=var: v.set(
                      filedialog.askopenfilename(
                          filetypes=[("Text", "*.txt"), ("All", "*.*")]) or v.get()
                  )).pack(side="left")

    def _srow(self, parent, lbl, var, mn, mx):
        T = self._T
        f = tk.Frame(parent, bg=T["card"])
        f.pack(fill="x", pady=2)
        tk.Label(f, text=lbl, font=("Segoe UI", 9), bg=T["card"],
                 fg=T["text2"], width=14, anchor="w").pack(side="left")
        tk.Spinbox(f, from_=mn, to=mx, textvariable=var, width=6,
                   bg=T["input_bg"], fg=T["text"], buttonbackground=T["card2"],
                   relief="flat", font=("Segoe UI", 9),
                   insertbackground=T["text"]).pack(side="left", ipady=4)

    def _bbtn(self, parent, text, color, cmd, state="normal", pady=10):
        T = self._T
        b = tk.Button(parent, text=text, font=("Segoe UI", 10, "bold"),
                      bg=color, fg=T["btn_fg"], relief="flat",
                      pady=pady, cursor="hand2", bd=0, state=state,
                      activebackground=color, command=cmd)
        b.pack(fill="x", pady=4)
        return b

    def _sfig(self, fig, axes):
        # apply theme colours to a matplotlib figure
        T = self._T
        fig.patch.set_facecolor(T["plot_bg"])
        for ax in (axes if hasattr(axes, "__iter__") else [axes]):
            ax.set_facecolor(T["plot_bg"])
            ax.tick_params(colors=T["text2"], labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(T["border"])
            ax.grid(True, color=T["plot_grid"], linewidth=0.8, alpha=0.5)

    # ------------------------------------------------------------------ logging / status

    def _log(self, msg):
        def _do():
            self._logbox.config(state="normal")
            self._logbox.insert("end", msg + "\n")
            self._logbox.see("end")
            self._logbox.config(state="disabled")
        self.after(0, _do)

    def _stat(self, msg):
        self.after(0, lambda: self.v_status.set(msg))

    # ------------------------------------------------------------------ training (keras)

    def _start(self):
        hp, ap = self.v_human.get(), self.v_ai.get()
        if not hp or not ap:
            messagebox.showerror("Missing Files", "Set both dataset paths first."); return
        if not os.path.exists(hp) or not os.path.exists(ap):
            messagebox.showerror("File Not Found",
                "One or both paths do not exist.\nCheck the file paths and try again."); return
        self._stop[0] = False
        self._train_hist = {}
        self._train_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._clear_tplots()
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _stop_train(self):
        self._stop[0] = True
        self._log("⬛  Stop requested…")

    def _train_worker(self):
        try:
            hp, ap = self.v_human.get(), self.v_ai.get()
            self._log("📂  Loading dataset…")
            self._stat("Loading…")
            self.df, nh, na = load_ds(hp, ap)
            self.human_meta = parse_meta(hp)
            self.ai_meta    = parse_meta(ap)
            self.after(0, self._refresh_list)
            self._log(f"✓  Human:{nh}  AI:{na}  Total:{nh+na}")

            X, y = self.df["clean"].values, self.df["label"].values
            Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30,
                                                      random_state=SEED, stratify=y)
            Xv, Xte, yv, yte = train_test_split(Xtmp, ytmp, test_size=0.50,
                                                  random_state=SEED, stratify=ytmp)
            self._log(f"✓  Train:{len(Xtr)}  Val:{len(Xv)}  Test:{len(Xte)}")

            self.tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
            self.tokenizer.fit_on_texts(Xtr)
            self._log(f"✓  Vocabulary: {len(self.tokenizer.word_index):,} words")

            def enc(t):
                return pad_sequences(self.tokenizer.texts_to_sequences(t),
                                     maxlen=MAX_LEN, padding="post", truncating="post")

            Xtr_e, Xv_e, Xte_e = enc(Xtr), enc(Xv), enc(Xte)
            self.Xte, self.yte = Xte_e, yte

            cwa = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
            cw  = {i: w for i, w in enumerate(cwa)}
            self._log(f"✓  Class weights: {cw}")

            name    = self.v_model.get()
            builder = MODELS[name]
            self.model = builder(VOCAB_SIZE, EMBED_DIM, MAX_LEN)
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
                metrics=["accuracy"])
            p = self.model.count_params()
            self._log(f"✓  {name}  ·  {p:,} parameters")
            self.after(0, lambda: self._mbadge.config(
                text=f"{name.split('·')[0].strip()}  ·  {p:,} params"))
            self.after(0, lambda: self._info_lbl.config(
                text=f"Human:{nh}  AI:{na}\nTrain:{len(Xtr)}  Val:{len(Xv)}  Test:{len(Xte)}\nVocab:{len(self.tokenizer.word_index):,}"))
            self.after(0, lambda: self._sidebar_info.config(
                text=f"H:{nh}  AI:{na}\n{name.split('·')[0].strip()}"))

            cb = LiveCB(lambda ep, h: self.after(0, self._update_tplots, ep, h), self._stop)
            self._log(f"\n🏋  Training…  max {self.v_epochs.get()} epochs\n")
            self._stat(f"Training {name}…")

            self.model.fit(
                Xtr_e, ytr,
                validation_data=(Xv_e, yv),
                epochs=self.v_epochs.get(),
                batch_size=self.v_batch.get(),
                class_weight=cw,
                callbacks=[
                    cb,
                    EarlyStopping(monitor="val_loss", patience=5,
                                  restore_best_weights=True, verbose=0),
                    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                     patience=3, verbose=0, min_lr=1e-6),
                ],
                verbose=0)

            self._log("\n✅  Training complete!")
            self._stat("Training complete  ·  Saving session…")
            self._save_keras_session(name)
            self._stat("Training complete  ·  See Results tab")
            self.after(0, self._gen_results)

        except Exception as ex:
            import traceback
            self._log(f"\n❌  {ex}\n{traceback.format_exc()}")
            self._stat(f"Error: {ex}")
        finally:
            self.after(0, lambda: self._train_btn.config(state="normal"))
            self.after(0, lambda: self._stop_btn.config(state="disabled"))

    def _clear_tplots(self):
        T = self._T
        for ax in self._taxes:
            ax.clear()
            ax.set_facecolor(T["plot_bg"])
            for sp in ax.spines.values():
                sp.set_color(T["border"])
        self._tcanvas.draw()

    def _update_tplots(self, epoch, hist):
        T = self._T
        self._train_hist = hist
        er = range(1, epoch + 1)
        ax1, ax2 = self._taxes
        ax1.clear(); ax2.clear()
        self._sfig(self._tfig, self._taxes)

        ax1.plot(er, hist["loss"],         color=T["accent"],  lw=2, label="Train")
        ax1.plot(er, hist["val_loss"],     color=T["accent2"], lw=2, label="Val", linestyle="--")
        ax1.set_title("Loss", color=T["text"], fontsize=10, fontweight="bold", pad=6)
        ax1.set_xlabel("Epoch", color=T["text2"], fontsize=8)
        ax1.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=8, edgecolor=T["border"])

        ax2.plot(er, hist["accuracy"],     color=T["success"], lw=2, label="Train")
        ax2.plot(er, hist["val_accuracy"], color=T["warning"], lw=2, label="Val", linestyle="--")
        ax2.set_title("Accuracy", color=T["text"], fontsize=10, fontweight="bold", pad=6)
        ax2.set_xlabel("Epoch", color=T["text2"], fontsize=8)
        ax2.set_ylim(0, 1.05)
        ax2.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=8, edgecolor=T["border"])

        self._tfig.tight_layout(pad=1.5)
        self._tcanvas.draw()
        va = hist["val_accuracy"][-1] * 100
        vl = hist["val_loss"][-1]
        self._ep_lbl.config(text=f"Epoch {epoch}  ·  val_acc {va:.1f}%  ·  val_loss {vl:.4f}")
        self._log(f"  Epoch {epoch:>3}  |  acc:{va:.1f}%  |  loss:{vl:.4f}")
        self._stat(f"Epoch {epoch}  ·  val_acc:{va:.1f}%  ·  val_loss:{vl:.4f}")

    # ------------------------------------------------------------------ analyse

    def _refresh_list(self):
        self._listbox.delete(0, "end")
        meta = self.human_meta if self.v_src.get() == "human" else self.ai_meta
        for num, addr, body in meta:
            self._listbox.insert("end", f"  #{num}  {body.replace(chr(10), ' ')[:52]}…")

    def _load_email(self):
        sel = self._listbox.curselection()
        if not sel:
            messagebox.showinfo("Select", "Click an email first."); return
        meta = self.human_meta if self.v_src.get() == "human" else self.ai_meta
        _, _, body = meta[sel[0]]
        self._ebox.delete("1.0", "end")
        self._ebox.insert("1.0", body)

    def _analyse(self):
        if not self.model or not self.tokenizer:
            messagebox.showwarning("No Model", "Train a model first."); return
        text = self._ebox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty", "Enter an email."); return

        T   = self._T
        seq = pad_sequences(self.tokenizer.texts_to_sequences([clean(text)]),
                            maxlen=MAX_LEN, padding="post", truncating="post")
        # MC Dropout — 10 stochastic forward passes for a free uncertainty estimate
        raw_preds = [float(self.model(seq, training=True)[0][0]) for _ in range(10)]
        prob  = float(np.mean(raw_preds))
        is_ai = prob >= 0.5
        label = "🤖  AI-Generated" if is_ai else "🧑  Human Written"
        col   = T["danger"] if is_ai else T["success"]
        conf  = prob if is_ai else 1 - prob

        self._verdict.config(text=label, fg=col)
        self._conf_l.config(
            text=f"Confidence: {conf:.1%}   ·   Raw AI score: {prob:.4f}",
            fg=T["text2"])
        self.after(80, lambda: self._draw_bar(prob, T))

        words  = clean(text).split()
        sents  = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        formal = ["i am writing", "please be advised", "kindly", "herewith", "as per",
                  "i would like to", "please find", "pursuant", "attached please find",
                  "i am pleased to inform"]
        fc = sum(1 for m in formal if m in text.lower())

        self._stats["words"].config(text=str(len(words)), fg=col)
        self._stats["avgwl"].config(
            text=f"{np.mean([len(w) for w in words]):.1f}" if words else "—", fg=col)
        self._stats["sents"].config(text=str(len(sents)), fg=col)
        self._stats["formal"].config(text=str(fc), fg=col)

    def _draw_bar(self, prob, T):
        c  = self._bar
        w  = c.winfo_width() or 340
        h  = 14
        sp = int(w * prob)
        c.delete("all")
        if sp > 0: c.create_rectangle(0, 0, sp, h, fill=T["danger"],  outline="")
        if sp < w: c.create_rectangle(sp, 0, w, h, fill=T["success"], outline="")
        c.create_line(sp, 0, sp, h, fill="#fff", width=2)

    # ------------------------------------------------------------------ results

    def _gen_results(self):
        if not self.model or self.Xte is None:
            messagebox.showwarning("No Model", "Train first."); return
        T  = self._T
        yp = self.model.predict(self.Xte, verbose=0).flatten()
        yc = (yp >= 0.5).astype(int)
        yt = self.yte

        acc  = accuracy_score(yt, yc)
        prec = precision_score(yt, yc, zero_division=0)
        rec  = recall_score(yt, yc, zero_division=0)
        f1   = f1_score(yt, yc, zero_division=0)
        auc  = roc_auc_score(yt, yp)
        cm   = confusion_matrix(yt, yc)
        fpr, tpr, _ = roc_curve(yt, yp)
        rep  = classification_report(yt, yc, target_names=["Human", "AI-Generated"])

        self._mbox.config(state="normal")
        self._mbox.delete("1.0", "end")
        self._mbox.insert("end",
            f"Model: {self.model.name}  ·  Params: {self.model.count_params():,}\n"
            f"{'─'*65}\n{rep}\nAUC-ROC: {auc:.4f}")
        self._mbox.config(state="disabled")

        self._draw_results(T, cm, fpr, tpr, auc, yt, yp, acc, prec, rec, f1)
        self._stat(f"Report ready  ·  Acc:{acc:.1%}  AUC:{auc:.4f}")

    def _draw_results(self, T, cm, fpr, tpr, auc, yt, yp, acc, prec, rec, f1):
        self._rfig.clf()
        self._rfig.patch.set_facecolor(T["plot_bg"])
        gs = gridspec.GridSpec(2, 3, figure=self._rfig, hspace=0.52, wspace=0.38)

        def sax(pos, title):
            ax = self._rfig.add_subplot(pos)
            ax.set_facecolor(T["plot_bg"])
            ax.tick_params(colors=T["text2"], labelsize=8)
            for sp in ax.spines.values(): sp.set_color(T["border"])
            ax.set_title(title, color=T["text"], fontsize=10, fontweight="bold", pad=8)
            ax.grid(True, color=T["plot_grid"], linewidth=0.8, alpha=0.5)
            return ax

        ax1 = self._rfig.add_subplot(gs[0, 0])
        ax1.set_facecolor(T["plot_bg"])
        ax1.set_title("Confusion Matrix", color=T["text"], fontsize=10, fontweight="bold", pad=8)
        sns.heatmap(cm, annot=True, fmt="d",
                    cmap="Purples" if self._mode == "dark" else "Blues",
                    ax=ax1, xticklabels=["Human", "AI"], yticklabels=["Human", "AI"],
                    annot_kws={"size": 13, "weight": "bold", "color": T["text"]},
                    linewidths=0.5, linecolor=T["border"])
        ax1.set_ylabel("True", color=T["text2"], fontsize=8)
        ax1.set_xlabel("Predicted", color=T["text2"], fontsize=8)
        ax1.tick_params(colors=T["text2"])

        ax2 = sax(gs[0, 1], "ROC Curve")
        ax2.plot(fpr, tpr, color=T["accent"], lw=2.5, label=f"AUC = {auc:.3f}")
        ax2.fill_between(fpr, tpr, alpha=0.1, color=T["accent"])
        ax2.plot([0, 1], [0, 1], "--", color=T["text3"], lw=1, label="Random")
        ax2.set_xlabel("False Positive Rate", color=T["text2"], fontsize=8)
        ax2.set_ylabel("True Positive Rate", color=T["text2"], fontsize=8)
        ax2.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=8, edgecolor=T["border"])

        ax3 = sax(gs[0, 2], "Evaluation Metrics")
        ax3.grid(False)
        mets = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
        vals = [acc, prec, rec, f1, auc]
        cols = [T["accent"], T["accent2"], T["success"], T["warning"], "#ec4899"]
        bars = ax3.bar(mets, vals, color=cols, width=0.55, edgecolor="none")
        ax3.set_ylim(0, 1.18)
        ax3.set_xticklabels(mets, color=T["text2"], fontsize=8, rotation=10)
        ax3.yaxis.set_tick_params(labelcolor=T["text2"])
        for bar, val in zip(bars, vals):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{val:.3f}", ha="center", va="bottom",
                     color=T["text"], fontsize=8, fontweight="bold")

        hist = self._train_hist
        if hist:
            er = range(1, len(hist["loss"]) + 1)
            ax4 = sax(gs[1, 0], "Training Loss")
            ax4.plot(er, hist["loss"],     color=T["accent"],  lw=2, label="Train")
            ax4.plot(er, hist["val_loss"], color=T["accent2"], lw=2, label="Val", linestyle="--")
            ax4.set_xlabel("Epoch", color=T["text2"], fontsize=8)
            ax4.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=8, edgecolor=T["border"])

            ax5 = sax(gs[1, 1], "Training Accuracy")
            ax5.plot(er, hist["accuracy"],     color=T["success"], lw=2, label="Train")
            ax5.plot(er, hist["val_accuracy"], color=T["warning"], lw=2, label="Val", linestyle="--")
            ax5.set_xlabel("Epoch", color=T["text2"], fontsize=8)
            ax5.set_ylim(0, 1.05)
            ax5.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=8, edgecolor=T["border"])

        ax6 = sax(gs[1, 2], "Prediction Score Distribution")
        ax6.hist(yp[yt == 0], bins=16, alpha=0.75, color=T["success"],
                 label="Human", density=True, edgecolor="none")
        ax6.hist(yp[yt == 1], bins=16, alpha=0.75, color=T["danger"],
                 label="AI", density=True, edgecolor="none")
        ax6.axvline(0.5, color=T["text2"], linestyle="--", lw=1.5, label="Threshold")
        ax6.set_xlabel("P(AI-Generated)", color=T["text2"], fontsize=8)
        ax6.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=8, edgecolor=T["border"])

        self._rfig.tight_layout(pad=1.8)
        self._rcanvas.draw()

    def _compare(self):
        if not self.df or not self.tokenizer:
            messagebox.showwarning("No Data", "Train a model first."); return
        threading.Thread(target=self._compare_worker, daemon=True).start()

    def _compare_worker(self):
        # trains all 4 architectures fresh and plots them side by side
        T = self._T
        X, y = self.df["clean"].values, self.df["label"].values
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30,
                                                  random_state=SEED, stratify=y)
        Xv, Xte, yv, yte = train_test_split(Xtmp, ytmp, test_size=0.50,
                                              random_state=SEED, stratify=ytmp)

        def enc(t):
            return pad_sequences(self.tokenizer.texts_to_sequences(t),
                                 maxlen=MAX_LEN, padding="post", truncating="post")

        Xtr_e, Xv_e, Xte_e = enc(Xtr), enc(Xv), enc(Xte)
        cwa = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
        cw  = {i: w for i, w in enumerate(cwa)}
        results = {}

        for name, builder in MODELS.items():
            self._log(f"\n▶  {name}")
            self._stat(f"Comparing: {name}…")
            m = builder(VOCAB_SIZE, EMBED_DIM, MAX_LEN)
            m.compile(optimizer="adam",
                      loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
                      metrics=["accuracy"])
            m.fit(Xtr_e, ytr, validation_data=(Xv_e, yv), epochs=20, batch_size=32,
                  class_weight=cw,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=5,
                                           restore_best_weights=True, verbose=0)],
                  verbose=0)
            yp = m.predict(Xte_e, verbose=0).flatten()
            yc = (yp >= 0.5).astype(int)
            results[name] = {
                "Accuracy":  round(accuracy_score(yte, yc), 4),
                "Precision": round(precision_score(yte, yc, zero_division=0), 4),
                "Recall":    round(recall_score(yte, yc, zero_division=0), 4),
                "F1":        round(f1_score(yte, yc, zero_division=0), 4),
                "AUC":       round(roc_auc_score(yte, yp), 4),
            }
            r = results[name]
            self._log(f"  ✓  Acc:{r['Accuracy']:.3f}  F1:{r['F1']:.3f}  AUC:{r['AUC']:.3f}")

        rdf = pd.DataFrame(results).T
        self._log("\n" + rdf.to_string())
        rdf.to_csv("model_comparison.csv")
        self._stat("Comparison done  ·  Saved model_comparison.csv")
        self.after(0, lambda: self._draw_compare(rdf))

    def _draw_compare(self, rdf):
        T = self._T
        self._rfig.clf()
        self._rfig.patch.set_facecolor(T["plot_bg"])
        ax = self._rfig.add_subplot(111)
        ax.set_facecolor(T["plot_bg"])
        short = ["CNN", "BiLSTM", "CNN+BiGRU", "BiLSTM+Attn"]
        mets  = list(rdf.columns)
        cols  = [T["accent"], T["accent2"], T["success"], T["warning"], "#ec4899"]
        x = np.arange(len(rdf))
        w = 0.15
        for i, (met, col) in enumerate(zip(mets, cols)):
            bars = ax.bar(x + i * w, rdf[met], w, label=met, color=col, alpha=0.88, edgecolor="none")
            for bar, val in zip(bars, rdf[met]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom",
                        color=T["text"], fontsize=6.5, rotation=45)
        ax.set_xticks(x + w * 2)
        ax.set_xticklabels(short, color=T["text"], fontsize=10)
        ax.set_ylim(0, 1.2)
        ax.set_ylabel("Score", color=T["text2"], fontsize=9)
        ax.tick_params(colors=T["text2"])
        for sp in ax.spines.values(): sp.set_color(T["border"])
        ax.grid(True, color=T["plot_grid"], axis="y", linewidth=0.8, alpha=0.5)
        ax.legend(facecolor=T["plot_bg"], labelcolor=T["text2"], fontsize=9,
                  edgecolor=T["border"], loc="lower right")
        ax.set_title("All Models — Metric Comparison",
                     color=T["text"], fontsize=13, fontweight="bold", pad=12)
        self._rfig.tight_layout(pad=2)
        self._rcanvas.draw()
        self._mbox.config(state="normal")
        self._mbox.delete("1.0", "end")
        self._mbox.insert("end", "MODEL COMPARISON\n" + "─" * 65 + "\n" +
                           rdf.to_string() + "\n\nSaved → model_comparison.csv")
        self._mbox.config(state="disabled")

    # ------------------------------------------------------------------ session save/load

    def _save_keras_session(self, model_name="unknown"):
        try:
            import json as _json
            self.model.save(os.path.join(SAVE_DIR, "keras_model.keras"))
            open(os.path.join(SAVE_DIR, "tokenizer.json"), "w").write(self.tokenizer.to_json())
            _json.dump(self._train_hist,
                       open(os.path.join(SAVE_DIR, "train_history.json"), "w"), indent=2)
            np.savez(os.path.join(SAVE_DIR, "test_data.npz"), Xte=self.Xte, yte=self.yte)
            _json.dump({"model_name": model_name,
                        "human_path": self.v_human.get(),
                        "ai_path":    self.v_ai.get()},
                       open(os.path.join(SAVE_DIR, "keras_config.json"), "w"), indent=2)
            self._log(f"💾  Session saved to {SAVE_DIR}/")
            self._stat(f"Session saved  ·  {SAVE_DIR}/keras_model.keras")
        except Exception as ex:
            self._log(f"⚠  Save failed: {ex}")

    def _load_keras_session(self):
        try:
            import json as _json
            model_path = os.path.join(SAVE_DIR, "keras_model.keras")
            tok_path   = os.path.join(SAVE_DIR, "tokenizer.json")
            hist_path  = os.path.join(SAVE_DIR, "train_history.json")
            data_path  = os.path.join(SAVE_DIR, "test_data.npz")
            cfg_path   = os.path.join(SAVE_DIR, "keras_config.json")

            missing = [p for p in [model_path, tok_path, hist_path, data_path]
                       if not os.path.exists(p)]
            if missing:
                messagebox.showinfo("No Saved Session",
                    f"No saved Keras session found in '{SAVE_DIR}/'.\n"
                    "Train a model first — it auto-saves on completion.")
                return

            self._stat("Loading saved session…")
            self.model = tf.keras.models.load_model(model_path)
            from tensorflow.keras.preprocessing.text import tokenizer_from_json
            self.tokenizer   = tokenizer_from_json(open(tok_path).read())
            self._train_hist = _json.load(open(hist_path))
            data = np.load(data_path)
            self.Xte, self.yte = data["Xte"], data["yte"]

            if os.path.exists(cfg_path):
                cfg = _json.load(open(cfg_path))
                if cfg.get("human_path"): self.v_human.set(cfg["human_path"])
                if cfg.get("ai_path"):    self.v_ai.set(cfg["ai_path"])
                if cfg.get("model_name"):
                    for k in MODELS:
                        if cfg["model_name"] in k:
                            self.v_model.set(k); break
                    self.after(0, lambda: self._mbadge.config(
                        text=cfg.get("model_name", "loaded")))

            try:
                if os.path.exists(self.v_human.get()):
                    self.human_meta = parse_meta(self.v_human.get())
                if os.path.exists(self.v_ai.get()):
                    self.ai_meta = parse_meta(self.v_ai.get())
                self.after(0, self._refresh_list)
            except Exception:
                pass

            p = self.model.count_params()
            self._stat(f"Session restored  ·  {self.model.name}  ·  {p:,} params")
            messagebox.showinfo("Session Loaded",
                f"Keras model restored from {SAVE_DIR}/\n"
                f"Architecture: {self.model.name}\n"
                f"Parameters:   {p:,}\n\n"
                "Go to Results & Plots → Generate Report to see metrics.")
        except Exception as ex:
            import traceback
            messagebox.showerror("Load Failed", f"{ex}\n\n{traceback.format_exc()[:400]}")

    def _try_restore_session(self):
        # silently reload a previous keras session on startup
        try:
            import json as _json
            required = ["keras_model.keras", "tokenizer.json", "train_history.json", "test_data.npz"]
            if not all(os.path.exists(os.path.join(SAVE_DIR, f)) for f in required):
                self._try_restore_llama()
                return
            self.model = tf.keras.models.load_model(os.path.join(SAVE_DIR, "keras_model.keras"))
            from tensorflow.keras.preprocessing.text import tokenizer_from_json
            self.tokenizer   = tokenizer_from_json(
                open(os.path.join(SAVE_DIR, "tokenizer.json")).read())
            self._train_hist = _json.load(open(os.path.join(SAVE_DIR, "train_history.json")))
            data = np.load(os.path.join(SAVE_DIR, "test_data.npz"))
            self.Xte, self.yte = data["Xte"], data["yte"]
            cfg_path = os.path.join(SAVE_DIR, "keras_config.json")
            if os.path.exists(cfg_path):
                cfg = _json.load(open(cfg_path))
                if cfg.get("human_path"): self.v_human.set(cfg["human_path"])
                if cfg.get("ai_path"):    self.v_ai.set(cfg["ai_path"])
            p  = self.model.count_params()
            nm = self.model.name
            self._stat(f"✓  Previous session restored  ·  {nm}  ·  {p:,} params")
            self._mbadge.config(text=f"{nm}  ·  {p:,} params")
            try:
                if os.path.exists(self.v_human.get()):
                    self.human_meta = parse_meta(self.v_human.get())
                if os.path.exists(self.v_ai.get()):
                    self.ai_meta = parse_meta(self.v_ai.get())
                self.after(0, self._refresh_list)
            except Exception:
                pass
        except Exception:
            pass
        self._try_restore_llama()

    def _try_restore_llama(self):
        meta_path = os.path.join(SAVE_DIR, "llama_meta.json")
        peft_dir  = os.path.join(SAVE_DIR, "llama_peft")
        tok_dir   = os.path.join(SAVE_DIR, "llama_tokenizer")
        if not all(os.path.exists(p) for p in [meta_path, peft_dir, tok_dir]):
            return
        try:
            import json as _json
            meta = _json.load(open(meta_path))
            self.after(0, self._update_llama_metrics,
                       meta["acc"], meta["prec"], meta["rec"], meta["f1"], meta["auc"])
            if "train_losses" in meta and "val_losses" in meta:
                ep = len(meta["train_losses"])
                self.after(200, self._update_llama_plot,
                           ep, meta["train_losses"], meta["val_losses"])
            self._stat(f"✓  LLaMA session also restored  (Acc:{meta['acc']:.1%})")
            threading.Thread(target=self._load_llama_for_inference,
                             args=(meta,), daemon=True).start()
        except Exception:
            pass

    # ------------------------------------------------------------------ llama training

    def _llama_log(self, msg):
        def _do():
            self._llama_logbox.config(state="normal")
            self._llama_logbox.insert("end", msg + "\n")
            self._llama_logbox.see("end")
            self._llama_logbox.config(state="disabled")
        self.after(0, _do)

    def _llama_start(self):
        hp, ap = self.v_human.get(), self.v_ai.get()
        if not hp or not ap:
            messagebox.showerror("Missing Files", "Set both dataset paths first."); return
        if not os.path.exists(hp) or not os.path.exists(ap):
            messagebox.showerror("File Not Found", "One or both paths do not exist."); return

        token     = self.v_llama_token.get().strip()
        model_key = self.v_llama_model.get()
        if not token and "meta-llama" in LLAMA_MODEL_OPTIONS.get(model_key, ""):
            if not messagebox.askyesno("No Token",
                "meta-llama models require a HuggingFace token.\n\n"
                "TinyLlama works without a token.\n\n"
                "Continue anyway? (only works if model is already cached locally)"):
                return

        self._llama_trained = False
        self._llama_hist    = {}
        self._llama_queue   = multiprocessing.Queue()
        self._llama_stop_ev = multiprocessing.Event()

        df, nh, na = load_ds(hp, ap)
        self._llama_log(f"✓  Dataset loaded: Human={nh}  AI={na}")

        cfg = {
            "model_id":   LLAMA_MODEL_OPTIONS[model_key],
            "hf_token":   token,
            "n_epochs":   self.v_llama_epochs.get(),
            "batch_size": self.v_llama_batch.get(),
            "lr":         float(self.v_llama_lr.get()),
            "lora_r":     self.v_llama_r.get(),
            "lora_alpha": self.v_llama_alpha.get(),
            "max_len":    self.v_llama_maxlen.get(),
            "save_dir":   SAVE_DIR,
            "texts":      df["text"].tolist(),
            "labels":     df["label"].tolist(),
            "seed":       SEED,
        }

        self._llama_process = multiprocessing.Process(
            target=llama_worker_fn,
            args=(self._llama_queue, self._llama_stop_ev, cfg),
            daemon=True)
        self._llama_process.start()

        self._llama_train_btn.config(state="disabled")
        self._llama_stop_btn.config(state="normal")
        self._stat("LLaMA — downloading / loading model weights…")
        self.after(300, self._poll_llama_queue)

    def _llama_stop_train(self):
        # terminate() is instant — no waiting for graceful shutdown
        if self._llama_process and self._llama_process.is_alive():
            if self._llama_stop_ev:
                self._llama_stop_ev.set()
            self._llama_process.terminate()
            self._llama_process.join(timeout=3)
        self._llama_log("⬛  Training stopped.")
        self._stat("LLaMA training stopped.")
        self._llama_train_btn.config(state="normal")
        self._llama_stop_btn.config(state="disabled")

    def _poll_llama_queue(self):
        # drain the inter-process queue every 300ms and update the UI
        try:
            while not self._llama_queue.empty():
                kind, data = self._llama_queue.get_nowait()
                if kind == "log":
                    self._llama_log(data)
                    self._stat(data[:80])
                elif kind == "progress":
                    ep, tl, vl = data
                    self._llama_hist = {"loss": tl, "val_loss": vl}
                    self.after(0, self._update_llama_plot, ep, tl, vl)
                elif kind == "done":
                    self._handle_llama_done(data)
                    return
                elif kind == "stopped":
                    self._llama_train_btn.config(state="normal")
                    self._llama_stop_btn.config(state="disabled")
                    return
                elif kind == "error":
                    self._llama_log(f"\n❌  {data}")
                    self._stat("LLaMA training error — check log")
                    self._llama_train_btn.config(state="normal")
                    self._llama_stop_btn.config(state="disabled")
                    return
        except Exception:
            pass

        if self._llama_process and self._llama_process.is_alive():
            self.after(300, self._poll_llama_queue)
        else:
            self._llama_train_btn.config(state="normal")
            self._llama_stop_btn.config(state="disabled")

    def _handle_llama_done(self, meta):
        acc = meta["acc"]; prec = meta["prec"]; rec = meta["rec"]
        f1  = meta["f1"];  auc  = meta["auc"]
        self._stat(f"LLaMA done  ·  Acc:{acc:.1%}  AUC:{auc:.4f}")
        self._update_llama_metrics(acc, prec, rec, f1, auc)
        self._llama_train_btn.config(state="normal")
        self._llama_stop_btn.config(state="disabled")
        threading.Thread(target=self._load_llama_for_inference,
                         args=(meta,), daemon=True).start()

    def _load_llama_for_inference(self, meta):
        # reload the peft model into RAM so the classify box works
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            from peft import PeftModel
            self._llama_log("🔄  Loading fine-tuned model for inference…")
            model_id = meta["model_id"]
            hf_token = self.v_llama_token.get().strip() or None
            peft_dir = os.path.join(SAVE_DIR, "llama_peft")
            tok_dir  = os.path.join(SAVE_DIR, "llama_tokenizer")
            tok  = AutoTokenizer.from_pretrained(tok_dir)
            if tok.pad_token is None: tok.pad_token = tok.eos_token
            base = AutoModelForSequenceClassification.from_pretrained(
                model_id, num_labels=2, token=hf_token,
                trust_remote_code=True, torch_dtype=torch.float32)
            base.config.pad_token_id = tok.pad_token_id
            model = PeftModel.from_pretrained(base, peft_dir)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            model.eval()
            self.llama_model     = model
            self.llama_tokenizer = tok
            self.llama_trained   = True
            self._llama_device   = device
            self._llama_max_len  = meta["max_len"]
            self.after(0, lambda: self._llama_analyse_btn.config(state="normal"))
            self._llama_log("✓  Model ready for inference  (Classify With Trained LLaMA)")
        except Exception as ex:
            self._llama_log(f"⚠  Could not load model for inference: {ex}")

    def _update_llama_plot(self, epoch, train_losses, val_losses):
        T  = self._T
        ax = self._lax
        ax.clear()
        self._sfig(self._lfig, [ax])
        er = range(1, epoch + 1)
        ax.plot(er, train_losses, color=T["accent"],  lw=2.5, label="Train loss")
        ax.plot(er, val_losses,   color=T["accent2"], lw=2.5, label="Val loss", linestyle="--")
        ax.set_title("LLaMA LoRA — Training Loss",
                     color=T["text"], fontsize=10, fontweight="bold", pad=6)
        ax.set_xlabel("Epoch", color=T["text2"], fontsize=9)
        ax.set_ylabel("Cross-Entropy Loss", color=T["text2"], fontsize=9)
        ax.legend(facecolor=T["plot_bg"], labelcolor=T["text2"],
                  fontsize=9, edgecolor=T["border"])
        self._lfig.tight_layout(pad=1.5)
        self._lcanvas.draw()
        self._llama_ep_lbl.config(
            text=f"Epoch {epoch}  ·  train={train_losses[-1]:.4f}  val={val_losses[-1]:.4f}")

    def _update_llama_metrics(self, acc, prec, rec, f1, auc):
        T = self._T
        for k, v in {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc}.items():
            self._llama_met_labels[k].config(text=f"{v:.3f}", fg=T["success"])

    def _llama_analyse(self):
        if not self.llama_trained or self.llama_model is None:
            messagebox.showwarning("Not Trained", "Fine-tune a LLaMA model first."); return

        import torch
        text = self._llama_ebox.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty", "Enter an email to classify."); return

        T       = self._T
        max_len = getattr(self, "_llama_max_len", self.v_llama_maxlen.get())
        enc = self.llama_tokenizer(
            text, padding="max_length", truncation=True,
            max_length=max_len, return_tensors="pt")
        enc = {k: v.to(self._llama_device) for k, v in enc.items()}

        self.llama_model.eval()
        with torch.no_grad():
            out   = self.llama_model(**enc)
            probs = torch.softmax(out.logits, dim=-1)[0].cpu().tolist()
            pred  = int(torch.argmax(out.logits, dim=-1).item())

        is_ai = (pred == 1)
        conf  = probs[pred]
        label = "🤖  AI-Generated" if is_ai else "🧑  Human Written"
        col   = T["danger"] if is_ai else T["success"]
        self._llama_verdict.config(text=f"{label}   ({conf:.1%} confidence)", fg=col)