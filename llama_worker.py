# this whole module runs in a child Process — keep all imports local to the function
# so multiprocessing can pickle it cleanly on Windows (spawn start method)

def llama_worker_fn(queue, stop_event, cfg):
    """
    Fine-tunes a LLaMA model via LoRA in an isolated Process.
    Sends messages back to the UI through queue:
      ("log",      str)           — text for the log box
      ("progress", (ep, tl, vl)) — epoch losses for the live plot
      ("done",     dict)          — final metrics + save paths
      ("stopped",  None)          — user hit stop
      ("error",    str)           — full traceback on failure
    """
    import os, traceback
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

    def log(msg):  queue.put(("log",      msg))
    def prog(*a):  queue.put(("progress", a))

    try:
        import numpy as np
        import torch
        from torch.utils.data import Dataset, DataLoader
        from transformers import (AutoTokenizer,
                                  AutoModelForSequenceClassification,
                                  get_linear_schedule_with_warmup)
        from peft import LoraConfig, get_peft_model, TaskType
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                     f1_score, roc_auc_score, classification_report)

        model_id   = cfg["model_id"]
        hf_token   = cfg["hf_token"] or None
        n_epochs   = cfg["n_epochs"]
        batch_size = cfg["batch_size"]
        lr         = cfg["lr"]
        lora_r     = cfg["lora_r"]
        lora_alpha = cfg["lora_alpha"]
        max_len    = cfg["max_len"]
        save_dir   = cfg["save_dir"]
        texts      = cfg["texts"]
        labels     = cfg["labels"]
        seed       = cfg["seed"]

        np.random.seed(seed)
        torch.manual_seed(seed)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"📟  Device: {device.upper()}")

        # same 70/15/15 split as the keras side
        Xtr, Xtmp, ytr, ytmp = train_test_split(
            texts, labels, test_size=0.30, random_state=seed, stratify=labels)
        Xv, Xte, yv, yte = train_test_split(
            Xtmp, ytmp, test_size=0.50, random_state=seed, stratify=ytmp)
        log(f"✓  Train:{len(Xtr)}  Val:{len(Xv)}  Test:{len(Xte)}")

        if stop_event.is_set():
            log("⬛  Stopped."); return

        log(f"⬇  Loading tokenizer: {model_id}")
        tok = AutoTokenizer.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        log("✓  Tokenizer loaded")

        if stop_event.is_set():
            log("⬛  Stopped."); return

        def tokenize(lst):
            return tok(lst, padding="max_length", truncation=True,
                       max_length=max_len, return_tensors=None)

        enc_tr = tokenize(Xtr)
        enc_v  = tokenize(Xv)
        enc_te = tokenize(Xte)

        class _DS(Dataset):
            def __init__(self, enc, lbs):
                self.enc = enc
                self.lbs = lbs
            def __len__(self):
                return len(self.lbs)
            def __getitem__(self, i):
                it = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
                it["labels"] = torch.tensor(self.lbs[i], dtype=torch.long)
                return it

        dl_tr = DataLoader(_DS(enc_tr, ytr), batch_size=batch_size, shuffle=True)
        dl_v  = DataLoader(_DS(enc_v,  yv),  batch_size=batch_size)
        dl_te = DataLoader(_DS(enc_te, yte), batch_size=batch_size)

        log(f"⬇  Loading model weights: {model_id}")
        log("   (first download can take a while — progress shows in the terminal)")
        base = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=2, token=hf_token,
            trust_remote_code=True, torch_dtype=torch.float32)
        base.config.pad_token_id = tok.pad_token_id
        n_params = sum(p.numel() for p in base.parameters())
        log(f"✓  Model loaded  ({n_params:,} params)")

        if stop_event.is_set():
            log("⬛  Stopped."); return

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha,
            lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "v_proj"])
        model = get_peft_model(base, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in model.parameters())
        log(f"✓  LoRA  r={lora_r}  alpha={lora_alpha}  "
            f"trainable={trainable:,}/{total:,} ({100*trainable/total:.2f}%)")
        model.to(device)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=0.01)
        total_steps  = len(dl_tr) * n_epochs
        warmup_steps = max(1, total_steps // 10)
        scheduler    = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        loss_fn = torch.nn.CrossEntropyLoss()

        log(f"\n🦙  Fine-tuning  ·  epochs={n_epochs}  batch={batch_size}  lr={lr}\n")

        train_losses, val_losses = [], []

        for epoch in range(1, n_epochs + 1):
            if stop_event.is_set():
                log("⬛  Stopped by user."); break

            model.train()
            ep_loss, n_b = 0.0, 0
            for batch in dl_tr:
                if stop_event.is_set(): break
                ids  = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                lbls = batch["labels"].to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(input_ids=ids, attention_mask=mask).logits, lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ep_loss += loss.item()
                n_b += 1

            if stop_event.is_set(): break

            avg_tr = ep_loss / max(n_b, 1)

            model.eval()
            vl_sum, vl_n = 0.0, 0
            with torch.no_grad():
                for batch in dl_v:
                    ids  = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    lbls = batch["labels"].to(device)
                    vl_sum += loss_fn(model(input_ids=ids, attention_mask=mask).logits, lbls).item()
                    vl_n   += 1
            avg_vl = vl_sum / max(vl_n, 1)

            train_losses.append(avg_tr)
            val_losses.append(avg_vl)
            log(f"  Epoch {epoch}/{n_epochs}  train_loss={avg_tr:.4f}  val_loss={avg_vl:.4f}")
            prog(epoch, list(train_losses), list(val_losses))

        if not stop_event.is_set():
            log("\n📊  Evaluating on test set…")
            model.eval()
            all_preds, all_probs, all_lbls = [], [], []
            with torch.no_grad():
                for batch in dl_te:
                    ids    = batch["input_ids"].to(device)
                    mask   = batch["attention_mask"].to(device)
                    logits = model(input_ids=ids, attention_mask=mask).logits
                    probs  = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                    preds  = logits.argmax(dim=-1).cpu().tolist()
                    all_probs.extend(probs)
                    all_preds.extend(preds)
                    all_lbls.extend(batch["labels"].tolist())

            all_preds = np.array(all_preds)
            all_probs = np.array(all_probs)
            all_lbls  = np.array(all_lbls)

            acc  = float(accuracy_score(all_lbls, all_preds))
            prec = float(precision_score(all_lbls, all_preds, zero_division=0))
            rec  = float(recall_score(all_lbls, all_preds, zero_division=0))
            f1   = float(f1_score(all_lbls, all_preds, zero_division=0))
            auc  = float(roc_auc_score(all_lbls, all_probs))
            rep  = classification_report(all_lbls, all_preds, target_names=["Human", "AI-Generated"])
            log(f"\n✅  Fine-tuning complete!\n{'─'*55}\n{rep}\nAUC-ROC: {auc:.4f}")

            peft_dir = os.path.join(save_dir, "llama_peft")
            tok_dir  = os.path.join(save_dir, "llama_tokenizer")
            model.save_pretrained(peft_dir)
            tok.save_pretrained(tok_dir)
            import json
            meta = {
                "acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc,
                "max_len": max_len, "model_id": model_id,
                "train_losses": train_losses, "val_losses": val_losses,
            }
            json.dump(meta, open(os.path.join(save_dir, "llama_meta.json"), "w"), indent=2)
            log(f"💾  Model saved to {save_dir}/llama_peft/")
            queue.put(("done", meta))
        else:
            queue.put(("stopped", None))

    except Exception:
        queue.put(("error", traceback.format_exc()))