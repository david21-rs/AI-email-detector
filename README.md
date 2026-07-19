# AI Email Detector

A desktop app for classifying emails as human-written or AI-generated. It compares two very different approaches to the same problem side by side: four deep learning architectures trained from scratch in Keras, and LoRA fine-tuning of LLaMA/TinyLlama models through HuggingFace.

Built for the Introduction to Deep Learning coursework.

## Features

- **Train** — pick one of four architectures, set epochs and batch size, and watch live loss/accuracy plots update as training runs
- **Analyse** — browse the loaded dataset or paste any email, and get a verdict with a confidence score. Keras predictions use MC Dropout (10 stochastic forward passes) for a lightweight uncertainty estimate
- **Results** — confusion matrix, ROC curve, metric bar chart, and prediction-score distribution for the current model, plus a **Compare All 4 Models** button that trains all four architectures back to back and plots them against each other
- **LLaMA Fine-Tune** — fine-tune TinyLlama or Llama 3.x with LoRA, with configurable rank/alpha, learning rate, and max sequence length. Training runs in a background process so the UI never freezes, with live loss curves and a stop button that terminates immediately
- Session save/load for trained Keras models, and a dark/light theme toggle

## Architectures

| Model | Description |
|---|---|
| CNN · Multi-Scale | Parallel Conv1D branches (kernel sizes 3, 4, 5) → global max pooling → dense head |
| BiLSTM · Stacked | Two stacked bidirectional LSTM layers → dense head |
| CNN + BiGRU · Hybrid | Two Conv1D layers feeding into a bidirectional GRU |
| BiLSTM + Attention · Best | Bidirectional LSTM layers → multi-head attention with a residual connection → pooled dense head. Best-performing of the four in testing |

LLaMA-side models are fine-tuned with LoRA adapters on the attention projection layers (`q_proj`, `v_proj`) via HuggingFace `transformers` + `peft`. TinyLlama 1.1B works without a HuggingFace token; the Llama 3.1/3.2 options require one.

## Project structure

```
main.py           entry point, launches the Tk app
app.py            the full GUI: sidebar, tabs, training, analysis, results, plots
models.py         the four Keras model builders + a live-plotting training callback
llama_worker.py   the LoRA fine-tuning routine, run in an isolated child process
data_utils.py     dataset parsing and text cleaning
config.py         theme colours, hyperparameter defaults, LLaMA model options
```

## Dataset format

Both classifiers expect a plain text file where each email is a numbered entry:

```
1. sender@example.com: Email body text goes here...

2. sender@example.com: Next email body...
```

`1000_formatted_ai_emails.txt` and `1000_formatted_human_emails_clean.txt` are included as example data (human emails drawn from the Enron corpus). Swap in your own files with the same format via the Browse buttons.

## Installation

```bash
pip install tensorflow torch transformers peft accelerate \
            scikit-learn pandas numpy matplotlib seaborn
```

The LLaMA tab is optional: if `torch`/`transformers`/`peft` aren't installed, that tab shows install instructions instead of failing.

## Usage

```bash
python main.py
```

1. **Train tab** — browse to your human and AI email files, pick an architecture, set epochs/batch size, and click Train.
2. **Analyse tab** — pick a loaded email from the browser or paste your own, then click Analyse.
3. **Results tab** — click Generate Report for the current model, or Compare All 4 Models to train and benchmark all four architectures at once (also saved to `model_comparison.csv`).
4. **LLaMA tab** — uses the same dataset files, pick a base model, set LoRA hyperparameters, add a HuggingFace token if needed, and click Train.

## How it works

- Text is lowercased, stripped of URLs, and cleaned before tokenizing.
- Data is split 70/15/15 into train/validation/test, stratified by label and seeded for reproducibility.
- The Keras tokenizer is fit on the training split only (vocab capped at 10k words), with sequences padded/truncated to a fixed length.
- Class weights are balanced automatically, and training uses early stopping plus learning-rate reduction on plateau.
- The LLaMA path tokenizes the same data, wraps a HuggingFace sequence classification model in a LoRA adapter, and trains with a linear warmup schedule, reporting accuracy, precision, recall, F1, and ROC-AUC on a held-out test set.
- LLaMA training runs in a separate process and streams log lines, live loss curves, and final metrics back to the UI through a queue, so the interface stays responsive during long fine-tuning runs.

## Notes

- Trained models, tokenizers, and metrics save to `ai_detector_saves/`.
- `main.py` calls `multiprocessing.freeze_support()` for compatibility with Windows' spawn start method, which the LLaMA worker relies on.
