import numpy as np
import tensorflow as tf
from tensorflow.keras.models   import Sequential, Model
from tensorflow.keras.layers   import (Embedding, Bidirectional, LSTM, GRU,
                                        Conv1D, GlobalMaxPooling1D,
                                        GlobalAveragePooling1D, Dense, Dropout,
                                        SpatialDropout1D, Input,
                                        MultiHeadAttention, LayerNormalization,
                                        Add, Concatenate)
from tensorflow.keras.callbacks    import Callback
from tensorflow.keras.regularizers import l2
from config import SEED

np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_cnn(vocab_size, embed_dim, max_len):
    # parallel conv branches with kernel sizes 3/4/5, then concat + dense head
    inp = Input(shape=(max_len,))
    x   = Embedding(vocab_size, embed_dim)(inp)
    x   = SpatialDropout1D(0.3)(x)
    branches = [
        GlobalMaxPooling1D()(
            Conv1D(128, ks, activation="relu", padding="same",
                   kernel_regularizer=l2(1e-4))(x))
        for ks in (3, 4, 5)
    ]
    x = Concatenate()(branches)
    x = Dense(128, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.4)(x)
    x = Dense(64,  activation="relu")(x)
    x = Dropout(0.3)(x)
    return Model(inp, Dense(1, activation="sigmoid")(x), name="CNN_MultiScale")


def build_bilstm(vocab_size, embed_dim, max_len):
    return Sequential([
        Embedding(vocab_size, embed_dim),
        SpatialDropout1D(0.3),
        Bidirectional(LSTM(128, return_sequences=True,
                           dropout=0.2, recurrent_dropout=0.2,
                           kernel_regularizer=l2(1e-4))),
        Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2)),
        Dense(64,  activation="relu", kernel_regularizer=l2(1e-4)),
        Dropout(0.4),
        Dense(32,  activation="relu"),
        Dropout(0.3),
        Dense(1,   activation="sigmoid"),
    ], name="BiLSTM_Stacked")


def build_cnn_bigru(vocab_size, embed_dim, max_len):
    inp = Input(shape=(max_len,))
    x   = Embedding(vocab_size, embed_dim)(inp)
    x   = SpatialDropout1D(0.3)(x)
    x   = Conv1D(256, 5, activation="relu", padding="same", kernel_regularizer=l2(1e-4))(x)
    x   = Conv1D(128, 3, activation="relu", padding="same", kernel_regularizer=l2(1e-4))(x)
    x   = Bidirectional(GRU(64, dropout=0.2, recurrent_dropout=0.2))(x)
    x   = Dense(64, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x   = Dropout(0.4)(x)
    x   = Dense(32, activation="relu")(x)
    x   = Dropout(0.3)(x)
    return Model(inp, Dense(1, activation="sigmoid")(x), name="CNN_BiGRU_Hybrid")


def build_attention(vocab_size, embed_dim, max_len):
    # BiLSTM + multi-head attention — best results in our tests
    inp  = Input(shape=(max_len,))
    x    = Embedding(vocab_size, embed_dim)(inp)
    x    = SpatialDropout1D(0.3)(x)
    x    = Bidirectional(LSTM(128, return_sequences=True,
                               dropout=0.2, recurrent_dropout=0.2,
                               kernel_regularizer=l2(1e-4)))(x)
    x    = Bidirectional(LSTM(64, return_sequences=True,
                               dropout=0.2, recurrent_dropout=0.2))(x)
    attn = MultiHeadAttention(num_heads=4, key_dim=32)(x, x)
    x    = LayerNormalization()(Add()([x, attn]))
    x    = Concatenate()([GlobalAveragePooling1D()(x), GlobalMaxPooling1D()(x)])
    x    = Dense(128, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x    = Dropout(0.4)(x)
    x    = Dense(64,  activation="relu")(x)
    x    = Dropout(0.3)(x)
    return Model(inp, Dense(1, activation="sigmoid")(x), name="BiLSTM_Attention")


MODELS = {
    "CNN  ·  Multi-Scale":          build_cnn,
    "BiLSTM  ·  Stacked":           build_bilstm,
    "CNN + BiGRU  ·  Hybrid":       build_cnn_bigru,
    "BiLSTM + Attention  ·  Best":  build_attention,
}


class LiveCB(Callback):
    """Fires after every epoch to push metrics to the UI plot."""
    def __init__(self, update_fn, stop_ref):
        super().__init__()
        self.fn       = update_fn
        self.stop_ref = stop_ref
        self.hist     = {k: [] for k in ("loss", "val_loss", "accuracy", "val_accuracy")}

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for k in self.hist:
            self.hist[k].append(logs.get(k, 0))
        self.fn(epoch + 1, dict(self.hist))
        if self.stop_ref[0]:
            self.model.stop_training = True