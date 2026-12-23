"""
Training of the networks (Section 4.5): loss, data loaders, learning-rate schedule,
early stopping and TensorFlow configuration.
"""

import itertools
import time

import keras
import numpy as np
import tensorflow as tf

from src import protocol as P
from src.config import REFERENCE_N_A, TRAINING
from src.models import create_model


def setup_tensorflow():
    """
    Double precision, as in the paper, and incremental allocation of the GPU memory, so
    that several processes can share one GPU. It must be called before any other
    TensorFlow operation.
    """
    keras.backend.set_floatx('float64')
    tf.get_logger().setLevel('ERROR')           # no warnings about graph retracing
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f'TensorFlow {tf.__version__}, Keras {keras.__version__}, '
          f'{len(gpus)} GPU(s)' + ('' if gpus else ': running on the CPU'), flush=True)


def masked_mse(y_true, y_pred):
    """Mean squared error over the targets; NaN targets are padding (ignored)."""
    is_target = tf.math.is_finite(y_true)
    y_true = tf.where(is_target, y_true, tf.zeros_like(y_true))
    squared = tf.where(is_target, (y_pred - y_true) ** 2, tf.zeros_like(y_pred))
    return tf.reduce_sum(squared) / tf.reduce_sum(tf.cast(is_target, y_pred.dtype))


# =============================================================================
# Data loaders
# =============================================================================

class TrainingBatches(keras.utils.PyDataset):
    """Random time steps and active sets, redrawn at the end of every epoch."""

    def __init__(self, prep, seed):
        super().__init__()
        self.prep = prep
        self.rng = np.random.default_rng(seed)
        self.on_epoch_end()

    def on_epoch_end(self):
        p = self.prep
        self.batches = P.epoch_samples(p.partition.train, p.arr_train.O[p.var], p.n_range, p.cfg,
                                       self.rng, TRAINING['batch_size'])

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        p = self.prep
        return P.build_batch(p.arr_train, p.cal, p.var, *self.batches[i], p.n_sites)[:2]


class ValidationBatches(keras.utils.PyDataset):
    """Stored validation masks. All the samples of a batch have the same n_a."""

    def __init__(self, prep, batch_size=1024):
        super().__init__()
        self.prep = prep
        windows, by_n_a = prep.windows['val'], []
        for masks in prep.masks['val'].values():
            w, r, t = P.expand_masks(windows, masks)
            by_n_a.append([(t[i:i + batch_size], masks[w, r][i:i + batch_size])
                           for i in range(0, len(t), batch_size)])
        # The values of n_a alternate, because Keras infers from the first batches
        # which dimensions of the inputs are variable
        self.batches = [b for group in itertools.zip_longest(*by_n_a) for b in group
                        if b is not None]

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        p = self.prep
        return P.build_batch(p.arr_train, p.cal, p.var, *self.batches[i], p.n_sites)[:2]


# =============================================================================
# Learning-rate reduction and early stopping
# =============================================================================

class PlateauSchedule(keras.callbacks.Callback):
    """
    Learning-rate reduction and early stopping on the validation loss, with a relative
    improvement threshold. The callbacks of Keras only accept absolute thresholds,
    which would act differently on each variable (degC^2, %^2 or ppm^2).
    """

    def __init__(self, initial_rate):
        super().__init__()
        self.min_rate = initial_rate * TRAINING['lr_min_ratio']
        self.best = np.inf
        self.epochs_since_best = 0           # counter of the early stopping
        self.epochs_since_change = 0         # counter of the learning-rate reduction

    def on_epoch_end(self, epoch, logs=None):
        if logs['val_loss'] < (1 - TRAINING['rel_delta']) * self.best:
            self.best = logs['val_loss']
            self.epochs_since_best = self.epochs_since_change = 0
            return
        self.epochs_since_best += 1
        self.epochs_since_change += 1
        rate = float(self.model.optimizer.learning_rate)
        if (self.epochs_since_change >= TRAINING['lr_patience']
                and rate > self.min_rate * (1 + 1e-9)):
            self.model.optimizer.learning_rate = max(rate * TRAINING['lr_factor'], self.min_rate)
            self.epochs_since_change = 0
        if self.epochs_since_best >= TRAINING['es_patience']:
            self.model.stop_training = True


# =============================================================================
# Construction, training and prediction
# =============================================================================

def build_network(prep, architecture, seed):
    """
    Creates a network for the variable of `prep`. The normalization constants only
    depend on the training data, so that a network built with the same arguments can
    load previously stored weights.
    """
    keras.utils.set_random_seed(seed)
    model = create_model(architecture, seed)
    sample = P.normalization_sample(prep.arr_train, prep.cal, prep.var, prep.partition.train,
                                    REFERENCE_N_A, prep.n_sites)
    model.fit_normalization(sample)
    rate = TRAINING['learning_rate'][architecture.split('-')[1]]
    model.compile(optimizer=keras.optimizers.Adam(rate), loss=masked_mse, jit_compile=False)
    model({k: tf.constant(v[:8]) for k, v in sample.items()})       # creates the weights
    return model


def train_network(model, prep, architecture, seed, weights_path, max_epochs):
    """
    Trains the network until the early stopping or `max_epochs`, and restores the weights
    with the lowest validation loss, stored in `weights_path`. Returns the loss
    history (dict of lists) and the training time (s).
    """
    rate = TRAINING['learning_rate'][architecture.split('-')[1]]
    start = time.perf_counter()
    history = model.fit(
        TrainingBatches(prep, seed), validation_data=ValidationBatches(prep), epochs=max_epochs,
        callbacks=[keras.callbacks.ModelCheckpoint(weights_path, monitor='val_loss', mode='min',
                                                   save_best_only=True, save_weights_only=True),
                   PlateauSchedule(rate)],
        verbose=0)
    elapsed = time.perf_counter() - start
    model.load_weights(weights_path)
    return history.history, elapsed


def network_predictor(model):
    """Function predict(x, context) -> (B, K) array, as required by src/evaluation.py."""
    call = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    return lambda x, context: call({k: tf.constant(v) for k, v in x.items()}).numpy()
