"""
Networks of the paper (Section 3): two sensor encoders x two prediction heads.

All of them compute u(x, t) = G(active readings and positions, time, weather, x) and
share the structure

    weather  -> weather encoder  -> h_w  -+
    time     -> time encoder     -> h_t  -+-> z = [h_w | h_t | h_S] -> head(z, x)
    sensors  -> sensor encoder   -> h_S  -+

  * Sensor encoders, invariant under permutations of the sensors and defined for any
    number of active sensors n_a:
      FFNNEncoder : the same network is applied to every (reading, position);
      GCNNEncoder : graph convolutions on the readings, with an adjacency that
                    decays with the distance between the sensors.
    Both end with a global mean pooling and a global max pooling, concatenated.
  * Heads:
      FCModel       : multi-layer perceptron on (z, x);
      DeepONetModel : sum_k b_k(z) psi_k(x), with a branch and a trunk network.

The normalization of the inputs (Section 4.1) is part of the model: its constants are
computed from training data by ``fit_normalization``, which must be called before
the first evaluation of the model.

Shapes: B = batch size, n_a = active sensors, K = target sites.
"""

import math

import keras
import numpy as np
import tensorflow as tf

from src.config import (DEEPONET_RANK, GCNN_LENGTH_SCALE, LAYERS, TIME_KEYS, WEATHER_KEYS)


def dense_layers(units, seed, activation='relu'):
    """List of dense layers with the He initialization."""
    return [keras.layers.Dense(n, activation=activation,
                               kernel_initializer=keras.initializers.HeUniform(seed=seed))
            for n in units]


def mean_max_pooling(h):
    """(B, n_a, d) -> (B, 2 d): mean and maximum over the active sensors."""
    return tf.concat([tf.reduce_mean(h, axis=1), tf.reduce_max(h, axis=1)], axis=-1)


# =============================================================================
# Sensor encoders
# =============================================================================

class FFNNEncoder(keras.layers.Layer):
    """Point-wise network with shared weights (Section 3.2.1)."""

    def __init__(self, seed):
        super().__init__()
        self.hidden = dense_layers(LAYERS['sensors'], seed)

    def call(self, readings, positions_norm, positions_m):
        # Features of every sensor: (normalized reading, normalized coordinates)
        h = tf.concat([readings[..., None], positions_norm], axis=-1)
        for layer in self.hidden:       # a dense layer acts on the last axis only
            h = layer(h)
        return mean_max_pooling(h)


class GCNNEncoder(keras.layers.Layer):
    """Graph convolutional network on the active sensors (Section 3.2.2)."""

    def __init__(self, seed, length_scale=GCNN_LENGTH_SCALE):
        super().__init__()
        self.hidden = dense_layers(LAYERS['sensors'], seed)
        self.length_scale = length_scale

    def propagation_matrix(self, positions_m):
        """
        D^(-1/2) A D^(-1/2), with A_ij = exp(-|x_i - x_j|^2 / l^2) and D the diagonal
        matrix of the row sums of A. The diagonal of A equals one, i.e., self-loops
        are included. Distances are Euclidean and in metres.
        """
        difference = positions_m[:, :, None, :] - positions_m[:, None, :, :]
        A = tf.exp(-tf.reduce_sum(difference ** 2, axis=-1) / self.length_scale ** 2)
        d = tf.math.rsqrt(tf.reduce_sum(A, axis=-1) + 1e-7)
        return A * d[:, :, None] * d[:, None, :]

    def call(self, readings, positions_norm, positions_m):
        P = self.propagation_matrix(positions_m)
        h = readings[..., None]          # the coordinates are not node features
        for layer in self.hidden:        # H <- relu(P H W + b)
            h = layer(tf.matmul(P, h))
        return mean_max_pooling(h)


ENCODERS = {'FFNN': FFNNEncoder, 'GCNN': GCNNEncoder}


# =============================================================================
# Complete models
# =============================================================================

class InterpolationModel(keras.Model):
    """Normalization and encoders, common to both heads."""

    def __init__(self, encoder, seed):
        super().__init__()
        self.weather_encoder = keras.Sequential(dense_layers(LAYERS['weather'], seed))
        self.time_encoder = keras.Sequential(dense_layers(LAYERS['time'], seed))
        self.sensors_encoder = ENCODERS[encoder](seed)

    def fit_normalization(self, x):
        """
        Constants of the normalization, from a sample of training inputs:
          * readings : one mean and standard deviation for all the sensors, since the
                       models are invariant to their order;
          * weather  : mean and standard deviation of every variable;
          * positions: minimum and maximum of every axis over the training sites. The
                       sensors and the targets share the same map.
        """
        self.reading_mean, self.reading_std = x['readings'].mean(), x['readings'].std()
        self.weather_mean, self.weather_std = x['weather'].mean(axis=0), x['weather'].std(axis=0)
        sites = np.concatenate([x['positions'].reshape(-1, 3), x['targets'].reshape(-1, 3)])
        self.x_min, self.x_max = sites.min(axis=0), sites.max(axis=0)

    def normalize_positions(self, positions):
        """Affine map of every axis to [-1, 1]."""
        return 2 * (positions - self.x_min) / (self.x_max - self.x_min) - 1

    def weather_features(self, weather):
        """(B, 7) -> (B, 8): z-scores; wind direction as sine and cosine."""
        columns = []
        for j, key in enumerate(WEATHER_KEYS):
            if key == 'vdir':
                angle = 2 * math.pi * weather[:, j] / 360
                columns += [tf.sin(angle), tf.cos(angle)]
            else:
                columns.append((weather[:, j] - self.weather_mean[j]) / self.weather_std[j])
        return tf.stack(columns, axis=-1)

    @staticmethod
    def time_features(time):
        """(B, 3) -> (B, 5): encoding tau(t) of the calendar time (Section 4.1.3)."""
        dayofweek, nonworking, tod = (time[:, j] for j in range(len(TIME_KEYS)))
        week, day = 2 * math.pi * dayofweek / 7, 2 * math.pi * tod / 24
        return tf.stack([tf.sin(week), tf.cos(week), nonworking, tf.sin(day), tf.cos(day)],
                        axis=-1)

    def encode(self, x):
        """Latent vector z = [h_w | h_t | h_S], (B, 2 + 1 + 10)."""
        readings = (x['readings'] - self.reading_mean) / self.reading_std
        positions = x['positions']
        return tf.concat([
            self.weather_encoder(self.weather_features(x['weather'])),
            self.time_encoder(self.time_features(x['time'])),
            self.sensors_encoder(readings, self.normalize_positions(positions), positions)],
            axis=-1)


class FCModel(InterpolationModel):
    """Fully connected head: u(x, t) = MLP(z, x) (Section 3.3)."""

    def __init__(self, encoder, seed):
        super().__init__(encoder, seed)
        self.fc = keras.Sequential(dense_layers(LAYERS['fc'], seed)
                                   + dense_layers((1,), seed, activation='linear'))

    def call(self, x):
        z, targets = self.encode(x), self.normalize_positions(x['targets'])
        # The latent vector is repeated for each of the K targets: (B, K, 13)
        z = tf.repeat(z[:, None, :], tf.shape(targets)[1], axis=1)
        return self.fc(tf.concat([z, targets], axis=-1))[..., 0]          # (B, K)


class DeepONetModel(InterpolationModel):
    """DeepONet head: u(x, t) = sum_k b_k(z) psi_k(x), k = 1..p (Section 3.3)."""

    def __init__(self, encoder, seed):
        super().__init__(encoder, seed)
        self.branch = keras.Sequential(dense_layers(LAYERS['branch'], seed)
                                       + dense_layers((DEEPONET_RANK,), seed, activation='linear'))
        self.trunk = keras.Sequential(dense_layers(LAYERS['trunk'], seed)
                                      + dense_layers((DEEPONET_RANK,), seed))

    def call(self, x):
        b = self.branch(self.encode(x))                                   # (B, p)
        psi = self.trunk(self.normalize_positions(x['targets']))          # (B, K, p)
        return tf.einsum('bp,bkp->bk', b, psi)                            # (B, K)


HEADS = {'FC': FCModel, 'DeepONet': DeepONetModel}


def create_model(architecture, seed):
    """Model of an architecture '<head>-<encoder>', e.g. 'DeepONet-FFNN'."""
    head, encoder = architecture.split('-')
    return HEADS[head](encoder, seed)
