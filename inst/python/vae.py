"""Supervised variational autoencoder for regression (VAEReg).

An encoder maps x to a Gaussian latent q(z|x); a decoder reconstructs x from a
sample of z; a regression head predicts y from the latent mean.

Loss (per batch):
    recon  = mean over samples and features of (x - x_hat)^2
    kl     = mean over samples of KL(q(z|x) || N(0, I))   (summed over latent dims)
    y_loss = mean of (y_std - y_hat_std)^2                (y standardised)
    total  = recon + beta_kl * kl + alpha_y * y_loss

Design choices, each fixing a defect of soilVAE <= 0.1.10:
  * The reconstruction term is a MEAN over features. It used to be a sum, so
    for p spectral bands it outweighed the regression term by roughly a factor
    of p, and the model learned to reconstruct spectra instead of predicting y.
  * The regression head reads the latent MEAN, in training and at prediction.
    Training it on a random sample of z while predicting from the mean was a
    train/inference mismatch and made the validation loss noisy.
  * y is standardised inside the model (y_mean, y_sd), so the balance of the
    loss terms no longer depends on the units of the target.
  * Validation reports y_loss, which is what early stopping should watch.
  * The class is serialisable: get_config() and a registered name, so a fitted
    model can be saved and loaded.
  * Optionally, x is standardised inside the model too (x_mean, x_sd), so new
    data are scaled exactly as the training data were.
  * The scaling statistics and a "fitted" flag are non-trainable weights: they
    are saved with the weights and can change between fits without recompiling.
"""
import keras
import numpy as np
import tensorflow as tf


def _as_tuple(x):
    """Accept an int, a list or a tuple of layer sizes."""
    if isinstance(x, (int, float)):
        return (int(x),)
    return tuple(int(u) for u in x)


@keras.saving.register_keras_serializable(package="soilVAE")
class VAEReg(keras.Model):
    def __init__(self, input_dim, hidden_enc=(512, 256), hidden_dec=(256, 512),
                 latent_dim=32, dropout=0.1, beta_kl=1e-3, alpha_y=1.0,
                 l2=1e-4, feature_names=None, **kwargs):
        kwargs.setdefault("name", "vae_reg")
        super().__init__(**kwargs)
        self.input_dim = int(input_dim)
        self.hidden_enc = _as_tuple(hidden_enc)
        self.hidden_dec = _as_tuple(hidden_dec)
        self.latent_dim = int(latent_dim)
        self.dropout_rate = float(dropout or 0.0)
        self.beta_kl = float(beta_kl)
        self.alpha_y = float(alpha_y)
        self.l2 = float(l2)
        # a tuple: Keras would wrap a list in a tracked container
        self.feature_names = None if feature_names is None else tuple(str(v) for v in feature_names)

        def const(name, shape, value):
            return self.add_weight(name=name, shape=shape, trainable=False,
                                   initializer=keras.initializers.Constant(value))
        self.x_mean = const("x_mean", (self.input_dim,), 0.0)
        self.x_sd = const("x_sd", (self.input_dim,), 1.0)
        self.y_mean = const("y_mean", (), 0.0)
        self.y_sd = const("y_sd", (), 1.0)
        self.fitted = const("fitted", (), 0.0)

        reg = keras.regularizers.L2(self.l2) if self.l2 > 0 else None

        def stack(units):
            out = []
            for u in units:
                out.append(keras.layers.Dense(u, activation="relu", kernel_regularizer=reg))
                if self.dropout_rate > 0:
                    out.append(keras.layers.Dropout(self.dropout_rate))
            return out

        self.enc_layers = stack(self.hidden_enc)
        self.z_mean_layer = keras.layers.Dense(self.latent_dim, name="z_mean")
        self.z_logv_layer = keras.layers.Dense(self.latent_dim, name="z_logv")
        self.dec_layers = stack(self.hidden_dec)
        self.x_hat_layer = keras.layers.Dense(self.input_dim, activation="linear", name="x_hat")
        self.y_head = keras.Sequential([
            keras.layers.Dense(64, activation="relu", kernel_regularizer=reg),
            keras.layers.Dense(1, activation="linear"),
        ], name="y_head")

        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
        self.y_loss_tracker = keras.metrics.Mean(name="y_loss")

    # ---- serialisation ----------------------------------------------------
    def get_config(self):
        return {
            "input_dim": self.input_dim, "hidden_enc": list(self.hidden_enc),
            "hidden_dec": list(self.hidden_dec), "latent_dim": self.latent_dim,
            "dropout": self.dropout_rate, "beta_kl": self.beta_kl,
            "alpha_y": self.alpha_y, "l2": self.l2,
            "feature_names": None if self.feature_names is None else list(self.feature_names),
            "name": self.name,
        }

    def build(self, input_shape=None):
        """Create every weight with one forward pass (needed to load saved models)."""
        if self.built:
            return
        x = tf.zeros((1, self.input_dim), dtype=tf.float32)
        z_mean, _ = self.encode(x)
        self.decode(z_mean)
        self.y_head(z_mean)
        self.built = True

    def set_input_scaling(self, x_mean, x_sd):
        """Store per-predictor mean and SD (called by vae_fit()); None turns it off."""
        if x_mean is None or x_sd is None:
            m = np.zeros(self.input_dim, dtype="float32")
            sd = np.ones(self.input_dim, dtype="float32")
        else:
            m = np.asarray(x_mean, dtype="float32").reshape(-1)
            sd = np.asarray(x_sd, dtype="float32").reshape(-1)
            sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype("float32")
            if m.size != self.input_dim or sd.size != self.input_dim:
                raise ValueError("x_mean and x_sd must have length input_dim")
        self.x_mean.assign(m)
        self.x_sd.assign(sd)

    def set_target_scaling(self, y_mean, y_sd):
        """Store the training mean and SD of y (called by vae_fit())."""
        sd = float(y_sd)
        self.y_mean.assign(float(y_mean))
        self.y_sd.assign(sd if np.isfinite(sd) and sd > 0 else 1.0)

    def set_feature_names(self, names):
        self.feature_names = None if names is None else tuple(str(v) for v in names)

    def mark_fitted(self):
        self.fitted.assign(1.0)

    def is_fitted(self):
        return bool(float(self.fitted.numpy()) > 0.5)

    def _std_x(self, x):
        return (tf.cast(x, tf.float32) - self.x_mean) / self.x_sd

    # ---- model pieces -----------------------------------------------------
    def encode(self, x, training=False):
        """Return (z_mean, z_logv) for raw x; deterministic."""
        return self._encode_std(self._std_x(x), training=training)

    def _encode_std(self, h, training=False):
        for layer in self.enc_layers:
            h = layer(h, training=training)
        z_logv = tf.clip_by_value(self.z_logv_layer(h), -10.0, 10.0)
        return self.z_mean_layer(h), z_logv

    def sample_z(self, z_mean, z_logv):
        eps = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_logv) * eps

    def decode(self, z, training=False):
        h = z
        for layer in self.dec_layers:
            h = layer(h, training=training)
        return self.x_hat_layer(h)

    def predict_std(self, x, training=False):
        """Prediction on the standardised scale, from the latent mean."""
        z_mean, _ = self.encode(x, training=training)
        return self.y_head(z_mean, training=training)

    def call(self, x, training=False):
        """Prediction in the original units of y (deterministic)."""
        return self.predict_std(x, training=training) * self.y_sd + self.y_mean

    # ---- training ---------------------------------------------------------
    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker,
                self.kl_loss_tracker, self.y_loss_tracker]

    def _compute_losses(self, x, y_std, training):
        x = self._std_x(x)                     # reconstruct the scaled input
        y_std = tf.reshape(tf.cast(y_std, tf.float32), (-1, 1))
        z_mean, z_logv = self._encode_std(x, training=training)
        z = self.sample_z(z_mean, z_logv) if training else z_mean
        x_hat = self.decode(z, training=training)
        y_hat = self.y_head(z_mean, training=training)
        recon = tf.reduce_mean(tf.square(x - x_hat))
        kl = -0.5 * tf.reduce_mean(tf.reduce_sum(
            1.0 + z_logv - tf.square(z_mean) - tf.exp(z_logv), axis=1))
        y_loss = tf.reduce_mean(tf.square(y_std - y_hat))
        total = recon + self.beta_kl * kl + self.alpha_y * y_loss
        if self.losses:                       # L2 weight penalties, if any
            total = total + tf.add_n(self.losses)
        return total, recon, kl, y_loss

    def _track(self, total, recon, kl, y_loss):
        self.total_loss_tracker.update_state(total)
        self.recon_loss_tracker.update_state(recon)
        self.kl_loss_tracker.update_state(kl)
        self.y_loss_tracker.update_state(y_loss)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y_std = data
        with tf.GradientTape() as tape:
            total, recon, kl, y_loss = self._compute_losses(x, y_std, training=True)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return self._track(total, recon, kl, y_loss)

    def test_step(self, data):
        x, y_std = data
        return self._track(*self._compute_losses(x, y_std, training=False))


class ReduceLROnPlateauAfter(keras.callbacks.ReduceLROnPlateau):
    """ReduceLROnPlateau that ignores the first `start_from_epoch` epochs, like
    EarlyStopping(start_from_epoch=). Early validation losses are noisy, and
    cutting the learning rate then slows the rest of training."""

    def __init__(self, start_from_epoch=0, **kwargs):
        super().__init__(**kwargs)
        self.start_from_epoch = int(start_from_epoch)

    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.start_from_epoch:
            return
        super().on_epoch_end(epoch, logs)
