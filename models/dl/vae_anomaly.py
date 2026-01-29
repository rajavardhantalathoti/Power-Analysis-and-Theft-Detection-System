
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
import config_dl

class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

def build_vae_model(input_shape):
    # Encoder
    encoder_inputs = layers.Input(shape=input_shape)
    x = layers.Flatten()(encoder_inputs)
    x = layers.Dense(config_dl.VAE_INTERMEDIATE_DIM, activation="relu")(x)
    z_mean = layers.Dense(config_dl.VAE_LATENT_DIM, name="z_mean")(x)
    z_log_var = layers.Dense(config_dl.VAE_LATENT_DIM, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = models.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    # Decoder
    latent_inputs = layers.Input(shape=(config_dl.VAE_LATENT_DIM,))
    x = layers.Dense(config_dl.VAE_INTERMEDIATE_DIM, activation="relu")(latent_inputs)
    x = layers.Dense(input_shape[0] * input_shape[1], activation="sigmoid")(x)
    decoder_outputs = layers.Reshape(input_shape)(x)
    decoder = models.Model(latent_inputs, decoder_outputs, name="decoder")

    # VAE
    outputs = decoder(encoder(encoder_inputs)[2])
    vae = models.Model(encoder_inputs, outputs, name="vae")

    # Custom Loss Layer
    class VAEModel(models.Model):
        def __init__(self, vae, **kwargs):
            super(VAEModel, self).__init__(**kwargs)
            self.vae = vae
            self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
            self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
            self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

        @property
        def metrics(self):
            return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]

        def train_step(self, data):
            if isinstance(data, tuple):
                data = data[0]
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = encoder(data)
                reconstruction = decoder(z)
                reconstruction_loss = tf.reduce_mean(
                    tf.reduce_sum(
                        tf.keras.losses.binary_crossentropy(data, reconstruction), axis=(1, 2)
                    )
                )
                kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
                kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
                total_loss = reconstruction_loss + kl_loss
            grads = tape.gradient(total_loss, self.vae.trainable_weights)
            self.optimizer.apply_gradients(zip(grads, self.vae.trainable_weights))
            self.total_loss_tracker.update_state(total_loss)
            self.reconstruction_loss_tracker.update_state(reconstruction_loss)
            self.kl_loss_tracker.update_state(kl_loss)
            return {"loss": self.total_loss_tracker.result(), "reconstruction_loss": self.reconstruction_loss_tracker.result(), "kl_loss": self.kl_loss_tracker.result()}

    return VAEModel(vae)

if __name__ == "__main__":
    vae_wrapper = build_vae_model((30, 1))
    vae_wrapper.compile(optimizer=tf.keras.optimizers.Adam())
