
import tensorflow as tf

def feature_fusion(image_features, metadata_features):
    fused = tf.keras.layers.Concatenate()(
        [image_features, metadata_features]
    )
    fused = tf.keras.layers.Dense(256, activation="relu")(fused)
    fused = tf.keras.layers.Dropout(0.4)(fused)
    return fused
