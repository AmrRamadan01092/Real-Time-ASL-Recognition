"""Transfer-learning CNN architecture for 36-class ASL recognition."""

import tensorflow as tf

from src import config


def _create_backbone(
    backbone: str,
    input_shape: tuple[int, int, int],
    weights: str | None,
) -> tf.keras.Model:
    """Instantiate the pretrained ImageNet feature-extraction backbone."""
    if backbone == "mobilenet_v2":
        return tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    if backbone == "efficientnet_b0":
        return tf.keras.applications.EfficientNetB0(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    raise ValueError(
        f"Unsupported backbone '{backbone}'. Choose 'mobilenet_v2' or 'efficientnet_b0'."
    )


def build_asl_model(
    num_classes: int = config.NUM_CLASSES,
    backbone: str = config.BACKBONE,
    input_shape: tuple[int, int, int] = config.INPUT_SHAPE,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build the ASL classification model with a frozen backbone and custom head."""
    base_model = _create_backbone(backbone=backbone, input_shape=input_shape, weights=weights)
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    # Keep backbone BatchNorm layers in inference mode during feature extraction & fine-tuning
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"asl_{backbone}")
    return model, base_model


def unfreeze_top_layers(
    base_model: tf.keras.Model,
    unfreeze_ratio: float = config.UNFREEZE_TOP_RATIO,
) -> int:
    """Unfreeze the top fraction of backbone layers while keeping BatchNorm layers frozen."""
    if not 0.0 < unfreeze_ratio <= 1.0:
        raise ValueError(f"unfreeze_ratio must be in (0, 1], got {unfreeze_ratio}")

    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = int(total_layers * (1.0 - unfreeze_ratio))

    unfrozen_count = 0
    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen_count += 1

    return unfrozen_count
