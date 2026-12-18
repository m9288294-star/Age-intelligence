"""NumPy inference for the specific, standard-layer CNN bundled with this app."""

import io
import json
from zipfile import ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LAYER_NAMES = ('conv2d', 'conv2d_1', 'conv2d_2', 'conv2d_3', 'dense', 'dense_1')
LAYER_TYPES = ['InputLayer'] + ['Conv2D', 'MaxPooling2D'] * 4 + [
    'GlobalAveragePooling2D', 'Dense', 'Dropout', 'Dense'
]


def read_weights(path):
    import h5py

    with ZipFile(path) as archive:
        config = json.loads(archive.read('config.json'))
        layers = config['config']['layers']
        if config['class_name'] != 'Sequential' or [layer['class_name'] for layer in layers] != LAYER_TYPES:
            raise ValueError('The NumPy runtime supports the bundled CNN architecture only. Use TensorFlow for other models.')
        cfg = [layer['config'] for layer in layers]
        if (cfg[0]['batch_shape'] != [None, 128, 128, 3] or cfg[9].get('keepdims')
                or cfg[9]['data_format'] != 'channels_last'
                or any(layer['activation'] != activation or not layer['use_bias']
                       for layer, activation in ((cfg[10], 'relu'), (cfg[12], 'linear')))):
            raise ValueError('Unexpected CNN input, pooling or dense configuration.')
        for conv, pool in zip(cfg[1:9:2], cfg[2:9:2], strict=True):
            if (conv['kernel_size'] != [3, 3] or conv['strides'] != [1, 1] or conv['padding'] != 'same'
                    or conv['dilation_rate'] != [1, 1] or conv['groups'] != 1 or not conv['use_bias']
                    or conv['activation'] != 'relu' or conv['data_format'] != 'channels_last'
                    or pool['pool_size'] != [2, 2] or pool['strides'] != [2, 2] or pool['padding'] != 'valid'
                    or pool['data_format'] != 'channels_last'):
                raise ValueError('Unexpected convolution or pooling configuration.')
        with h5py.File(io.BytesIO(archive.read('model.weights.h5'))) as h5:
            parameters = tuple(tuple(np.asarray(h5[f'layers/{name}/vars/{i}'], dtype=np.float32)
                                     for i in range(2)) for name in LAYER_NAMES)
    expected = ((3, 3, 3, 32), (3, 3, 32, 64), (3, 3, 64, 128), (3, 3, 128, 256), (256, 128), (128, 1))
    if any(w.shape != shape or b.shape != (shape[-1],) or not np.isfinite(w).all() or not np.isfinite(b).all()
           for (w, b), shape in zip(parameters, expected, strict=True)):
        raise ValueError('Unexpected shape or non-finite CNN weights.')
    for layer in parameters:
        for array in layer:
            array.setflags(write=False)
    return parameters


def encode(image, convolutions):
    x = image
    for kernel, bias in convolutions:
        height, width, channels = x.shape
        padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        patches = sliding_window_view(padded, (3, 3), axis=(0, 1)).transpose(0, 1, 3, 4, 2)
        matrix = patches.reshape(height * width, 9 * channels)
        activations = np.maximum(matrix @ kernel.reshape(9 * channels, -1) + bias, 0)
        x = activations.reshape(height // 2, 2, width // 2, 2, -1).max(axis=(1, 3))
    return x.mean(axis=(0, 1))


def predict(features, head):
    (kernel, bias), (output, intercept) = head
    return (np.maximum(features @ kernel + bias, 0) @ output + intercept).ravel()


class NumpyAgeModel:
    input_shape = (None, 128, 128, 3)

    def __init__(self, path):
        weights = read_weights(path)
        self.convolutions = weights[:4]
        self.head = weights[4:]

    def __call__(self, batch, training=False):
        if training:
            raise ValueError('NumPyAgeModel supports inference only.')
        return predict(np.stack([encode(image, self.convolutions) for image in batch]), self.head)[:, None]
