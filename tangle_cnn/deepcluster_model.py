# Loading of trained DeepCluster models. This replaces deepcluster.util.load_model (in the
# upstream deepcluster submodule), which calls torch.load with default arguments. Since
# PyTorch 2.6 that means weights_only=True, which cannot read the legacy (pre-1.6) checkpoint
# format that our DeepCluster models are stored in.
import os
import torch
from .deepcluster import models


def load_model(path):
    """Loads model and return it without DataParallel table."""
    if not os.path.isfile(path):
        print("=> no checkpoint found at '{}'".format(path))
        return None

    # Only load checkpoints from a trusted source: weights_only=False unpickles arbitrary objects
    print("=> loading checkpoint '{}'".format(path))
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)

    # Build the skeleton of the model from the size of the top layer
    state_dict = checkpoint['state_dict']
    n_out = state_dict['top_layer.bias'].size()
    sob = 'sobel.0.weight' in state_dict.keys()
    model = models.__dict__[checkpoint['arch']](sobel=sob, out=int(n_out[0]))

    # Remove the DataParallel 'module' prefix from the keys
    def rename_key(key):
        return key if 'module' not in key else ''.join(key.split('.module'))

    model.load_state_dict({rename_key(k): v for k, v in state_dict.items()})
    print("Loaded")
    return model
