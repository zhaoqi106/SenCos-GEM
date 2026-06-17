#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Resnet block.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResnetLayer(nn.Module):
    """
    Single ResNet layer to mimic PaddlePaddle's sequence_conv + layer_norm + residual
    """
    def __init__(self, hidden_size, filter_size=3, act='gelu', epsilon=1e-6, param_initializer=None, name="resnet", layer_idx=0):
        super(ResnetLayer, self).__init__()
        self.epsilon = epsilon
        self.name = name
        self.layer_idx = layer_idx
        self.act = getattr(F, act) if hasattr(F, act) else F.gelu

        # First conv + layer norm
        self.conv0 = nn.Conv1d(hidden_size, hidden_size, kernel_size=filter_size, padding=filter_size//2)
        self.ln0 = nn.LayerNorm(hidden_size, eps=epsilon)
        # Second conv + layer norm
        self.conv1 = nn.Conv1d(hidden_size, hidden_size, kernel_size=filter_size, padding=filter_size//2)
        self.ln1 = nn.LayerNorm(hidden_size, eps=epsilon)

        # Optional: initialize weights similar to PaddlePaddle's param_initializer
        if param_initializer:
            param_initializer(self.conv0.weight)
            param_initializer(self.conv1.weight)
        

    def forward(self, x):
        checkpoints = []

        # Paddle sequence_conv expects (batch, seq_len, hidden), PyTorch Conv1d expects (batch, channels, seq)
        x_in = x.transpose(1, 2)  # (batch, hidden, seq_len)

        hidden = self.conv0(x_in).transpose(1, 2)  # back to (batch, seq_len, hidden)
        hidden = self.ln0(hidden)
        hidden = self.act(hidden)
        checkpoints.append(hidden)

        hidden2 = self.conv1(x_in).transpose(1, 2)
        hidden2 = self.ln1(hidden2)
        hidden2 = self.act(hidden2)

        # Residual add
        hidden2 = hidden2 + x
        checkpoints.append(hidden2)

        return hidden2, checkpoints


def resnet_encoder(
        input,
        hidden_size,
        n_layer=1,
        filter_size=3,
        act='gelu',
        epsilon=1e-6,
        param_initializer=None,
        name="resnet"):
    """
    The encoder is composed of a stack of resnet layers.

    Args:
        input: The input of resnet encoder. (batch, seq_len, hidden)
        hidden_size: The hidden size of resnet.
        n_layer: The number of resnet layers.
        act: The activation function.
        param_initializer: The parameter initializer for resnet encoder.
        name: The prefix of the parameters' name in resnet encoder.

    Returns:
        hidden: The hidden units of resnet encoder.
        checkpoints: The checkpoints for recompute mechanism.
    """
    checkpoints_all = []
    hidden = input

    for i in range(n_layer):
        layer = ResnetLayer(hidden_size, filter_size, act, epsilon, param_initializer, name, layer_idx=i)
        hidden, checkpoints = layer(hidden)
        checkpoints_all.extend(checkpoints)

    return hidden, checkpoints_all
