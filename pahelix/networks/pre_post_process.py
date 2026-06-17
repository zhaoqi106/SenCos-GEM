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
Preprocess and postprocess layers
"""

from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """
    LayerNorm wrapper to match PaddlePaddle interface
    """
    def __init__(self, normalized_shape, name="", epsilon=1e-5):
        super(LayerNorm, self).__init__()
        self.epsilon = epsilon
        # create learnable parameters with the same naming style
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        # Optional: you could store 'name' if needed for checkpointing
        self.name = name

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], self.weight, self.bias, self.epsilon)


def pre_post_process_layer(prev_out, out, process_cmd, dropout_rate=0., epsilon=1e-5, name="", is_test=False):
    """
    Add residual connection, layer normalization and dropout to the out tensor
    optionally according to the value of process_cmd.

    This will be used before or after multi-head attention and position-wise
    feed-forward networks.
    """
    for cmd in process_cmd:
        if cmd == "a":  # add residual connection
            out = out + prev_out if prev_out is not None else out
        elif cmd == "n":  # add layer normalization
            ln = LayerNorm(out.shape[-1], name=name, epsilon=epsilon)
            out = ln(out)
        elif cmd == "d":  # add dropout
            if dropout_rate:
                out = F.dropout(
                    out,
                    p=dropout_rate,
                    training=not is_test
                )
    return out


# Partial function to replicate PaddlePaddle version
pre_process_layer = partial(pre_post_process_layer, None)
post_process_layer = pre_post_process_layer
