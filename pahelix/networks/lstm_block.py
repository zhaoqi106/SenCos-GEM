#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
LSTM block (PyTorch version).
"""

import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    """
    LSTM Encoder module.

    Args:
        input_size: The size of input feature.
        hidden_size: The hidden size of lstm.
        n_layer: The number of lstm layers.
        is_bidirectional: True if the lstm is bidirectional.
        dropout: Dropout between LSTM layers.
    """

    def __init__(self, input_size, hidden_size, n_layer=1, is_bidirectional=True, dropout=0.0):
        super(LSTMEncoder, self).__init__()
        self.hidden_size = hidden_size
        self.n_layer = n_layer
        self.is_bidirectional = is_bidirectional

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layer,
            bidirectional=is_bidirectional,
            batch_first=True,
            dropout=dropout if n_layer > 1 else 0.0
        )

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, input_size)

        Returns:
            hidden: The final hidden states (batch_size, seq_len, hidden_dim * num_directions)
            checkpoints: List of hidden outputs at each layer.
        """
        checkpoints = []
        output, (hn, cn) = self.lstm(x)

        # 保存每一层的输出（PyTorch LSTM 不直接给每层 output，需要自己拆 hidden states）
        # hn 形状: (num_layers * num_directions, batch_size, hidden_size)
        # 我们把每一层最后一个 hidden state保存
        num_directions = 2 if self.is_bidirectional else 1
        for i in range(self.n_layer):
            h_layer = hn[i * num_directions:(i + 1) * num_directions]
            h_layer = h_layer.transpose(0, 1).reshape(x.size(0), -1)  # (batch_size, hidden_size * num_directions)
            checkpoints.append(h_layer)

        hidden = output  # (batch_size, seq_len, hidden_dim * num_directions)
        return hidden, checkpoints
