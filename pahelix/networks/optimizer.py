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
Optimizer (PyTorch version)
"""

import re
import torch


class AdamW(torch.optim.Optimizer):
    """AdamW optimizer with parameter name filtering (PyTorch version).

    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr (float): Learning rate.
        weight_decay (float, optional): Weight decay (L2 penalty). Default: 0.
        var_name_to_exclude (str, optional): Regex pattern for excluding params
            from weight decay. Default: '.*layer_norm_scale|.*layer_norm_bias|.*b_0'
        betas (Tuple[float, float], optional): Coefficients used for computing
            running averages of gradient and its square. Default: (0.9, 0.999).
        eps (float, optional): Term added to denominator to improve numerical stability. Default: 1e-8.
    """

    def __init__(self, params, lr=1e-3, weight_decay=0.0,
                 var_name_to_exclude=r'.*layer_norm_scale|.*layer_norm_bias|.*b_0',
                 betas=(0.9, 0.999), eps=1e-8):

        self.pat = re.compile(var_name_to_exclude)

        # 将参数分成两组：需要 weight decay 的和不需要的
        decay_params = []
        no_decay_params = []

        for name, p in params:
            if not p.requires_grad:
                continue
            if self.pat.match(name):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        self.optimizer = torch.optim.AdamW(
            param_groups, lr=lr, betas=betas, eps=eps
        )

    def step(self, closure=None):
        return self.optimizer.step(closure)

    def zero_grad(self, set_to_none=False):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
