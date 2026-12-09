import torch
import torch.nn as nn
import numpy as np
from collections import Counter
from typing import Dict, Optional, List
from .quantization.bd_ops import _reshape_to_blocks, _shared_exponents, _undo_reshape_to_blocks


class ActivationProfiler:
    """
    Profiler for block-wise quantization analysis in attention modules.
    """
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device if device is not None else torch.device('cpu')
        self.formatbook, self.qvalue, self.qerror = self.build_formatbook(self.device)
        self.format_counter = Counter()
        self.total_blocks = 0
        self.mse_sum = 0.0
        self.time_count = 0
        self.layer_name = None
        self.output_path=None
        self.weight=True
        self.decomp_batch=None
        self.decomp_token=None
        self.decomp_token_mlp=None
        self.decomp_token_s_attn=None
        self.decomp_dim=1
        self.semantic_mask=None
        self.semantic_important_tokens=None #(batch_size, imp_tok_num)
        self.semantic_correlated_tokens=None#(batch_size, imp_tok_num, corr_tok_per_imp_tok)
        self.semantic_important_tokens_mlp=None #(batch_size, imp_tok_num)
        self.semantic_correlated_tokens_mlp=None#(batch_size, imp_tok_num, corr_tok_per_imp_tok)
        self.semantic_important_tokens_sattn=None #(batch_size, imp_tok_num)
        self.semantic_correlated_tokens_sattn=None#(batch_size, imp_tok_num, corr_tok_per_imp_tok)
        self.semantic_important_formatbooks=None#(batch_size,imp_tok_num,8)

        self.bin_hist=None
        self.timestep=0

        self.max_values = [8, 9, 10, 11, 12, 13, 14, 15]
        self.distributions = [
            ['0', '1'], 
            ['0', '1'], 
            ['0', '1', '2'], 
            ['0', '1', '2'], 
            ['0', '1', '2', '3'],
            ['0', '1', '2', '3', '4'],
            ['0', '1', '2', '3', '4', '5'], 
            ['0', '1', '2', '3', '4', '5', '6'] 
        ]
        categories = [
            [0, 1],
            [2, 3], 
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12, 13],
            [14, 15, 16, 17, 18],
            [19, 20, 21, 22, 23, 24],
            [25, 26, 27, 28, 29, 30, 31]
        ]
        num_formats = sum(len(cat) for cat in categories)  # 37
        self.value_to_category = torch.zeros(num_formats, dtype=torch.long, device="cuda")
        for cat_idx, cat_list in enumerate(categories):
            for val in cat_list:
                self.value_to_category[val] = cat_idx
        self.max_conv = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7], device="cuda", dtype=torch.long)

        fmt_names = list(self.formatbook.keys())
        #self.fmt_values = torch.stack([self.formatbook[n].to(device) for n in fmt_names], dim=0)
        self.fmt_qvalues = torch.stack([self.qvalue[n] for n in fmt_names], dim=0).to("cuda")

        num_types = len(self.max_values)
        max_dists = 7
        all_qerror = []
        self.valid_dists_mask = torch.zeros(num_types, max_dists, dtype=torch.bool).to("cuda")
        for type_idx, max_val in enumerate(self.max_values):
            type_qerror = [self.qerror[f'FP4_{dist}_{max_val}'] for dist in self.distributions[type_idx]]
            num_dists = len(type_qerror)
            
            qerror_padded = torch.zeros(max_dists, *type_qerror[0].shape, device=device)
            qerror_padded[:num_dists] = torch.stack(type_qerror, dim=0).to(device)
            all_qerror.append(qerror_padded)
            
            self.valid_dists_mask[type_idx, :num_dists] = True
        
        self.all_qerrors = torch.stack(all_qerror, dim=0).to("cuda")  # [num_types, max_dists, V]

    @staticmethod
    def build_formatbook(device):
        """
        Creates 32 FP4 formats with levels that are exact multiples of 0.5.
        """
        max_values = [8, 9, 10, 11, 12, 13, 14, 15]
        distributions = [
            ['0', '1'], 
            ['0', '1'], 
            ['0', '1', '2'], 
            ['0', '1', '2'], 
            ['0', '1', '2', '3'],
            ['0', '1', '2', '3', '4'],
            ['0', '1', '2', '3', '4', '5'], 
            ['0', '1', '2', '3', '4', '5', '6'] 
        ]
        fmt = {}
        qvalue = {} # should be index in real implementation
        qerror = {}

        for idx, max_val in enumerate(max_values):
            for dist in distributions[idx]:
                name = f'FP4_{dist}_{max_val}'
                if max_val == 8:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 5, 6, 8]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    else:  
                        levels = [0, 1, 2, 3, 4, 5, 7, 8]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                elif max_val == 9:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 5, 7, 9]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    else: 
                        levels = [0, 1, 2, 3, 5, 7, 8, 9]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                elif max_val == 10:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 5, 7, 10]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 7, 7, 7, 7, 7, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 5,  5,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]
                    elif dist == '1':
                        levels = [0, 1, 2, 3, 4, 6, 8, 10]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]
                    else:
                        levels = [0, 1, 2, 3, 5, 7, 9, 10]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]
                elif max_val == 11:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 6, 8, 11]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5,  5,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0]
                    elif dist == '1':
                        levels = [0, 1, 2, 3, 5, 7, 9, 11]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0]
                    else:
                        levels = [0, 1, 2, 4, 6, 8, 10, 11]
                        QV_lvl = [0, 1, 1, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11]
                        QE_lvl = [1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0]
                elif max_val == 12:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 6, 8, 12]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7,  7,  5,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0]
                    elif dist == '1':
                        levels = [0, 1, 2, 3, 5, 7, 9, 12]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 9, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5,  5,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0]
                    elif dist == '2':
                        levels = [0, 1, 2, 4, 6, 8, 10, 12]
                        QV_lvl = [0, 1, 1, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12]
                        QE_lvl = [1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  3,  1,  1,  0,  0,  0,  0,  0,  0,  0]
                    else:
                        levels = [0, 1, 3, 5, 7, 9, 11, 12]
                        QV_lvl = [0, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12]
                        QE_lvl = [1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0]
                elif max_val == 13:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 6, 8, 13]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7, 9,  9,  7,  5,  3,  1,  1,  0,  0,  0,  0,  0]
                    elif dist == '1':
                        levels = [0, 1, 2, 3, 5, 7, 9, 13]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7,  7,  5,  3,  1,  1,  0,  0,  0,  0,  0]
                    elif dist == '2':
                        levels = [0, 1, 2, 4, 6, 8, 10, 13]
                        QV_lvl = [0, 1, 1, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 10, 13, 13, 13, 13, 13, 13, 13, 13, 13]
                        QE_lvl = [1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  5,  3,  1,  1,  0,  0,  0,  0,  0]
                    elif dist == '3':                                
                        levels = [0, 1, 3, 5, 7, 9, 11, 13]
                        QV_lvl = [0, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 13, 13, 13, 13, 13, 13, 13, 13]
                        QE_lvl = [1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  3,  1,  1,  0,  0,  0,  0,  0]
                    else:  
                        levels = [0, 2, 4, 6, 8, 10, 12, 13]
                        QV_lvl = [0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13]
                        QE_lvl = [1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  3,  1,  1,  1,  1,  0,  0,  0,  0,  0]
                elif max_val == 14:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 6, 8, 14]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7, 9,11, 11,  9,  7,  5,  3,  1,  1,  0,  0,  0]
                    elif dist == '1':
                        levels = [0, 1, 2, 3, 5, 7, 9, 14]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 14, 14, 14, 14, 14, 14, 14, 14, 14]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7, 9,  9,  7,  5,  3,  1,  1,  0,  0,  0]
                    elif dist == '2':
                        levels = [0, 1, 2, 4, 6, 8, 10, 14]
                        QV_lvl = [0, 1, 1, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 14, 14, 14, 14, 14, 14, 14, 14]
                        QE_lvl = [1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  7,  7,  5,  3,  1,  1,  0,  0,  0]
                    elif dist == '3':                             
                        levels = [0, 1, 3, 5, 7, 9, 11, 14]
                        QV_lvl = [0, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 14, 14, 14, 14, 14, 14, 14]
                        QE_lvl = [1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  5,  3,  1,  1,  0,  0,  0]
                    elif dist == '4':                                
                        levels = [0, 2, 4, 6, 8, 10, 12, 14]
                        QV_lvl = [0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14]
                        QE_lvl = [1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  3,  1,  1,  3,  3,  1,  1,  0,  0,  0]
                    else:  
                        levels = [0, 2, 4, 6, 8, 11, 13, 14]
                        QV_lvl = [0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 11, 11, 11, 11, 11, 13, 13, 13, 14, 14, 14, 14, 14]
                        QE_lvl = [1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5,  5,  3,  1,  1,  3,  3,  1,  1,  1,  1,  0,  0,  0]
                else:
                    if dist == '0':
                        levels = [0, 1, 2, 3, 4, 6, 8, 15]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 15, 15, 15, 15, 15, 15, 15, 15, 15]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7, 9,11,13, 13, 11,  9,  7,  5,  3,  1,  1,  0]
                    elif dist == '1':
                        levels = [0, 1, 2, 3, 5, 7, 9, 15]
                        QV_lvl = [0, 1, 1, 2, 2, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 9, 15, 15, 15, 15, 15, 15, 15, 15]
                        QE_lvl = [1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 5, 7, 9,11, 11,  9,  7,  5,  3,  1,  1,  0]
                    elif dist == '2':
                        levels = [0, 1, 2, 4, 6, 8, 10, 15]
                        QV_lvl = [0, 1, 1, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 15, 15, 15, 15, 15, 15, 15]
                        QE_lvl = [1, 1, 1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  7,  9,  9,  7,  5,  3,  1,  1,  0]
                    elif dist == '3':                             
                        levels = [0, 1, 3, 5, 7, 9, 11, 15]
                        QV_lvl = [0, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 15, 15, 15, 15, 15, 15]
                        QE_lvl = [1, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  7,  7,  5,  3,  1,  1,  0]
                    elif dist == '4':                             
                        levels = [0, 2, 4, 6, 8, 10, 12, 15]
                        QV_lvl = [0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 12, 15, 15, 15, 15, 15]
                        QE_lvl = [1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  3,  1,  1,  3,  5,  5,  3,  1,  1,  0]
                    elif dist == '5':                             
                        levels = [0, 2, 4, 6, 8, 10, 13, 15]
                        QV_lvl = [0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 10, 13, 13, 13, 13, 13, 15, 15, 15, 15]
                        QE_lvl = [1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  5,  3,  1,  1,  3,  3,  1,  1,  0]
                    else:                                         
                        levels = [0, 2, 4, 6, 8, 10, 14, 15]
                        QV_lvl = [0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 14, 14, 14, 14, 14, 15, 15, 15]
                        QE_lvl = [1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3,  3,  1,  1,  3,  5,  7,  7,  5,  3,  1,  1,  1,  1,  0]
                fmt[name] = torch.tensor(levels, dtype=torch.float16,  device=device)
                qvalue[name] = torch.tensor(QV_lvl, dtype=torch.float32,  device=device)
                qerror[name] = torch.tensor(QE_lvl, dtype=torch.int,  device=device)
        return fmt, qvalue, qerror
    
    @torch.no_grad()
    def profile_activation(self, ind: torch.Tensor, scale_bits=5, block_size: Optional[List[int]] = [1,32], axes: Optional[List[int]] = [-2,-1],  weight=False, proj_num=False, decomposition_vector=False, decomposition_matrix=False, decomposition_matrix_by_batch=False, semantic_aware=False):
        """
        Vectorized block‐wise format profiling without Python loops.
        Args:
            x: (B, L, D)
        """
        torch.set_printoptions(precision=4, sci_mode=False)
        torch.use_deterministic_algorithms(True)
        ind = ind.to(torch.float32)
        self.weight=weight
        device = ind.device
        axes = [axes] if type(axes) == int else axes
        axes = [axis + ind.ndim if axis < 0 else axis for axis in axes]

        chunk_size = 65536
        is_2d_shape = (ind.ndim==2)
        N = ind.size(0) if is_2d_shape else ind.size(1)
        all_chunks = []      # to collect each chunk’s MSEs
        cumulative_counts = torch.zeros(ind.shape[0], dtype=torch.long, device="cuda")
        current_counts = torch.zeros(ind.shape[0], dtype=torch.long, device="cuda")
        acc = torch.empty(ind.shape, dtype=ind.dtype, device="cuda")
        if decomposition_matrix and self.decomp_token is not None:
            acc2_shape = list(acc.shape)
            #acc2_shape[self.decomp_dim] = len(self.decomp_token[0]) #single batch
            acc2 = torch.empty(acc2_shape, dtype=ind.dtype, device="cuda")
        elif decomposition_matrix_by_batch and self.decomp_batch is not None:
            acc2_shape = list(acc.shape)
            #acc2_shape[0] = len(self.decomp_batch)
            acc2 = torch.empty(acc2_shape, dtype=ind.dtype, device="cuda")
        elif decomposition_vector:
            acc2 = torch.empty(ind.shape, dtype=ind.dtype, device="cuda")
        #max_vals_tensor = torch.tensor(max_values, dtype=torch.float16, device=device)  # (8,)
        scale_emax = 2**(scale_bits-1) - 1

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            x = ind[start:end] if is_2d_shape else ind[:, start:end]
            if block_size is not None:
                x, new_axes, orig_shape, padded_shape = _reshape_to_blocks(
                    x, axes, block_size
                )
            shared_exp_axes = [axis + 1 for axis in new_axes] if block_size is not None else new_axes
            for iter in range(0,2 if decomposition_vector or (decomposition_matrix and self.decomp_token is not None) or (decomposition_matrix_by_batch and self.decomp_batch is not None) is True else 1):
                if iter==0:
                    shared_exp = _shared_exponents(
                        x, axes=shared_exp_axes
                    )
                else:
                    shared_exp = _shared_exponents(
                        x, axes=shared_exp_axes, prev_shared_exp=shared_exp-1 #4-3
                    )

                x = x *(shared_exp > -18).to(x.dtype)
                shared_exp.sub_(3.0).clamp_(min=-scale_emax, max=scale_emax)

                norm_blocks = x / (2.0**shared_exp)
                norm_blocks[x == 0] = 0.0
                sign_blocks = norm_blocks.sign()
                norm_blocks.abs_()
                if weight:
                    org_norm_blocks = norm_blocks
                norm_blocks = (norm_blocks*2).floor_().clamp_(max=31)

                num_chunks = 8
                norm_blocks_reshaped = norm_blocks.reshape(*norm_blocks.shape[:-1], num_chunks, -1)
                top_k_norm_blocks = norm_blocks_reshaped.amax(dim=-1)
                if not (decomposition_vector or (decomposition_matrix and self.decomp_token is not None) or (decomposition_matrix_by_batch and self.decomp_batch is not None)) or iter==1:
                    del x

                normalized_max = top_k_norm_blocks.amax(dim=[-1,-3], keepdim=True)  

                closest_type_idx = self.max_conv[normalized_max.long()]
                best_formats = torch.empty(normalized_max.shape, dtype=torch.long, device="cuda")
                dims = list(range(top_k_norm_blocks.ndim))
                i, j = top_k_norm_blocks.ndim - 3, top_k_norm_blocks.ndim - 2            
                dims[i], dims[j] = dims[j], dims[i]        
                norm_blocks_permuted = top_k_norm_blocks.permute(*dims)
                if weight:
                    org_norm_blocks_permuted = org_norm_blocks.permute(*dims)
                    del org_norm_blocks
                del top_k_norm_blocks
                if weight:
                    for type_idx, max_val in enumerate(self.max_values):
                        type_mask = (closest_type_idx == type_idx)
                        if not type_mask.any():
                            continue

                        type_formats = []
                        type_qerror = []
                        type_formats = [self.formatbook[f'FP4_{dist}_{max_val}'] for dist in self.distributions[type_idx]]
                        type_qerror = [self.qerror[f'FP4_{dist}_{max_val}'] for dist in self.distributions[type_idx]]

                        type_fmt_values = torch.stack(type_formats, dim=0).to("cuda")
                        type_qerror_values = torch.stack(type_qerror, dim=0).to("cuda")

                        type_mask_squeezed = type_mask.squeeze(-3).squeeze(-1).to("cuda")
                        type_blocks = norm_blocks_permuted[type_mask_squeezed]  # (num_blocks_h, blk_h, num_blocks_w, blk_w)
                        org_type_blocks = org_norm_blocks_permuted[type_mask_squeezed]
                        del type_mask_squeezed

                        if type_blocks.numel() == 0:
                            continue
                        num_dists = type_fmt_values.shape[0]
                        mse_shape = [num_dists] + list(type_blocks.shape[:-2])
                        mse_per_dist = torch.empty(mse_shape, dtype=torch.float32, device="cuda")
                        for dist_idx in range(num_dists):
                            fmt_vals = type_fmt_values[dist_idx]  # [8]
                            
                            blocks_flat = org_type_blocks.unsqueeze(-1)
                            new_shape = (1,) * type_blocks.ndim + (8,)
                            fmt_expanded = fmt_vals.view(new_shape)  # [1, 1, 8]
                            
                            dist = (blocks_flat - fmt_expanded).abs()  # [N_type, blk_size, 8]
                            nearest = dist.min(dim=-1).values  # [N_type, blk_size]
                            mse = (nearest ** 2).mean(dim=[-1,-2])  # [N_type]
                            
                            #mse_per_dist[..., dist_idx] = mse.to(torch.float16)
                            mse_per_dist[dist_idx, ...] = mse.to(torch.float32)
                            
                            del dist, nearest, mse, blocks_flat, fmt_expanded
                        #2 2 3 3 4 5 6 7
                        #0 2 4 7 10 14 19 25
                        best_dist_idx = mse_per_dist.shape[0]-1 - mse_per_dist.flip(dims=[0]).argmin(dim=0)
                        global_format_idx = type_idx * (type_idx+1)//2 + 1 + best_dist_idx + (-1 if type_idx == 0 else 0) - (type_idx-3 if type_idx >= 4 else 0)

                        best_formats[type_mask] = global_format_idx.long()
                        del global_format_idx, type_mask
                        del best_dist_idx
                else:
                    type_idx_map = closest_type_idx.squeeze(-3).squeeze(-1)  # [B, seq_len, blk_num]
                    qerr_per_block = self.all_qerrors[type_idx_map] #[B, seq_len, blk_num, max_dists, 32]
                    M = qerr_per_block.shape[-2]
                    dist_errors = torch.gather(qerr_per_block, -1, norm_blocks_permuted.expand(-1,-1,-1,M,-1).long())
                    del qerr_per_block

                    error_sums = dist_errors.sum(dim=-1) #B, seq_len, blk_num, max_dists
                    del dist_errors

                    valid_mask = self.valid_dists_mask[type_idx_map]
                    error_sums = error_sums.masked_fill_(~valid_mask, int(10000))
                    mse_per_dist = error_sums.to(torch.float16)
                    best_dist_idx = M - 1 - mse_per_dist.flip(dims=[-1]).argmin(dim=-1) 
                    del error_sums

                    type_indices = type_idx_map  # [32, 1024, 36]
                    base_offset = type_indices * (type_indices + 1) // 2 + 1
                    correction = (type_indices == 0).long() + torch.clamp(type_indices - 3, min=0) 
                    global_format_idx = (base_offset + best_dist_idx - correction).long()
                    best_formats = global_format_idx.unsqueeze(-2).unsqueeze(-1)
                    del global_format_idx, best_dist_idx, mse_per_dist, base_offset, correction

                if semantic_aware is True and self.semantic_important_tokens is not None:
                    device = best_formats.device
                    batch_size = self.semantic_important_tokens.shape[0]
                    num_important = self.semantic_important_tokens.shape[1]

                    imp_tokens = self.semantic_important_tokens  # [B, num_important]
                    valid_mask = (imp_tokens >= start) & (imp_tokens < end)
                    b_indices, imp_indices= torch.where(valid_mask)
                    if len(imp_indices) > 0:
                        imp_tok_idx = imp_tokens[b_indices, imp_indices]
                        local_idx = imp_tok_idx - start
                        current_formats = best_formats[b_indices, local_idx, :]
                        cat_indices = self.value_to_category[current_formats]
                        cat_indices = cat_indices.squeeze(-3).squeeze(-1)

                        formatbooks = self.semantic_important_formatbooks[b_indices, imp_indices, :]  # [K, 8]
                        
                        replacements = formatbooks.gather(1, cat_indices)
                        best_formats[b_indices, local_idx, 0,:,0] = replacements
                    
                    rel_tokens = self.semantic_correlated_tokens  # [B, num_important, num_corr]

                    rel_valid = (rel_tokens >= start) & (rel_tokens < end)  # [128, 32]
                    imp_expanded = imp_tokens.unsqueeze(-1)  # [128, 1]
                    self_mask = (rel_tokens != imp_expanded)  # [128, 32]
                    valid_all = rel_valid & self_mask  # [128, 32]
                    
                    b_indices, imp_seq_indices, corr_indices = torch.where(valid_all)  # 예: [150], [150]
                    if len(corr_indices)>0:
                        valid_rel_tokens = rel_tokens[b_indices, imp_seq_indices, corr_indices]
                        local_indices = valid_rel_tokens - start
                        current_formats = best_formats[b_indices, local_indices, :]
                        cat_indices = self.value_to_category[current_formats]
                        cat_indices = cat_indices.squeeze(-3).squeeze(-1)

                        formatbooks = self.semantic_important_formatbooks[b_indices, imp_seq_indices, :]
                        replacements = formatbooks.gather(1, cat_indices)
                        best_formats[b_indices, local_indices,0, :,0] = replacements
                selected_values = self.fmt_qvalues[best_formats]
                quantized_norm_chunk = torch.zeros_like(norm_blocks, dtype=selected_values.dtype)
                
                norm_blocks_idx = norm_blocks.long().unsqueeze(-1)  # [8316, 1, 96, 32, 1]
                new_shape = list(selected_values.shape)
                new_shape[-2] = 32 #Block size? 
                quantized_norm_chunk = torch.gather(
                    selected_values.expand(new_shape),
                    dim=-1,
                    index=norm_blocks_idx
                )
                quantized_blocks_chunk = quantized_norm_chunk.squeeze(-1).mul_(2**shared_exp)   
                if not torch.isfinite(quantized_blocks_chunk).all():
                    raise Exception
                quantized_blocks = quantized_blocks_chunk.mul_(sign_blocks)
                quantized_tensor = _undo_reshape_to_blocks(quantized_blocks, padded_shape, orig_shape, axes)
                if iter == 1:
                    del quantized_blocks, quantized_blocks_chunk, sign_blocks, shared_exp, quantized_norm_chunk, selected_values, norm_blocks
                    if is_2d_shape:
                        acc2[start:end] = quantized_tensor.squeeze(-1)
                    else:
                        acc2[:, start:end] = quantized_tensor.squeeze(-1)
                else:
                    if is_2d_shape:
                        acc[start:end] = quantized_tensor.squeeze(-1)
                    else:
                        acc[:, start:end] = quantized_tensor.squeeze(-1)
                    if decomposition_vector is True or (decomposition_matrix is True and self.decomp_token is not None) or (decomposition_matrix_by_batch and self.decomp_batch is not None):
                        x = x - quantized_blocks
                del quantized_tensor
        torch.use_deterministic_algorithms(False)

        if decomposition_vector or (decomposition_matrix and self.decomp_token is not None) or (decomposition_matrix_by_batch and self.decomp_batch is not None):
            return acc, acc2
        else:
            return acc

    @torch.no_grad()
    def semantic_analysis(self, ind: torch.Tensor, scale_bits=5, block_size: Optional[List[int]] = [1,32], axes: Optional[List[int]] = [-2,-1],  weight=False, proj_num=False):
        """
        Vectorized block‐wise format profiling without Python loops.
        Args:
            x: (B, L, D)
        """
        torch.use_deterministic_algorithms(True)
        self.weight=weight
        device = ind.device
        max_values = [8, 9, 10, 11, 12, 13, 14, 15]
        distributions = [
            ['0', '1'], 
            ['0', '1'], 
            ['0', '1', '2'], 
            ['0', '1', '2'], 
            ['0', '1', '2', '3'],
            ['0', '1', '2', '3', '4'],
            ['0', '1', '2', '3', '4', '5'], 
            ['0', '1', '2', '3', '4', '5', '6'] 
        ]
        axes = [axes] if type(axes) == int else axes
        axes = [axis + ind.ndim if axis < 0 else axis for axis in axes]
        ind = ind.to(torch.float32)
        N = ind.size(0) if ind.ndim==2 else ind.size(1)
        acc = torch.empty(ind.shape, dtype=ind.dtype, device=device)
        #max_vals_tensor = torch.tensor(max_values, dtype=torch.float16, device=device)  # (8,)
        scale_emax = 2**(scale_bits-1) - 1

        b = torch.arange(ind.shape[0], device=ind.device)[:, None]  # (b, 1)
        x = ind[b,self.semantic_important_tokens,:]

        if block_size is not None:
            x, new_axes, orig_shape, padded_shape = _reshape_to_blocks(
                x, axes, block_size
            )
        shared_exp_axes = [axis + 1 for axis in new_axes] if block_size is not None else new_axes
        shared_exp = _shared_exponents(
            x, axes=shared_exp_axes
        )

        x = x *(shared_exp > -18).to(x.dtype)
        shared_exp.sub_(3.0).clamp_(min=-scale_emax, max=scale_emax)

        norm_blocks = x / (2.0**shared_exp)
        norm_blocks[x == 0] = 0.0
        sign_blocks = norm_blocks.sign()
        norm_blocks.abs_()
        norm_blocks = (norm_blocks*2).floor_().clamp_(max=31)

        num_chunks = 8
        norm_blocks_reshaped = norm_blocks.reshape(*norm_blocks.shape[:-1], num_chunks, -1)
        top_k_norm_blocks = norm_blocks_reshaped.amax(dim=-1)
        del x
        normalized_max = top_k_norm_blocks.amax(dim=[-1,-3], keepdim=True)  
        #============== DYNAMIC RANGE ==================
        closest_type_idx = self.max_conv[normalized_max.long()]
        best_formats = torch.empty(normalized_max.shape, dtype=torch.long, device=device)
        dims = list(range(top_k_norm_blocks.ndim))
        i, j = top_k_norm_blocks.ndim - 3, top_k_norm_blocks.ndim - 2            
        dims[i], dims[j] = dims[j], dims[i]        
        norm_blocks_permuted = top_k_norm_blocks.permute(*dims)
        del top_k_norm_blocks

        type_idx_map = closest_type_idx.squeeze(-3).squeeze(-1)  # [B, seq_len, blk_num]
        qerr_per_block = self.all_qerrors[type_idx_map] #[B, seq_len, blk_num, max_dists, 32]
        M = qerr_per_block.shape[-2]
        dist_errors = torch.gather(qerr_per_block, -1, norm_blocks_permuted.expand(-1,-1,-1,M,-1).long())
        del qerr_per_block

        error_sums = dist_errors.sum(dim=-1) #B, seq_len, blk_num, max_dists
        del dist_errors

        valid_mask = self.valid_dists_mask[type_idx_map]
        error_sums = error_sums.masked_fill_(~valid_mask, int(10000))
        mse_per_dist = error_sums.to(torch.float16)
        best_dist_idx = M - 1 - mse_per_dist.flip(dims=[-1]).argmin(dim=-1) 
        del error_sums

        type_indices = type_idx_map  # [32, 1024, 36]
        base_offset = type_indices * (type_indices + 1) // 2 + 1
        correction = (type_indices == 0).long() + torch.clamp(type_indices - 3, min=0) 
        global_format_idx = (base_offset + best_dist_idx - correction).long()
        best_formats = global_format_idx.unsqueeze(-2).unsqueeze(-1)
        del global_format_idx, best_dist_idx, mse_per_dist, base_offset, correction

        #semantic_mask (b,M,32) best_formats (b,N,1,L/32,1)
        categories = [
            [0, 1],
            [2, 3], 
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12, 13],
            [14, 15, 16, 17, 18],
            [19, 20, 21, 22, 23, 24],
            [25, 26, 27, 28, 29, 30, 31]
        ]
        num_formats = sum(len(cat) for cat in categories)  # 37
        categories_tensor = [
            torch.as_tensor(cat, device=device, dtype=torch.long)
            for cat in categories
        ]
        default_vals = torch.stack([
            cat[(1 + cat.numel()) // 2]     
            for cat in categories_tensor
        ])                                  # [K]
        best_formats = best_formats.squeeze(-3).squeeze(-1)   # [B, M, L]
        B, M, L = best_formats.shape
        K = len(categories_tensor)
        cat_sizes = torch.tensor([len(c) for c in categories_tensor], device=device)
        max_cat_size = cat_sizes.max().item()
        categories_padded = torch.zeros(K, max_cat_size, dtype=torch.long, device=device)
        valid_mask = torch.zeros(K, max_cat_size, dtype=torch.bool, device=device)
        for i, cat in enumerate(categories_tensor):
            categories_padded[i, :len(cat)] = cat.long()
            valid_mask[i, :len(cat)] = True
        vals = best_formats.reshape(-1, L).long()
        BM = vals.shape[0]
        offsets = torch.arange(BM, device=device).view(BM, 1) * num_formats
        vals_offset = vals + offsets
        
        hist = torch.bincount(vals_offset.reshape(-1), minlength=BM * num_formats)
        counts_global = hist.view(B, M, num_formats)
        cat_counts = counts_global[:, :, categories_padded]  # [B, M, K, max_cat_size]
        cat_counts = cat_counts * valid_mask.float()
        max_count = cat_counts.max(dim=-1).values  # [B, M, K]
        has_any = max_count > 0
        
        tied_mask = (cat_counts == max_count.unsqueeze(-1)) & valid_mask
        tie_counts = tied_mask.sum(dim=-1)
        target_rank = tie_counts // 2
        
        cumsum = tied_mask.long().cumsum(dim=-1)
        rank = cumsum - 1
        
        selected_mask = tied_mask & (rank == target_rank.unsqueeze(-1))
        chosen_vals = (selected_mask * categories_padded).sum(dim=-1)
        
        results = torch.where(
            has_any,
            chosen_vals,
            default_vals.view(1, 1, K).expand(B, M, K)
        )
        
        torch.use_deterministic_algorithms(False)
        self.semantic_important_formatbooks = results
