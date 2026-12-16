# TransMTL.py
import math
import os  # THEM 06/12 (phan bien)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF

# ----------------- Utilities -----------------
def create_masks(inp, tar, pad_idx=0, device=None):
    if device is None:
        device = inp.device
    enc_padding_mask = (inp == pad_idx).to(device).unsqueeze(1).unsqueeze(2)
    dec_padding_mask = enc_padding_mask.clone()
    seq_len_out = tar.size(1)
    look_ahead = torch.triu(torch.ones((seq_len_out, seq_len_out), device=device), diagonal=1).bool()
    look_ahead = look_ahead.unsqueeze(0).unsqueeze(1)
    tar_padding_mask = (tar == pad_idx).to(device).unsqueeze(1).unsqueeze(2)
    look_ahead_mask = look_ahead | (tar_padding_mask.expand(-1, -1, seq_len_out, seq_len_out))
    return enc_padding_mask, look_ahead_mask, dec_padding_mask


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ----------------- Transformer Blocks -----------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_model = d_model
        self.depth = d_model // num_heads
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop_p = 0.0   # THEM 20/11: dropout tren trong so attention (khong co tham so)

    def split_heads(self, x):
        B, L, D = x.size()
        return x.view(B, L, self.num_heads, self.depth).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)
        Q = self.split_heads(self.Wq(q))
        K = self.split_heads(self.Wk(k))
        V = self.split_heads(self.Wv(v))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.depth)
        if mask is not None:
            scores = scores.masked_fill(mask == 1, -1e9)
        attn = F.softmax(scores, dim=-1)          # (B, heads, T_q, T_k)
        # THEM 20/11: dropout attention chi khi tron V; tra ve attn KHONG dropout cho co che chep
        attn_v = F.dropout(attn, p=self.attn_drop_p, training=self.training) if self.attn_drop_p > 0 else attn
        out = torch.matmul(attn_v, V)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.out(out), attn                # trả về attn để copy mechanism dùng


class FeedForward(nn.Module):
    def __init__(self, d_model, dff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dff)
        self.fc2 = nn.Linear(dff, d_model)

    def forward(self, x):
        # FIX 5: F.relu → F.gelu — giảm dead-neuron, cải thiện hội tụ decoder
        return self.fc2(F.gelu(self.fc1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, dff)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, training=True, mask=None):
        attn_out, _ = self.mha(x, x, x, mask)
        attn_out = self.drop1(attn_out) if training else attn_out
        out1 = self.ln1(x + attn_out)
        ffn_out = self.ffn(out1)
        ffn_out = self.drop2(ffn_out) if training else ffn_out
        return self.ln2(out1 + ffn_out)


class Encoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dff, max_pos, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dff, dropout) for _ in range(num_layers)]
        )

    def forward(self, x, training=True, mask=None):
        out = x
        for layer in self.layers:
            out = layer(out, training, mask)
        return out


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dff, dropout=0.1):
        super().__init__()
        self.mha1 = MultiHeadAttention(d_model, num_heads)
        self.mha2 = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, dff)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, x, enc_out, training=True, look_ahead_mask=None, padding_mask=None):
        attn1, _ = self.mha1(x, x, x, look_ahead_mask)
        attn1 = self.drop1(attn1) if training else attn1
        out1 = self.ln1(x + attn1)

        # FIX 4: lưu cross-attention weights để dùng trong copy mechanism
        attn2, cross_attn_w = self.mha2(out1, enc_out, enc_out, padding_mask)
        # cross_attn_w: (B, num_heads, T_dec, T_enc)
        attn2 = self.drop2(attn2) if training else attn2
        out2 = self.ln2(out1 + attn2)

        ffn_out = self.ffn(out2)
        ffn_out = self.drop3(ffn_out) if training else ffn_out
        out3 = self.ln3(out2 + ffn_out)

        # Average cross-attn over heads: (B, T_dec, T_enc)
        cross_attn_avg = cross_attn_w.mean(dim=1)
        return out3, cross_attn_avg


class Decoder_Sum(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dff, max_len_out, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, dff, dropout) for _ in range(num_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model)

    def forward(self, x, enc_out, training=True, look_ahead_mask=None, padding_mask=None):
        out = x
        last_cross_attn = None
        for layer in self.layers:
            out, cross_attn = layer(out, enc_out, training, look_ahead_mask, padding_mask)
            last_cross_attn = cross_attn  # giữ cross-attn của layer cuối
        out = self.ln_final(out)
        # FIX 4: trả về (dec_out, cross_attn_last_layer: B, T_dec, T_enc)
        return out, last_cross_attn


# ----------------- Copy Gate (FIX 4) -----------------
class CopyGate(nn.Module):
    """
    Tính p_gen: xác suất generate từ vocabulary (vs copy từ source).
    Input: concat[dec_hidden; context; input_emb] → sigmoid → (B, T, 1).
    """
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(d_model * 3, 1, bias=True)

    def forward(self, dec_hidden, context, input_emb):
        # dec_hidden, context, input_emb: (B, T, d_model)
        gate_input = torch.cat([dec_hidden, context, input_emb], dim=-1)
        return torch.sigmoid(self.linear(gate_input))   # (B, T, 1)


# ----------------- MMoE -----------------
class MMoE(nn.Module):
    def __init__(self, input_dim, num_experts=4, expert_hidden=None, num_tasks=2,
                 gate_hidden=None, dropout=0.0, use_residual=True,
                 gate_temperature=1.0, residual_scale=0.1, cong_token=False):
        super().__init__()
        self.num_tasks = num_tasks
        # THEM 24/11: cong_token=True -> cong chon chuyen gia RIENG CHO TUNG TOKEN (dau vao cong = bieu dien token),
        # thay vi mot cong cho ca bai (dau vao = trung binh bieu dien). Cung so tham so; False = nhu cu.
        self.cong_token = cong_token
        self.gate_temperature = gate_temperature
        self.use_residual = use_residual
        self.residual_scale = residual_scale

        if expert_hidden is None: expert_hidden = input_dim * 4
        if gate_hidden is None:   gate_hidden   = max(input_dim // 4, 32)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(expert_hidden, input_dim),
            ) for _ in range(num_experts)
        ])
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, gate_hidden), nn.ReLU(),
                nn.Linear(gate_hidden, num_experts),
            ) for _ in range(num_tasks)
        ])
        self.output_ln = nn.ModuleList([nn.LayerNorm(input_dim) for _ in range(num_tasks)])

    def forward(self, x, mask=None, return_gates=False):
        if mask is not None:
            maskf = mask.float().unsqueeze(-1)
            pooled = (x * maskf).sum(dim=1) / maskf.sum(dim=1).clamp(min=1.0)
        else:
            pooled = x.mean(dim=1)

        expert_stack = torch.cat([e(x).unsqueeze(2) for e in self.experts], dim=2)

        task_outputs = []
        gate_probs_list = []
        for t in range(self.num_tasks):
            if self.cong_token:
                gate_probs_tok = F.softmax(self.gates[t](x) / self.gate_temperature, dim=-1)     # (B, T, E)
                gw = gate_probs_tok.unsqueeze(-1)
                if mask is not None:   # thong ke/entropy: trung binh cong tren cac token that -> (B, E)
                    gate_probs = (gate_probs_tok * maskf).sum(dim=1) / maskf.sum(dim=1).clamp(min=1.0)
                else:
                    gate_probs = gate_probs_tok.mean(dim=1)
                gate_probs_list.append(gate_probs)
                weighted = (expert_stack * gw).sum(dim=2)
                if self.use_residual:
                    weighted = weighted + self.residual_scale * x
                task_outputs.append(self.output_ln[t](weighted))
                continue
            gate_logits = self.gates[t](pooled) / self.gate_temperature
            gate_probs = F.softmax(gate_logits, dim=-1)
            gate_probs_list.append(gate_probs)
            gw = gate_probs.unsqueeze(1).unsqueeze(-1)
            weighted = (expert_stack * gw).sum(dim=2)
            if self.use_residual:
                weighted = weighted + self.residual_scale * x
            task_outputs.append(self.output_ln[t](weighted))

        if return_gates:
            return task_outputs, gate_probs_list
        return task_outputs


# ----------------- THEM 06/12 (phan bien R3.3/R3.8): CHIA SE CUNG bang MOT FFN cung ngan sach tham so -----------------
class FFNChiaSe(nn.Module):
    """Thay MMoE: mot FFN d -> H -> d dung CHUNG cho hai tac vu (khong cong, khong chuyen gia), cung residual va
    MOT LayerNorm chung. H mac dinh 4 172 -> ~2,51 M tham so ~ MMoE 4 chuyen gia FFN 1 024 + 2 cong + 2 LN.
    Giao dien nhu MMoE (tra ve [y, y]; cong gia = 1 phan tu) de phan con lai cua mo hinh khong doi."""
    def __init__(self, input_dim, hidden=4172, dropout=0.0, use_residual=True, residual_scale=0.1, num_tasks=2):
        super().__init__()
        self.num_tasks, self.use_residual, self.residual_scale = num_tasks, use_residual, residual_scale
        self.ffn = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, input_dim))
        self.ln = nn.LayerNorm(input_dim)

    def forward(self, x, mask=None, return_gates=False):
        y = self.ffn(x)
        if self.use_residual:
            y = y + self.residual_scale * x
        y = self.ln(y); outs = [y] * self.num_tasks
        if return_gates:
            return outs, [torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)] * self.num_tasks
        return outs


# ----------------- Main Model -----------------
class TransformerMTL(nn.Module):
    def __init__(
        self,
        num_layers=4, d_model=512, num_heads=8, dff=2048,
        max_len_in=1024, max_len_out=128, dropout=0.1,
        emb_matrix=None, word2idx=None, idx2word=None,
        freeze_embeddings=False, num_key_labels=5,
        mmoe_num_experts=4, mmoe_expert_hidden=None,
        mmoe_gate_hidden=None, pad_idx=0,
        mmoe_dropout=0.0, mmoe_use_residual=True,
        mmoe_gate_temperature=1.0, mmoe_residual_scale=0.1,
        use_mmoe=True,
        use_copy=True,      # FIX 4: bật copy mechanism
        # THEM 20/11/2026 (mac dinh tat -> checkpoint cu nap y nhu cu):
        sinh_tu_khoa=False,   # nhanh SINH tu khoa (decoder + chep), CRF giu lam loss phu
        buoc_trong_so=False,  # dung chung trong so embedding <-> lop chieu ra (tom tat + tu khoa)
        max_len_key=64,       # do dai toi da chuoi tu khoa sinh ra (BPE, ke ca <sos>/<eos>)
        # THEM 20/11/2026 (chong qua khop; 0 = nhu cu):
        attn_dropout=0.0,     # dropout tren trong so attention
        bo_tu_enc=0.0,        # word dropout: ti le token dau vao encoder thay bang <unk> (chi khi train)
        bo_tu_dec=0.0,        # word dropout tren dau vao decoder (teacher forcing) tom tat + tu khoa
        mmoe_cong_token=False,  # THEM 24/11: cong MMoE theo tung token (False = cong theo ca bai, nhu cu)
    ):
        super().__init__()
        if word2idx is None or idx2word is None:
            raise ValueError("TransformerMTL yêu cầu word2idx và idx2word.")

        self.word2idx   = word2idx
        self.idx2word   = idx2word
        self.vocab_size = len(idx2word)
        self.pad_idx    = int(self.word2idx.get("<pad>", pad_idx))
        self.cls_idx    = self.word2idx.get("<sos>", None)
        self.sep_idx    = self.word2idx.get("<eos>", None)
        self.max_len_out = max_len_out
        self.use_mmoe   = use_mmoe
        self.use_copy   = use_copy
        self.d_model    = d_model

        # 1. Embeddings
        self.embedding = nn.Embedding(self.vocab_size, d_model, padding_idx=self.pad_idx)
        if emb_matrix is not None:
            if isinstance(emb_matrix, np.ndarray):
                emb_tensor = torch.from_numpy(emb_matrix).float()
            else:
                emb_tensor = emb_matrix
            if emb_tensor.size(1) != d_model:
                raise ValueError(f"emb_matrix dim ({emb_tensor.size(1)}) != d_model ({d_model})")
            self.embedding.weight.data.copy_(emb_tensor)
            print(f"Model: Loaded embedding matrix with shape {emb_tensor.shape}")
        if freeze_embeddings:
            self.embedding.weight.requires_grad = False
            print("Model: Embeddings are frozen.")

        self.pos_encoding = PositionalEncoding(d_model, dropout, max_len=max_len_in)

        # 2. Shared Encoder
        self.encoder = Encoder(num_layers, d_model, num_heads, dff, max_len_in, dropout)

        # 3. MMoE
        if self.use_mmoe and os.environ.get("V3_FFN_CHIA_SE", "0") == "1":   # THEM 06/12 (phan bien R3.3)
            self.mmoe = FFNChiaSe(d_model, hidden=int(os.environ.get("V3_FFN_HIDDEN", "4172")), dropout=mmoe_dropout,
                                  use_residual=mmoe_use_residual, residual_scale=mmoe_residual_scale)
            print(f"Model: FFN CHIA SE thay MMoE ({sum(p.numel() for p in self.mmoe.parameters()):,} tham so).")
        elif self.use_mmoe:
            self.mmoe = MMoE(
                input_dim=d_model, num_experts=mmoe_num_experts,
                expert_hidden=mmoe_expert_hidden, num_tasks=2,
                gate_hidden=mmoe_gate_hidden, dropout=mmoe_dropout,
                use_residual=mmoe_use_residual,
                gate_temperature=mmoe_gate_temperature,
                residual_scale=mmoe_residual_scale, cong_token=mmoe_cong_token,
            )
            if mmoe_cong_token:
                print("Model: MMoE cong theo TUNG TOKEN.")
        else:
            self.mmoe = None
            print("Model: MMoE DISABLED — direct encoder-decoder.")

        # 4. Summary decoder
        self.decoder_sum    = Decoder_Sum(num_layers, d_model, num_heads, dff, max_len_out, dropout)
        self.final_sum_proj = nn.Linear(d_model, self.vocab_size)

        # FIX 4: Copy Gate
        if self.use_copy:
            self.copy_gate = CopyGate(d_model)
            print("Model: Copy mechanism ENABLED.")
        else:
            self.copy_gate = None

        # 5. Keyphrase head (CRF)
        self.final_key_proj = nn.Linear(d_model, num_key_labels)
        self.crf_decoder    = CRF(num_key_labels, batch_first=True)

        # Xavier init
        for p in self.parameters():
            if p.dim() > 1 and p.requires_grad:
                if id(p) == id(self.embedding.weight) and emb_matrix is not None:
                    continue
                nn.init.xavier_uniform_(p)

        # THEM 20/11/2026: nhanh sinh tu khoa (One2Seq: c1 <sep> c2 ... <eos>) + buoc trong so
        self.sinh_tu_khoa = bool(sinh_tu_khoa)
        self.buoc_trong_so = bool(buoc_trong_so)
        self.max_len_key = int(max_len_key)
        self.tk_sep_idx = self.word2idx.get("<sep>", None)
        if self.sinh_tu_khoa:
            if self.tk_sep_idx is None:
                raise ValueError("sinh_tu_khoa can token <sep> trong tu vung")
            self.decoder_tk = Decoder_Sum(num_layers, d_model, num_heads, dff, max_len_key, dropout)
            self.final_tk_proj = nn.Linear(d_model, self.vocab_size)
            self.copy_gate_tk = CopyGate(d_model) if self.use_copy else None
            for m in (self.decoder_tk, self.final_tk_proj, self.copy_gate_tk):
                if m is None:
                    continue
                for p in m.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
        self.bo_tu_enc = float(bo_tu_enc)
        self.bo_tu_dec = float(bo_tu_dec)
        self.unk_idx = int(self.word2idx.get("<unk>", 1))
        for m in self.modules():
            if isinstance(m, MultiHeadAttention):
                m.attn_drop_p = float(attn_dropout)
        if self.buoc_trong_so:
            self.final_sum_proj.weight = self.embedding.weight
            if self.sinh_tu_khoa:
                self.final_tk_proj.weight = self.embedding.weight

    # ------------------------------------------------------------------ #
    #  Helper nội bộ: tính copy-augmented log-probs                      #
    # ------------------------------------------------------------------ #
    def _apply_copy(self, raw_logits, dec_out, cross_attn, tar_emb_pe, enc_out_sum, src):
        """
        Trả về log_probs: (B, T_dec, V) — đã trộn vocab dist và copy dist.
        cross_attn: (B, T_dec, T_enc)
        """
        device = raw_logits.device
        B, T_dec, _ = raw_logits.size()

        # Context vector: weighted sum of encoder output
        context = torch.bmm(cross_attn, enc_out_sum)                    # (B, T_dec, d)

        # p_gen
        tar_trunc = tar_emb_pe[:, :T_dec, :]
        p_gen     = self.copy_gate(dec_out, context, tar_trunc).float() # (B, T_dec, 1); THEM 10/12 (V3_BF16): tron o FP32, no-op khi FP32

        # Vocab distribution
        vocab_probs = torch.softmax(raw_logits.float(), dim=-1)         # (B, T_dec, V); THEM 10/12: .float()

        # Copy distribution: scatter cross-attn → vocab space theo src token ids
        copy_dist   = torch.zeros(B, T_dec, self.vocab_size, device=device)
        src_safe    = src.clamp(0, self.vocab_size - 1)
        src_expand  = src_safe.unsqueeze(1).expand(-1, T_dec, -1)       # (B, T_dec, T_enc)
        copy_dist.scatter_add_(2, src_expand, cross_attn.float())       # THEM 10/12: .float()

        # Kết hợp
        final_probs = p_gen * vocab_probs + (1.0 - p_gen) * copy_dist
        return torch.log(final_probs.clamp(min=1e-9))                   # (B, T_dec, V)

    # ------------------------------------------------------------------ #
    #  Forward                                                            #
    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    #  THEM 20/11/2026: tien ich chung cho hai decoder (tom tat / tu khoa) #
    # ------------------------------------------------------------------ #
    def _tron_copy(self, raw_logits, dec_out, cross_attn, tar_emb_pe, enc_out, src, gate):
        """Nhu _apply_copy nhung nhan cong chep (gate) va encoder cua nhanh tuong ung."""
        B, T_dec, _ = raw_logits.size()
        context = torch.bmm(cross_attn, enc_out)
        p_gen = gate(dec_out, context, tar_emb_pe[:, :T_dec, :]).float()   # THEM 10/12 (V3_BF16): tron o FP32, no-op khi FP32
        vocab_probs = torch.softmax(raw_logits.float(), dim=-1)
        copy_dist = torch.zeros(B, T_dec, self.vocab_size, device=raw_logits.device)
        src_expand = src.clamp(0, self.vocab_size - 1).unsqueeze(1).expand(-1, T_dec, -1)
        copy_dist.scatter_add_(2, src_expand, cross_attn.float())
        return torch.log((p_gen * vocab_probs + (1.0 - p_gen) * copy_dist).clamp(min=1e-9))

    def _nhung(self, ids, training, p):
        """Embedding + word dropout (THEM 20/11): khi train, moi token (tru pad) bi thay bang
        embedding <unk> voi xac suat p. ids goc giu nguyen cho mask va co che chep."""
        e = self.embedding(ids)
        if training and p > 0:
            m = (torch.rand(ids.shape, device=ids.device) < p) & (ids != self.pad_idx)
            e = torch.where(m.unsqueeze(-1), self.embedding.weight[self.unk_idx].view(1, 1, -1).expand_as(e), e)
        return e

    def _thanh_phan(self, nhanh):
        if nhanh == "sum":
            return self.decoder_sum, self.final_sum_proj, self.copy_gate
        return self.decoder_tk, self.final_tk_proj, self.copy_gate_tk

    def _ma_hoa(self, inp):
        pm = (inp == self.pad_idx).unsqueeze(1).unsqueeze(2)
        x = self.pos_encoding(self.embedding(inp) * math.sqrt(self.d_model))
        h = self.encoder(x, training=False, mask=pm)
        if self.use_mmoe:
            o = self.mmoe(h, mask=(inp != self.pad_idx), return_gates=False)
            return o[0], o[1], pm
        return h, h, pm

    def _log_prob_buoc(self, nhanh, dec_in, enc, pm, src):
        """log P(token ke tiep) tai vi tri cuoi cua dec_in: (N, V)."""
        T = dec_in.size(1)
        la = torch.triu(torch.ones(T, T, device=dec_in.device), diagonal=1).bool().unsqueeze(0).unsqueeze(1)
        e = self.pos_encoding(self.embedding(dec_in) * math.sqrt(self.d_model))
        dec, proj, gate = self._thanh_phan(nhanh)
        h, ca = dec(e, enc, training=False, look_ahead_mask=la, padding_mask=pm)
        lg = proj(h[:, -1:, :])
        if gate is None or ca is None:
            return F.log_softmax(lg.squeeze(1), dim=-1)
        return self._tron_copy(lg, h[:, -1:, :], ca[:, -1:, :], e[:, -1:, :], enc, src, gate).squeeze(1)

    @torch.no_grad()
    def sinh_tham_lam(self, inp, nhanh="sum", max_len=None):
        """Greedy cho nhanh 'sum' hoac 'key'. Tra ve list ids (bo <sos>, cat truoc <eos>)."""
        self.eval()
        enc_s, enc_k, pm = self._ma_hoa(inp)
        enc = enc_s if nhanh == "sum" else enc_k
        max_len = max_len or (self.max_len_out if nhanh == "sum" else self.max_len_key)
        B = inp.size(0)
        dec_in = torch.full((B, 1), self.cls_idx, dtype=torch.long, device=inp.device)
        xong = torch.zeros(B, dtype=torch.bool, device=inp.device)
        for _ in range(max_len - 1):
            nxt = self._log_prob_buoc(nhanh, dec_in, enc, pm, inp).argmax(dim=-1)
            nxt = nxt.masked_fill(xong, self.pad_idx)
            xong = xong | (nxt == self.sep_idx)
            dec_in = torch.cat([dec_in, nxt.unsqueeze(1)], dim=1)
            if xong.all():
                break
        out = []
        for b in range(B):
            s = dec_in[b, 1:].tolist()
            if self.sep_idx in s:
                s = s[:s.index(self.sep_idx)]
            out.append([t for t in s if t != self.pad_idx])
        return out

    @staticmethod
    def _chan_ngram(seq, lp, n, con=None):
        """Chan n-gram lap: dat log-prob = -1e9 cho token tao lai n-gram da co."""
        rows = seq.tolist()
        for r, toks in enumerate(rows):
            if con is not None and not con[r]:
                continue
            if len(toks) < n:
                continue
            pre = tuple(toks[-(n - 1):]) if n > 1 else ()
            for i in range(len(toks) - n + 1):
                if tuple(toks[i:i + n - 1]) == pre:
                    lp[r, toks[i + n - 1]] = -1e9

    @torch.no_grad()
    def sinh_beam(self, inp, nhanh="sum", max_len=None, beam=4, lp=1.0, ngram_block=0, tat_ca=False, min_len=0,
                  tra_diem=False):
        """Beam search DUNG (sua loi beam cu 20/11/2026): gia thuyet gap <eos> duoc dong lai,
        cham diem = tong log-prob / (do dai ** lp) voi do dai = so token sinh ra ke ca <eos>,
        khong noi tiep sau <eos>. tat_ca=True tra ve toi da `beam` gia thuyet tot nhat/bai.
        tra_diem=True (THEM 21/11, cung tat_ca): moi gia thuyet la (diem chuan hoa, tong log-prob, ids)."""
        self.eval()
        enc_s, enc_k, pm = self._ma_hoa(inp)
        enc = enc_s if nhanh == "sum" else enc_k
        max_len = max_len or (self.max_len_out if nhanh == "sum" else self.max_len_key)
        B, K, V, dev = inp.size(0), beam, self.vocab_size, inp.device
        enc = enc.repeat_interleave(K, 0); pmk = pm.repeat_interleave(K, 0); srck = inp.repeat_interleave(K, 0)
        seq = torch.full((B * K, 1), self.cls_idx, dtype=torch.long, device=dev)
        diem = torch.full((B, K), -1e9, device=dev); diem[:, 0] = 0.0; diem = diem.view(-1)
        xong = [[] for _ in range(B)]
        con = [True] * B
        eos = self.sep_idx
        for _ in range(max_len - 1):
            lpb = self._log_prob_buoc(nhanh, seq, enc, pmk, srck)
            if min_len and seq.size(1) - 1 < min_len:   # THEM 21/11: chua du do dai toi thieu -> cam <eos>
                lpb[:, eos] = -1e9
            if ngram_block:
                self._chan_ngram(seq, lpb, ngram_block, [con[r // K] for r in range(B * K)])
            tong = (diem.unsqueeze(1) + lpb).view(B, K * V)
            top_d, top_i = tong.topk(2 * K, dim=1)
            b_id = torch.div(top_i, V, rounding_mode="floor"); tok = top_i % V
            la_eos = tok == eos
            # dong gia thuyet: <eos> nam trong K ung vien dau
            for b, r in (la_eos[:, :K] & (top_d[:, :K] > -1e8)).nonzero().tolist():
                if not con[b]:
                    continue
                ids = seq[b * K + int(b_id[b, r]), 1:].tolist()
                xong[b].append((float(top_d[b, r]) / ((len(ids) + 1) ** lp), ids, float(top_d[b, r])))
            d_song = top_d.masked_fill(la_eos, -1e9)
            d2, j2 = d_song.topk(K, dim=1)
            goc = (torch.arange(B, device=dev).unsqueeze(1) * K + b_id.gather(1, j2)).view(-1)
            seq = torch.cat([seq[goc], tok.gather(1, j2).view(-1, 1)], dim=1)
            diem = d2.view(-1)
            for b in range(B):
                if con[b] and len(xong[b]) >= K:
                    con[b] = False
            if not any(con):
                break
        out = []
        for b in range(B):
            ung = list(xong[b])
            if len(ung) < K:   # het do dai: them cac beam con song
                for k in range(K):
                    s = float(diem[b * K + k])
                    if s > -1e8:
                        ids = seq[b * K + k, 1:].tolist()
                        ung.append((s / (len(ids) ** lp), ids, s))
            ung.sort(key=lambda x: -x[0])
            if tat_ca and tra_diem:
                out.append([(d, tong_lp, ids) for d, ids, tong_lp in ung[:K]])
            elif tat_ca:
                out.append([ids for _, ids, _ in ung[:K]])
            else:
                out.append(ung[0][1] if ung else [])
        return out

    def forward(self, inp, tar=None, labels=None, task="both", training=True, tar_key=None):
        device           = inp.device
        enc_padding_mask = (inp == self.pad_idx).to(device).unsqueeze(1).unsqueeze(2)

        # 1. Encode
        x = self._nhung(inp, training, self.bo_tu_enc) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        enc_out_shared = self.encoder(x, training=training, mask=enc_padding_mask)

        # 2. MMoE routing
        gate_probs = None
        if self.use_mmoe:
            mask_tokens            = (inp != self.pad_idx)
            mmoe_outs, gate_probs  = self.mmoe(enc_out_shared, mask=mask_tokens, return_gates=True)
            enc_out_sum = mmoe_outs[0]
            enc_out_key = mmoe_outs[1]
        else:
            enc_out_sum = enc_out_shared
            enc_out_key = enc_out_shared

        out = {"mmoe_gate_probs": gate_probs}

        # 3. Summary task
        if task in ["sum", "both"]:
            if tar is None:
                out["enc_out_sum"] = enc_out_sum
            else:
                _, look_ahead_mask, _ = create_masks(inp, tar, self.pad_idx, device)
                tar_emb    = self._nhung(tar, training, self.bo_tu_dec) * math.sqrt(self.d_model)
                tar_emb_pe = self.pos_encoding(tar_emb)

                dec_out, cross_attn = self.decoder_sum(
                    tar_emb_pe, enc_out_sum,
                    training=training,
                    look_ahead_mask=look_ahead_mask,
                    padding_mask=enc_padding_mask,
                )
                raw_logits = self.final_sum_proj(dec_out)
                out["summary_logits"] = raw_logits                  # backward compat / loss fallback

                # FIX 4: trả thêm copy log-probs để train/test dùng NLLLoss
                if self.use_copy and cross_attn is not None:
                    out["summary_log_probs"] = self._apply_copy(
                        raw_logits, dec_out, cross_attn, tar_emb_pe, enc_out_sum, inp
                    )

        # 4. Keyword task (CRF)
        if task in ["key", "both"]:
            key_emissions          = self.final_key_proj(enc_out_key)
            out["key_emissions"]   = key_emissions
            mask_crf               = (inp != self.pad_idx).bool().to(device)
            mask_crf[:, 0]         = True   # chống mảng toàn False

            if labels is not None:
                if labels.size(1) > key_emissions.size(1):
                    labels = labels[:, :key_emissions.size(1)]
                labels_safe            = labels.clone()
                labels_safe[labels_safe < 0] = 0
                log_likelihood         = self.crf_decoder(
                    key_emissions.float(), labels_safe, mask=mask_crf, reduction="token_mean"   # THEM 10/12 (V3_BF16): CRF o FP32
                )
                out["key_nll"] = -log_likelihood

            if not training:
                decoded_lists = self.crf_decoder.decode(key_emissions.float(), mask=mask_crf)   # THEM 10/12 (V3_BF16)
                max_l         = key_emissions.size(1)
                padded        = np.zeros((len(decoded_lists), max_l), dtype=int)
                for i, seq in enumerate(decoded_lists):
                    if len(seq) > 0:
                        padded[i, :len(seq)] = seq
                out["key_decoded"] = torch.tensor(padded, device=device)

        # THEM 20/11/2026: nhanh SINH tu khoa (teacher forcing) tren dau ra MMoE cua tac vu tu khoa
        if self.sinh_tu_khoa and tar_key is not None and task in ["key", "both"]:
            _, la_k, _ = create_masks(inp, tar_key, self.pad_idx, device)
            ek = self.pos_encoding(self._nhung(tar_key, training, self.bo_tu_dec) * math.sqrt(self.d_model))
            hk, cak = self.decoder_tk(ek, enc_out_key, training=training,
                                      look_ahead_mask=la_k, padding_mask=enc_padding_mask)
            lgk = self.final_tk_proj(hk)
            if self.copy_gate_tk is not None and cak is not None:
                out["key_gen_log_probs"] = self._tron_copy(lgk, hk, cak, ek, enc_out_key, inp, self.copy_gate_tk)
            else:
                out["key_gen_log_probs"] = F.log_softmax(lgk, dim=-1)

        return out

    # ------------------------------------------------------------------ #
    #  Greedy auto-regressive decode — dùng trong validate()             #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def greedy_decode_batch(self, inp, max_len=None):
        """
        Auto-regressive greedy decode với copy mechanism.
        Trả về list[list[int]]: token ids đã cắt SOS/EOS/PAD.
        """
        if max_len is None:
            max_len = self.max_len_out
        self.eval()
        device = inp.device
        B      = inp.size(0)

        enc_padding_mask = (inp == self.pad_idx).to(device).unsqueeze(1).unsqueeze(2)
        x = self.embedding(inp) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        enc_out_shared = self.encoder(x, training=False, mask=enc_padding_mask)

        if self.use_mmoe:
            mask_tokens = (inp != self.pad_idx)
            mmoe_outs   = self.mmoe(enc_out_shared, mask=mask_tokens, return_gates=False)
            enc_out_sum = mmoe_outs[0]
        else:
            enc_out_sum = enc_out_shared

        cls_token = self.cls_idx if self.cls_idx is not None else 1
        dec_in    = torch.full((B, 1), cls_token, dtype=torch.long, device=device)
        finished  = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            T          = dec_in.size(1)
            look_ahead = (
                torch.triu(torch.ones(T, T, device=device), diagonal=1)
                .bool().unsqueeze(0).unsqueeze(1)
            )
            tar_emb    = self.embedding(dec_in) * math.sqrt(self.d_model)
            tar_emb_pe = self.pos_encoding(tar_emb)

            dec_out, cross_attn = self.decoder_sum(
                tar_emb_pe, enc_out_sum,
                training=False,
                look_ahead_mask=look_ahead,
                padding_mask=enc_padding_mask,
            )

            last_hidden = dec_out[:, -1:, :]                         # (B, 1, d)
            raw_logits  = self.final_sum_proj(last_hidden)           # (B, 1, V)

            if self.use_copy and cross_attn is not None:
                last_cross  = cross_attn[:, -1:, :]                  # (B, 1, T_enc)
                context     = torch.bmm(last_cross, enc_out_sum)     # (B, 1, d)
                last_emb    = tar_emb_pe[:, -1:, :]
                p_gen       = self.copy_gate(last_hidden, context, last_emb)  # (B,1,1)

                vocab_probs = torch.softmax(raw_logits.float(), dim=-1)   # THEM 10/12 (V3_BF16): no-op khi FP32
                copy_dist   = torch.zeros(B, 1, self.vocab_size, device=device)
                src_safe    = inp.clamp(0, self.vocab_size - 1).unsqueeze(1)
                copy_dist.scatter_add_(2, src_safe, last_cross.float())

                final_probs = p_gen * vocab_probs + (1.0 - p_gen) * copy_dist
                next_token  = final_probs.squeeze(1).argmax(dim=-1)  # (B,)
            else:
                next_token = raw_logits.squeeze(1).argmax(dim=-1)

            if self.sep_idx is not None:
                finished = finished | (next_token == self.sep_idx)

            dec_in = torch.cat([dec_in, next_token.unsqueeze(1)], dim=1)

            if self.sep_idx is not None and finished.all():
                break

        results = []
        for b in range(B):
            seq = dec_in[b, 1:].cpu().tolist()                       # bỏ SOS
            if self.sep_idx is not None and self.sep_idx in seq:
                seq = seq[: seq.index(self.sep_idx)]
            results.append(seq)
        return results

    # ------------------------------------------------------------------ #
    #  Beam Search với copy mechanism                                     #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def beam_search_generate_batch(self, inp, max_len, beam_size=4, len_penalty=0.6, n_gram_block=3):
        """Beam Search với N-gram blocking và copy mechanism (FIX 4)."""
        self.eval()
        device     = inp.device
        batch_size = inp.size(0)

        # --- Encode ---
        enc_padding_mask = (inp == self.pad_idx).to(device).unsqueeze(1).unsqueeze(2)
        x = self.embedding(inp) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        enc_out_shared = self.encoder(x, training=False, mask=enc_padding_mask)

        if self.use_mmoe:
            mask_tokens = (inp != self.pad_idx)
            mmoe_outs   = self.mmoe(enc_out_shared, mask=mask_tokens, return_gates=False)
            enc_out_sum = mmoe_outs[0]
        else:
            enc_out_sum = enc_out_shared

        enc_out_exp      = enc_out_sum.repeat_interleave(beam_size, dim=0)
        enc_pad_mask_exp = enc_padding_mask.repeat_interleave(beam_size, dim=0)
        src_exp          = inp.repeat_interleave(beam_size, dim=0)   # FIX 4: copy

        cls_token     = self.cls_idx if self.cls_idx is not None else 1
        decoder_input = torch.full(
            (batch_size * beam_size, 1), cls_token, dtype=torch.long, device=device
        )
        beam_scores = torch.zeros((batch_size, beam_size), dtype=torch.float, device=device)
        beam_scores[:, 1:] = -1e9
        beam_scores = beam_scores.view(-1)
        done = [False] * (batch_size * beam_size)

        for step in range(max_len):
            T = decoder_input.size(1)
            look_ahead = (
                torch.triu(torch.ones(T, T, device=device), diagonal=1)
                .bool().unsqueeze(0).unsqueeze(1)
            )
            tar_emb    = self.embedding(decoder_input) * math.sqrt(self.d_model)
            tar_emb_pe = self.pos_encoding(tar_emb)

            dec_out, cross_attn = self.decoder_sum(
                tar_emb_pe, enc_out_exp,
                training=False,
                look_ahead_mask=look_ahead,
                padding_mask=enc_pad_mask_exp,
            )

            last_hidden = dec_out[:, -1:, :]
            raw_logits  = self.final_sum_proj(last_hidden)           # (B*beam, 1, V)

            # FIX 4: copy trong beam search
            if self.use_copy and cross_attn is not None:
                last_cross = cross_attn[:, -1:, :]                   # (B*beam, 1, T_enc)
                context    = torch.bmm(last_cross, enc_out_exp)
                last_emb   = tar_emb_pe[:, -1:, :]
                p_gen      = self.copy_gate(last_hidden, context, last_emb)

                vocab_probs = torch.softmax(raw_logits.float(), dim=-1)   # THEM 10/12 (V3_BF16): no-op khi FP32
                Bb = batch_size * beam_size
                copy_dist = torch.zeros(Bb, 1, self.vocab_size, device=device)
                src_safe  = src_exp.clamp(0, self.vocab_size - 1).unsqueeze(1)
                copy_dist.scatter_add_(2, src_safe, last_cross.float())

                final_probs = p_gen * vocab_probs + (1.0 - p_gen) * copy_dist
                log_probs   = torch.log(final_probs.clamp(min=1e-9)).squeeze(1)
            else:
                log_probs = F.log_softmax(raw_logits.squeeze(1), dim=-1)

            # N-gram blocking
            if n_gram_block > 0 and T >= n_gram_block:
                cur_seqs = decoder_input.cpu().numpy()
                for idx in range(batch_size * beam_size):
                    if done[idx]: continue
                    seq        = cur_seqs[idx].tolist()
                    cur_prefix = tuple(seq[-(n_gram_block - 1):])
                    for i in range(len(seq) - n_gram_block + 1):
                        if tuple(seq[i: i + n_gram_block - 1]) == cur_prefix:
                            log_probs[idx, seq[i + n_gram_block - 1]] = -float("inf")

            next_scores = (beam_scores.unsqueeze(-1) + log_probs).view(
                batch_size, beam_size * self.vocab_size
            )
            top_scores, top_indices = torch.topk(next_scores, beam_size, dim=1)

            beam_indices  = top_indices // self.vocab_size
            token_indices = top_indices % self.vocab_size
            batch_offset  = (torch.arange(batch_size, device=device) * beam_size).unsqueeze(1)
            global_beam   = (batch_offset + beam_indices).view(-1)

            decoder_input = torch.cat([decoder_input[global_beam], token_indices.view(-1, 1)], dim=1)
            beam_scores   = top_scores.view(-1)

            prior_done = [done[i] for i in global_beam.cpu().numpy()]
            just_done  = (token_indices.view(-1) == self.sep_idx).cpu().numpy()
            done       = [p or j for p, j in zip(prior_done, just_done)]
            if all(done):
                break

        final_sequences = decoder_input.view(batch_size, beam_size, -1)
        final_scores    = beam_scores.view(batch_size, beam_size)
        lengths         = (final_sequences != self.pad_idx).sum(dim=2).float()
        scores_pen      = final_scores / (lengths ** len_penalty + 1e-8)
        best_idx        = scores_pen.argmax(dim=1)

        return [final_sequences[b, best_idx[b]].cpu().numpy() for b in range(batch_size)]