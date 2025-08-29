from torch import nn
import torch
import torch.nn.functional as F

from pointcept.models.builder import MODELS, build_model
from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from pointcept.models.modules import PointModel
from timm.models.layers import trunc_normal_
from pointcept.models.utils.misc import offset2bincount
from typing import Optional, List
from torch import Tensor
import torch_scatter


class LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_values: float = 1e-5,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class SelfAttentionLayer(nn.Module):
    def __init__(
        self,
        channels,
        num_heads=8,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        prenorm=True,
        norm_layer=nn.LayerNorm,
    ):
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads

        self.self_attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            add_bias_kv=qkv_bias,
            batch_first=True,
        )
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm = norm_layer(channels)
        self.prenorm = prenorm
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.proj_drop(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.proj_drop(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.prenorm:
            return self.forward_pre(tgt, tgt_mask, tgt_key_padding_mask, query_pos)
        return self.forward_post(tgt, tgt_mask, tgt_key_padding_mask, query_pos)


class CrossAttentionLayer(nn.Module):
    def __init__(
        self,
        channels,
        num_heads=8,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        prenorm=True,
        norm_layer=nn.LayerNorm,
    ):
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            add_bias_kv=qkv_bias,
            batch_first=True,
        )
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm = norm_layer(channels)
        self.prenorm = prenorm
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.proj_drop(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.proj_drop(tgt2)

        return tgt

    def forward(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.prenorm:
            return self.forward_pre(
                tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos
            )
        return self.forward_post(
            tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos
        )


class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class FFN(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        drop=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        prenorm=True,
    ):
        super().__init__()
        self.mlp = MLP(
            in_channels, hidden_channels, out_channels, drop=drop, act_layer=act_layer
        )
        self.norm = norm_layer(out_channels)
        self.prenorm = prenorm

    def forward_post(self, x):
        x = x + self.mlp(x)
        x = self.norm(x)
        return x

    def forward_pre(self, x):
        x = self.norm(x)
        x = x + self.mlp(x)
        return x

    def forward(self, x):
        if self.prenorm:
            return self.forward_pre(x)
        return self.forward_post(x)


class Block(nn.Module):
    def __init__(
        self,
        channels,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
    ):
        super().__init__()
        self.channels = channels
        self.pre_norm = pre_norm

        self.self_attn = SelfAttentionLayer(
            channels,
            num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            prenorm=pre_norm,
        )
        self.cross_attn = CrossAttentionLayer(
            channels,
            num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            prenorm=pre_norm,
        )
        self.ffn = FFN(
            in_channels=channels,
            hidden_channels=int(channels * mlp_ratio),
            out_channels=channels,
            drop=proj_drop,
            norm_layer=norm_layer,
            prenorm=pre_norm,
            act_layer=act_layer,
        )

    @staticmethod
    def with_pos(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return x + pos if pos is not None else x

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        pos_q: torch.Tensor = None,
        pos_k: torch.Tensor = None,
        kv_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Cross attention:
            Allow adding positional encodings to q and k, but not v, following Mask2Former.
        """
        q = self.cross_attn(
            q,  # queries (B, Q, D)
            kv,  # src[level_index] (B, P, D)
            kv_mask,  # (B, P)
            memory_key_padding_mask=None,
            pos=pos_k,
            query_pos=pos_q,
        )
        q = self.self_attn(
            q,
            tgt_mask=None,
            tgt_key_padding_mask=None,
            query_pos=pos_q,
        )
        q = self.ffn(q)
        return q


class MaskQueryDecoder(nn.Module):
    """Based loosely on Mask2former and Oneformer3D"""

    __max_seqlen = 0

    def __init__(
        self,
        full_in_channels,
        hidden_channels,
        up_cast_level,
        up_cast_dims,
        num_heads,
        num_classes,
        num_queries=32,
        depth=3,
        mlp_ratio=4.0,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        layer_scale=None,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        enable_flash=True,
        upcast_attention=True,
        upcast_softmax=True,
        pos_emb=True,
        enc_mode=True,
    ):
        super().__init__()
        # self.upcast_in_channels = upcast_in_channels
        self.full_in_channels = full_in_channels
        self.mask_channels = hidden_channels
        self.num_classes = num_classes
        self.enc_mode = enc_mode
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.up_cast_level = up_cast_level
        self.depth = depth
        assert depth % up_cast_level == 0, (
            "depth must be divisible by the number of upcasts up_cast_level"
        )
        # self.decoder_proj = nn.Linear(upcast_in_channels, hidden_channels)
        self.query_feat = nn.Embedding(self.num_queries, hidden_channels)
        self.query_embed = nn.Embedding(self.num_queries, hidden_channels)
        self.pos_emb = (
            nn.Sequential(
                nn.Linear(3, hidden_channels),
                nn.GELU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            if pos_emb
            else None
        )

        self.blocks = nn.ModuleList(
            [
                Block(
                    channels=hidden_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    pre_norm=pre_norm,
                )
                for _ in range(depth)
            ]
        )
        self.upcast_embed = nn.Embedding(len(up_cast_dims), hidden_channels)
        self.input_proj = nn.ModuleList()
        for i in range(len(up_cast_dims)):
            self.input_proj.append(nn.Linear(up_cast_dims[i], hidden_channels))

        # self.final_norm = norm_layer(hidden_channels)
        self.decoder_norm = norm_layer(hidden_channels)
        # output FFN: only mask branch is used for logits
        self.mask_embed = MLP(hidden_channels, hidden_channels, hidden_channels)
        # self.cls_pred = MLP(hidden_channels, hidden_channels, num_classes + 1)
        self.cls_pred = nn.Linear(hidden_channels, num_classes + 1)
        self.full_point_proj = nn.Linear(full_in_channels, hidden_channels)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _max_seqlen(self, seq_len: int) -> int:
        if seq_len > self.__max_seqlen:
            self.__max_seqlen = seq_len
        return self.__max_seqlen

    def _pad_tensor(
        self, tensor: torch.Tensor, offset: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Pads a tensor to the maximum number of points in a batch.
        """
        B = offset.shape[0]
        counts = offset2bincount(offset).to(torch.long)  # (B,)
        P_max = counts.max().item()
        D = tensor.shape[-1]
        padded_tensor = tensor.new_zeros((B, P_max, D))
        starts = torch.cat([offset.new_zeros(1), offset[:-1]])  # (B,)
        idx_within = torch.arange(tensor.shape[0], device=tensor.device) - starts[batch]
        padded_tensor[batch, idx_within, :] = tensor
        return padded_tensor, counts

    def _build_fine_to_level_maps(self, point: Point) -> List[torch.Tensor]:
        """
        compose mappings from the finest available points (the decoder output in `point`) to
        each level listed in `point.levels` (stored coarse->fine).

        returns list `fine_to_lvl_maps` where fine_to_lvl_maps[i] maps global indices of fine points
        (length = point.feat.shape[0]) to global indices at level i (levels are coarse->fine).
        """
        assert hasattr(point, "levels") and len(point.levels) > 0
        # levels are coarse -> fine
        num_levels = len(point.levels)
        # mapping from fine (point) -> finest in levels (last element)
        # note: levels[-1][1] is mapping from that finest level's finer parent to levels[-1]
        # since levels collected while traversing from fine to coarse and then reversed,
        # levels[-1][1] maps from `point` (fine) -> levels[-1] (finest among the selected levels)
        fine_to_lvl_maps: List[torch.Tensor] = [None] * num_levels  # type: ignore
        # start from fine -> finest-level
        fine_to_lvl_maps[-1] = point.levels[-1][1]
        # compose towards coarser levels
        for i in range(num_levels - 2, -1, -1):
            # compose mapping: (fine -> level i+1) then (level i+1 -> level i)
            fine_to_lvl_maps[i] = point.levels[i][1][fine_to_lvl_maps[i + 1]]
        return fine_to_lvl_maps

    def _downsample_masks_to_level(
        self,
        masks_full: torch.Tensor,
        point: Point,
        level_idx: int,
        fine_to_lvl_maps: List[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        masks_full: (B, Q, P_full_pad) masks computed at the finest resolution `point`.
        Downsample them to the resolution of `point.levels[level_idx]` by average pooling
        over fine points that map to each coarse token.

        returns Tensor of shape (B, Q, P_level_pad)
        """
        B = point.offset.shape[0]
        lvl_point, _ = point.levels[level_idx]
        lvl_counts = offset2bincount(lvl_point.offset).to(torch.long)
        fine_counts = offset2bincount(point.offset).to(torch.long)
        P_level_max = lvl_counts.max().item()
        Q = masks_full.shape[1]
        dtype = masks_full.dtype
        masks_level = masks_full.new_zeros((B, Q, P_level_max))

        # compute integer scale factor between grids
        # grid_size may be tensor or scalar; ensure float then round to int
        gs_fine = (
            point.grid_size
            if isinstance(point.grid_size, (int, float))
            else point.grid_size[0].item()
        )
        gs_lvl = (
            lvl_point.grid_size
            if isinstance(lvl_point.grid_size, (int, float))
            else lvl_point.grid_size[0].item()
        )
        assert gs_lvl >= gs_fine and gs_lvl % gs_fine == 0, (
            "invalid grid size relation for downsampling"
        )
        scale = int(round(gs_lvl / gs_fine))

        fine_offsets = torch.cat([point.offset.new_zeros(1), point.offset])
        lvl_offsets = torch.cat([lvl_point.offset.new_zeros(1), lvl_point.offset])

        # helper to pack 3D integer coords into 64-bit keys
        def pack_keys(coords: torch.Tensor) -> torch.Tensor:
            coords_i64 = coords.to(torch.int64)
            return (
                coords_i64[:, 0] | (coords_i64[:, 1] << 21) | (coords_i64[:, 2] << 42)
            )

        for b in range(B):
            Pf = fine_counts[b].item()
            Pl = lvl_counts[b].item()
            if Pf == 0 or Pl == 0:
                continue
            f_start = fine_offsets[b].item()
            f_end = fine_offsets[b + 1].item()
            l_start = lvl_offsets[b].item()
            l_end = lvl_offsets[b + 1].item()

            # compute packed keys for this batch
            fine_gc = point.grid_coord[f_start:f_end] // scale
            lvl_gc = lvl_point.grid_coord[l_start:l_end]
            fine_keys = pack_keys(fine_gc)
            lvl_keys = pack_keys(lvl_gc)

            # build index map from fine -> level via searchsorted over sorted lvl keys
            lvl_keys_sorted, lvl_sorted_idx = torch.sort(lvl_keys)
            pos = torch.searchsorted(lvl_keys_sorted, fine_keys)
            pos = torch.clamp(pos, max=lvl_keys_sorted.numel() - 1)
            # resolve to local level indices
            idx_map_b = lvl_sorted_idx[pos]

            mask_full_b = masks_full[b, :, :Pf]
            idx_expand = idx_map_b.unsqueeze(0).expand(Q, -1)
            summed = torch_scatter.scatter_add(
                mask_full_b, idx_expand, dim=1, dim_size=Pl
            )
            ones = mask_full_b.new_ones((1, Pf))
            counts = torch_scatter.scatter_add(
                ones, idx_map_b.unsqueeze(0), dim=1, dim_size=Pl
            )
            counts = torch.clamp(counts, min=1.0)
            down = summed / counts
            masks_level[b, :, :Pl] = down.to(dtype)

        return masks_level

    def forward(self, point: Point) -> torch.Tensor:
        """
        each megalayer is a list of U blocks, where U is the number of upcast levels.

        the first block in each megalayer should use KV from the coarsest level (after 1st upcast)
        of the decoder.
            it's attention mask should be created by taking the inner product of the encoder output
            with each query, sigmoiding, and thresholding at 0.5. after the first block, the attention
            mask to be used for the next block will be created by
        """

        # extract multiscale features, and their positional encodings
        pos, src = [], []
        for i, (curr_pt, _) in enumerate(point.levels):
            offset, batch = curr_pt.offset, curr_pt.batch
            pos.append(self._pad_tensor(self.pos_emb(curr_pt.coord), offset, batch))
            src.append(
                self._pad_tensor(
                    self.input_proj[i](curr_pt.feat)
                    + self.upcast_embed.weight[i][None, :],
                    offset,
                    batch,
                )
            )

        B = point.offset.shape[0]
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        q = self.query_feat.weight.unsqueeze(0).repeat(B, 1, 1)

        # project finest-resolution features for mask prediction space
        point.feat = self.full_point_proj(point.feat)
        # padded finest mask features
        fine_mask_features, fine_counts = self._pad_tensor(
            point.feat, point.offset, point.batch
        )
        # precompute fine->level maps
        fine_to_lvl_maps = self._build_fine_to_level_maps(point)

        preds_cls: list[torch.Tensor] = []
        preds_mask_list: list[
            list[torch.Tensor]
        ] = []  # list over layers of per-batch mask lists

        # initial prediction heads from initial queries
        decoder_q = self.decoder_norm(q)
        output_class = self.cls_pred(decoder_q)
        mask_embed = self.mask_embed(decoder_q)
        outputs_mask_full = torch.einsum(
            "bqd,bpd->bqp", mask_embed, fine_mask_features
        )  # (B, Q, P_full_pad)
        # build per-batch masks (Q, P_b) at finest resolution
        pred_masks_per_b: list[torch.Tensor] = []
        for b in range(B):
            P_b = fine_counts[b].item()
            pred_masks_per_b.append(outputs_mask_full[b, :, :P_b].contiguous())
        preds_cls.append(output_class)
        preds_mask_list.append(pred_masks_per_b)

        # compute attention mask for first block using downsampled finest masks to level 0
        attn_level_idx = 0
        attn_mask_level = self._downsample_masks_to_level(
            outputs_mask_full, point, attn_level_idx, fine_to_lvl_maps
        )
        # attn mask: True = masked
        with torch.no_grad():
            lvl_point0, _ = point.levels[attn_level_idx]
            lvl_counts0 = offset2bincount(lvl_point0.offset).to(torch.long)
            attn_bool = torch.ones_like(attn_mask_level, dtype=torch.bool)
            for b in range(B):
                P_l = lvl_counts0[b].item()
                attn_bool[b, :, :P_l] = attn_mask_level[b, :, :P_l].sigmoid() < 0.5
        attn_mask = (
            attn_bool.unsqueeze(0).repeat(self.num_heads, 1, 1, 1).flatten(0, 1)
        )  # (B*H, Q, P_lvl)

        for i, blocks in enumerate(self.blocks):
            level_index = i % len(point.levels)
            q = blocks(
                q,
                kv=src[level_index][0],
                pos_q=query_embed,
                pos_k=pos[level_index][0],
                kv_mask=attn_mask,
            )

            decoder_q = self.decoder_norm(q)
            output_class = self.cls_pred(decoder_q)
            mask_embed = self.mask_embed(decoder_q)
            outputs_mask_full = torch.einsum(
                "bqd,bpd->bqp", mask_embed, fine_mask_features
            )

            # per-batch mask slices at finest resolution
            pred_masks_per_b = []
            for b in range(B):
                P_b = fine_counts[b].item()
                pred_masks_per_b.append(outputs_mask_full[b, :, :P_b].contiguous())

            preds_cls.append(output_class)
            preds_mask_list.append(pred_masks_per_b)

            # prepare attention mask for next block: downsample to next level
            next_level_index = (level_index + 1) % len(point.levels)
            attn_mask_level = self._downsample_masks_to_level(
                outputs_mask_full, point, next_level_index, fine_to_lvl_maps
            )
            with torch.no_grad():
                lvl_point_i, _ = point.levels[next_level_index]
                lvl_counts_i = offset2bincount(lvl_point_i.offset).to(torch.long)
                attn_bool = torch.ones_like(attn_mask_level, dtype=torch.bool)
                for b in range(B):
                    P_l = lvl_counts_i[b].item()
                    attn_bool[b, :, :P_l] = attn_mask_level[b, :, :P_l].sigmoid() < 0.5
            attn_mask = (
                attn_bool.unsqueeze(0).repeat(self.num_heads, 1, 1, 1).flatten(0, 1)
            )

        assert len(preds_cls) == self.depth + 1, (
            f"preds_cls should have length {self.depth + 1}, but has {len(preds_cls)}"
        )

        # last predictions
        out = {
            "pred_logits": preds_cls[-1],
            # final masks as list over batch as expected by InstanceSegLoss/Hungarian matcher
            "pred_masks": preds_mask_list[-1],
            # aux outputs per layer
            "aux_outputs": [
                {"pred_logits": c, "pred_masks": m}
                for c, m in zip(preds_cls[:-1], preds_mask_list[:-1])
            ],
        }
        # aggregated semantic logits for per-point supervision/inference (enable gradients)
        # Use log-sum-exp over queries of (class logits + mask logits) as in v1m1,
        # which yields proper unnormalized scores compatible with CE/Focal.
        mask_cls_final = preds_cls[-1]                  # (B, Q, C+1)
        cls_logits = mask_cls_final[..., :-1]           # drop no-object -> (B, Q, C)
        mask_logits_full = outputs_mask_full            # (B, Q, P_full)

        # combine per-query class and mask logits: (B, Q, C, P_full) -> logsumexp over Q
        combined = cls_logits.unsqueeze(3) + mask_logits_full.unsqueeze(2)
        sem_logits_full = torch.logsumexp(combined, dim=1)  # (B, C, P_full)

        # flatten to [sum(P_b), C]
        sem_list = []
        for b in range(B):
            P_b = fine_counts[b].item()
            sem_list.append(sem_logits_full[b, :, :P_b].transpose(0, 1).contiguous())  # (P_b, C)
        out["sem_seg_logits"] = torch.cat(sem_list, dim=0)
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_masks": b}
            for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
        ]

    def _forward_prediction_heads(
        self,
        q: torch.Tensor,
        point: Point,
        inverse: torch.Tensor,
        next_point: Point,
        level_index: int,
    ) -> torch.Tensor:
        """
        Deprecated: no longer used with the high-res mask attention path.
        """
        raise NotImplementedError(
            "legacy path disabled; use high-res mask attention flow."
        )


@MODELS.register_module("mask3former-v1m2")
class Mask3Former(PointModel):
    def __init__(
        self,
        num_classes,
        full_in_channels,
        hidden_channels,
        up_cast_level,
        up_cast_dims,
        num_heads,
        num_queries=32,
        backbone=None,
        criteria=None,
        loss_weights: dict = None,
        depth=3,
        mlp_ratio=4.0,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        layer_scale=None,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        pos_emb=True,
        # loss weighting
        loss_weight_bce=1.0,
        loss_weight_dice=1.0,
        cls_weight_matched=1.0,
        cls_weight_noobj=0.05,
        # semantic loss weights
        loss_weight_sem_ce=1.0,
        loss_weight_sem_focal=1.0,
        loss_weight_sem_dice=1.0,
        loss_weight_sem_lovasz=1.0,
    ):
        super(Mask3Former, self).__init__()
        self.backbone = build_model(backbone)  # PTv3
        self.enc_mode = self.backbone.enc_mode
        if not self.backbone.enc_mode:
            for m in self.backbone.dec.modules():
                if hasattr(m, "traceable"):
                    setattr(m, "traceable", True)
        self.criteria = build_criteria(criteria)
        self.loss_weights = loss_weights or {}

        self.up_cast_level = up_cast_level
        self.decoder = MaskQueryDecoder(
            up_cast_dims=up_cast_dims,
            full_in_channels=full_in_channels,
            hidden_channels=hidden_channels,
            up_cast_level=up_cast_level,
            num_heads=num_heads,
            num_queries=num_queries,
            num_classes=num_classes,
            depth=depth,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            layer_scale=layer_scale,
            norm_layer=norm_layer,
            act_layer=act_layer,
            pre_norm=pre_norm,
            enable_flash=enable_flash,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
            pos_emb=pos_emb,
            enc_mode=self.enc_mode,
        )

        # panoptic inference settings
        self.panoptic_conf_thresh = 0.5
        self.panoptic_visible_thresh = 0.5

        # semantic loss weights
        self.loss_weight_sem_ce = loss_weight_sem_ce
        self.loss_weight_sem_focal = loss_weight_sem_focal
        self.loss_weight_sem_dice = loss_weight_sem_dice
        self.loss_weight_sem_lovasz = loss_weight_sem_lovasz
        

    def _prepare_fpn(self, point: Point) -> Point:
        """
        the goal here is to grab features from different levels of the backbone
        (either the encoder for enc-only, or from decoder for enc-dec), and use them
        as K and V for cross-attention in the mask query decoder. Each "megalayer" of
        the transformer would include U tformer blocks, where U is the number of upcast levels.
        They would use KV in order of coarse --> fine. this megalayer would then be repeated a
        number of times.

        Positional encodings would be added to the features so the model can learn to
        attend to the correct locations.
        """

        assert not self.enc_mode, "enc-only mode not supported for now"

        # 1. upcast point to upcast_level
        upcast_level = 0
        levels = []
        pooling = "unpooling" if not self.enc_mode else "pooling"
        orig_point = point

        if self.enc_mode:
            levels.append((point, point.inverse))
        while f"{pooling}_parent" in point.keys():
            assert f"{pooling}_inverse" in point.keys()
            parent = point.pop(f"{pooling}_parent")
            inverse = point.pop(f"{pooling}_inverse")
            levels.append((parent, inverse))
            point = parent

            if self.enc_mode:
                upcast_level += 1
        if not self.enc_mode:
            levels.reverse()  # ensure coarse to fine
            levels = levels[: self.up_cast_level]
        orig_point.levels = levels
        return orig_point

    def forward(self, input_dict, return_point=False):
        """based on DefaultSegmentorV2 in pointcept/models/default.py"""
        point = Point(input_dict)
        point = self.backbone(point)
        point = self._prepare_fpn(point)
        out = self.decoder(point)

        return_dict = dict()
        if return_point:
            return_dict["point"] = point
        # train
        if self.training:
            # if instance-level loss is configured, supervise masks at every decoder layer
            criteria_list = getattr(self.criteria, "criteria", [])
            if any(
                getattr(c.__class__, "__name__", "") == "InstanceSegLoss"
                for c in criteria_list
            ):
                # collect masks and corresponding class logits from all layers: aux + final
                all_layer_masks = []
                all_layer_logits = []
                if "aux_outputs" in out and isinstance(out["aux_outputs"], list):
                    for aux in out["aux_outputs"]:
                        if isinstance(aux, dict) and "pred_masks" in aux and "pred_logits" in aux:
                            all_layer_masks.append(aux["pred_masks"])  # list per batch
                            all_layer_logits.append(aux["pred_logits"])  # (B, Q, C+1)
                # final layer
                all_layer_masks.append(out["pred_masks"])  # list per batch
                all_layer_logits.append(out["pred_logits"])  # (B, Q, C+1)

                # build component losses for logging (unweighted) and aggregate final weighted loss
                loss_total = out["pred_logits"].new_tensor(0.0)
                # instance (weighted + unweighted)
                loss_instance_total = out["pred_logits"].new_tensor(0.0)
                loss_instance_total_unw = out["pred_logits"].new_tensor(0.0)
                loss_instance_per_layer = []
                loss_instance_per_layer_unw = []
                # semantic components
                loss_sem_ce = None
                loss_sem_focal = None
                loss_sem_dice = None
                loss_sem_lovasz = None
                loss_sem_ce_unw = None
                loss_sem_focal_unw = None
                loss_sem_dice_unw = None
                loss_sem_lovasz_unw = None
                # pick instance criterion and init per-component totals
                inst_crit = None
                for c in criteria_list:
                    if getattr(c.__class__, "__name__", "") == "InstanceSegLoss":
                        inst_crit = c
                        break
                inst_bce_total = out["pred_logits"].new_tensor(0.0)
                inst_dice_total = out["pred_logits"].new_tensor(0.0)
                inst_cls_matched_total = out["pred_logits"].new_tensor(0.0)
                inst_cls_noobj_total = out["pred_logits"].new_tensor(0.0)
                for layer_idx, layer_masks in enumerate(all_layer_masks):
                    loss_instance_layer = out['pred_logits'].new_tensor(0.0)
                    loss_instance_layer_unw = out['pred_logits'].new_tensor(0.0)
                    if inst_crit is not None and hasattr(inst_crit, "compute_components"):
                        pred_pack = {"pred_masks": layer_masks, "pred_logits": all_layer_logits[layer_idx]}
                        comp = inst_crit.compute_components(pred_pack, input_dict)
                        # component weights (model-level override -> criterion defaults)
                        bce_w = self.loss_weights.get("InstanceSeg_BCE", getattr(inst_crit, "loss_weight_bce", 1.0))
                        dice_w = self.loss_weights.get("InstanceSeg_Dice", getattr(inst_crit, "loss_weight_dice", 1.0))
                        cls_m_w = self.loss_weights.get("InstanceSeg_ClsMatched", getattr(inst_crit, "cls_weight_matched", 1.0))
                        cls_no_w = self.loss_weights.get("InstanceSeg_ClsNoObj", getattr(inst_crit, "cls_weight_noobj", 0.0))
                        # unweighted layer instance: sum of components (for comparability)
                        li_unw = comp.get("bce", 0.0) + comp.get("dice", 0.0) + comp.get("cls_matched", 0.0) + comp.get("cls_noobj", 0.0)
                        # weighted layer instance
                        li = bce_w * comp.get("bce", 0.0) + dice_w * comp.get("dice", 0.0) + cls_m_w * comp.get("cls_matched", 0.0) + cls_no_w * comp.get("cls_noobj", 0.0)
                        loss_instance_layer_unw = loss_instance_layer_unw + li_unw
                        loss_instance_layer = loss_instance_layer + li
                        # accumulate per-component totals
                        if "bce" in comp:
                            inst_bce_total = inst_bce_total + comp["bce"]
                        if "dice" in comp:
                            inst_dice_total = inst_dice_total + comp["dice"]
                        if "cls_matched" in comp:
                            inst_cls_matched_total = inst_cls_matched_total + comp["cls_matched"]
                        if "cls_noobj" in comp:
                            inst_cls_noobj_total = inst_cls_noobj_total + comp["cls_noobj"]
                    else:
                        # fallback: use criterion scalar with global instance weight
                        for c in criteria_list:
                            if getattr(c.__class__, "__name__", "") == "InstanceSegLoss":
                                pred_pack = {"pred_masks": layer_masks, "pred_logits": all_layer_logits[layer_idx]}
                                li = c(pred_pack, input_dict)
                                inst_w = self.loss_weights.get("InstanceSegLoss", 1.0)
                                loss_instance_layer_unw = loss_instance_layer_unw + li
                                loss_instance_layer = loss_instance_layer + (inst_w * li)
                    loss_instance_total_unw = loss_instance_total_unw + loss_instance_layer_unw
                    loss_instance_total = loss_instance_total + loss_instance_layer
                    loss_instance_per_layer_unw.append(loss_instance_layer_unw)
                    loss_instance_per_layer.append(loss_instance_layer)
                loss_total = loss_total + loss_instance_total
                # optional semantic supervision if present
                if "segment" in input_dict and "sem_seg_logits" in out:
                    # reuse configured CE/Dice if present
                    for c in criteria_list:
                        name = getattr(c.__class__, "__name__", "")
                        if name in ("CrossEntropyLoss", "FocalLoss", "DiceLoss", "LovaszLoss"):
                            lraw = c(out["sem_seg_logits"], input_dict["segment"])  # type: ignore
                            crit_w = getattr(c, "loss_weight", 1.0)
                            lunw = lraw / crit_w if crit_w != 0 else lraw
                            mw = self.loss_weights.get(name, crit_w)
                            loss_total = loss_total + (mw * lunw)
                            if name == "CrossEntropyLoss":
                                loss_sem_ce = mw * lunw
                                loss_sem_ce_unw = lunw
                            elif name == "FocalLoss":
                                loss_sem_focal = mw * lunw
                                loss_sem_focal_unw = lunw
                            elif name == "DiceLoss":
                                loss_sem_dice = mw * lunw
                                loss_sem_dice_unw = lunw
                            elif name == "LovaszLoss":
                                loss_sem_lovasz = mw * lunw
                                loss_sem_lovasz_unw = lunw
                loss = loss_total
            else:
                # no instance loss configured; aggregate semantic losses with model-level weights if provided
                criteria_list = getattr(self.criteria, "criteria", [])
                loss_accum = out["pred_logits"].new_tensor(0.0)
                for c in criteria_list:
                    name = getattr(c.__class__, "__name__", "")
                    lraw = c(out["pred_logits"], input_dict["segment"])  # type: ignore
                    crit_w = getattr(c, "loss_weight", 1.0)
                    lunw = lraw / crit_w if crit_w != 0 else lraw
                    mw = self.loss_weights.get(name, crit_w)
                    loss_accum = loss_accum + (mw * lunw)
                loss = loss_accum
            return_dict["loss"] = loss
            # expose component losses for logger hook
            if 'loss' in return_dict:
                if 'loss_instance_total' in locals():
                    # log unweighted by default for comparability, and provide weighted as *_weighted
                    return_dict["loss_instance"] = loss_instance_total_unw
                    # return_dict["loss_instance_weighted"] = loss_instance_total
                    # per-component totals across layers
                    return_dict["loss_instance_bce"] = inst_bce_total
                    return_dict["loss_instance_dice"] = inst_dice_total
                    return_dict["loss_instance_cls_matched"] = inst_cls_matched_total
                    return_dict["loss_instance_cls_noobj"] = inst_cls_noobj_total
                    # per-layer instance losses
                    for idx, liu in enumerate(loss_instance_per_layer_unw):
                        return_dict[f"loss_instance_l{idx}"] = liu
                    for idx, liw in enumerate(loss_instance_per_layer):
                        return_dict[f"loss_instance_l{idx}_weighted"] = liw
                if 'loss_sem_ce' in locals() and loss_sem_ce is not None:
                    return_dict["loss_sem_ce"] = loss_sem_ce_unw
                    # return_dict["loss_sem_ce_weighted"] = loss_sem_ce
                if 'loss_sem_focal' in locals() and loss_sem_focal is not None:
                    return_dict["loss_sem_focal"] = loss_sem_focal_unw
                    # return_dict["loss_sem_focal_weighted"] = loss_sem_focal
                if 'loss_sem_dice' in locals() and loss_sem_dice is not None:
                    return_dict["loss_sem_dice"] = loss_sem_dice_unw
                    # return_dict["loss_sem_dice_weighted"] = loss_sem_dice
                if 'loss_sem_lovasz' in locals() and loss_sem_lovasz is not None:
                    return_dict["loss_sem_lovasz"] = loss_sem_lovasz_unw
                    # return_dict["loss_sem_lovasz_weighted"] = loss_sem_lovasz
        # eval
        elif "segment" in input_dict.keys():
            criteria_list = getattr(self.criteria, "criteria", [])
            if any(
                getattr(c.__class__, "__name__", "") == "InstanceSegLoss"
                for c in criteria_list
            ):
                all_layer_masks = []
                all_layer_logits = []
                if "aux_outputs" in out and isinstance(out["aux_outputs"], list):
                    for aux in out["aux_outputs"]:
                        if isinstance(aux, dict) and "pred_masks" in aux and "pred_logits" in aux:
                            all_layer_masks.append(aux["pred_masks"])
                            all_layer_logits.append(aux["pred_logits"])  # (B, Q, C+1)
                all_layer_masks.append(out["pred_masks"])
                all_layer_logits.append(out["pred_logits"])  # final

                loss_total = out["pred_logits"].new_tensor(0.0)
                inst_crit = None
                for c in criteria_list:
                    if getattr(c.__class__, "__name__", "") == "InstanceSegLoss":
                        inst_crit = c
                        break
                for layer_idx, layer_masks in enumerate(all_layer_masks):
                    if inst_crit is not None and hasattr(inst_crit, "compute_components"):
                        pred_pack = {"pred_masks": layer_masks, "pred_logits": all_layer_logits[layer_idx]}
                        comp = inst_crit.compute_components(pred_pack, input_dict)
                        bce_w = self.loss_weights.get("InstanceSeg_BCE", getattr(inst_crit, "loss_weight_bce", 1.0))
                        dice_w = self.loss_weights.get("InstanceSeg_Dice", getattr(inst_crit, "loss_weight_dice", 1.0))
                        cls_m_w = self.loss_weights.get("InstanceSeg_ClsMatched", getattr(inst_crit, "cls_weight_matched", 1.0))
                        cls_no_w = self.loss_weights.get("InstanceSeg_ClsNoObj", getattr(inst_crit, "cls_weight_noobj", 0.0))
                        li = bce_w * comp.get("bce", 0.0) + dice_w * comp.get("dice", 0.0) + cls_m_w * comp.get("cls_matched", 0.0) + cls_no_w * comp.get("cls_noobj", 0.0)
                        loss_total = loss_total + li
                    else:
                        for c in criteria_list:
                            if getattr(c.__class__, "__name__", "") == "InstanceSegLoss":
                                pred_pack = {"pred_masks": layer_masks, "pred_logits": all_layer_logits[layer_idx]}
                                li = c(pred_pack, input_dict)
                                inst_w = self.loss_weights.get("InstanceSegLoss", 1.0)
                                loss_total = loss_total + (inst_w * li)
                if "segment" in input_dict and "sem_seg_logits" in out:
                    for c in criteria_list:
                        name = getattr(c.__class__, "__name__", "")
                        if name in ("CrossEntropyLoss", "FocalLoss", "DiceLoss", "LovaszLoss"):
                            lraw = c(out["sem_seg_logits"], input_dict["segment"])  # type: ignore
                            crit_w = getattr(c, "loss_weight", 1.0)
                            lunw = lraw / crit_w if crit_w != 0 else lraw
                            mw = self.loss_weights.get(name, crit_w)
                            loss_total = loss_total + (mw * lunw)
                loss = loss_total
            else:
                # fall back to summing criteria with model-level weights if provided
                loss_accum = out["pred_logits"].new_tensor(0.0)
                for c in criteria_list:
                    name = getattr(c.__class__, "__name__", "")
                    lraw = c(out["pred_logits"], input_dict["segment"])  # type: ignore
                    crit_w = getattr(c, "loss_weight", 1.0)
                    lunw = lraw / crit_w if crit_w != 0 else lraw
                    mw = self.loss_weights.get(name, crit_w)
                    loss_accum = loss_accum + (mw * lunw)
                loss = loss_accum
            return_dict["loss"] = loss
            # use per-point semantic logits for evaluation
            if "sem_seg_logits" in out:
                return_dict["seg_logits"] = out["sem_seg_logits"]
            else:
                return_dict["seg_logits"] = out["pred_logits"]
            # panoptic inference (no overlaps)
            return_dict["panoptic"] = self._panoptic_from_queries(out["pred_logits"], out["pred_masks"])
        # test
        else:
            # use per-point semantic logits for evaluation
            if "sem_seg_logits" in out:
                return_dict["seg_logits"] = out["sem_seg_logits"]
            else:
                return_dict["seg_logits"] = out["pred_logits"]
            # panoptic inference (no overlaps)
            return_dict["panoptic"] = self._panoptic_from_queries(out["pred_logits"], out["pred_masks"])
        return return_dict

    def _panoptic_from_queries(self, pred_logits: torch.Tensor, pred_masks_list: List[torch.Tensor]):
        """
        Build panoptic segments from per-query class logits and mask logits.
        Filters out 'stuff' class (LED) if dataset names are available.
        """
        panoptic = []
        B = pred_logits.shape[0]
        # find LED class index if available
        led_idx = None
        try:
            names = self.trainer.cfg.data.names  # type: ignore[attr-defined]
            for i, nm in enumerate(names):
                if isinstance(nm, str) and nm.lower() == 'led':
                    led_idx = i
                    break
        except Exception:
            pass
        for b in range(B):
            logits_b = pred_logits[b]
            masks_b = pred_masks_list[b].sigmoid()
            scores_b, labels_b = F.softmax(logits_b, dim=-1).max(-1)
            no_obj_cls = logits_b.shape[-1] - 1
            keep = (labels_b != no_obj_cls) & (scores_b > self.panoptic_conf_thresh)
            kept_idx = torch.nonzero(keep, as_tuple=False).flatten()
            if kept_idx.numel() == 0:
                panoptic.append({
                    "segment_ids": torch.full((masks_b.shape[1],), -1, dtype=torch.long, device=masks_b.device),
                    "segments_info": []
                })
                continue
            kept_scores = scores_b[kept_idx]
            order = torch.argsort(kept_scores, descending=True)
            kept_idx = kept_idx[order]
            kept_labels = labels_b[kept_idx]
            kept_masks_bin = (masks_b[kept_idx] >= 0.5)

            P = kept_masks_bin.shape[1]
            occupied = torch.zeros(P, dtype=torch.bool, device=masks_b.device)
            seg_ids = torch.full((P,), -1, dtype=torch.long, device=masks_b.device)
            segments_info = []
            seg_id = 0
            for i, q in enumerate(kept_idx.tolist()):
                # filter out LED stuff class if index known
                if led_idx is not None and int(kept_labels[i].item()) == int(led_idx):
                    continue
                mask_bin = kept_masks_bin[i]
                area = mask_bin.sum().item()
                if area == 0:
                    continue
                visible = mask_bin & (~occupied)
                vis_area = visible.sum().item()
                if area > 0 and (vis_area / area) >= self.panoptic_visible_thresh:
                    seg_ids[visible] = seg_id
                    occupied |= mask_bin
                    segments_info.append({
                        "id": int(seg_id),
                        "category_id": int(kept_labels[i].item()),
                        "score": float(kept_scores[order[i]].item()) if kept_scores.numel() == kept_idx.numel() else float(scores_b[q].item()),
                    })
                    seg_id += 1
            panoptic.append({
                "segment_ids": seg_ids,
                "segments_info": segments_info,
            })
        return panoptic
