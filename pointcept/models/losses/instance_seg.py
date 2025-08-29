"""
Instance-level segmentation loss for point clouds using Hungarian matching.

Expected inputs:
- pred: dict with key "pred_masks" as list of length B; each Tensor has shape [Q, P_b]
- target: LongTensor of shape [sum(P_b)] or list[LongTensor[P_b]], per-point instance ids

This criterion computes a Hungarian assignment between queries and ground-truth
instances derived from per-point instance ids, then supervises the matched pairs
with BCE-with-logits and Dice losses over points (optionally subsampled).
"""

from typing import List, Dict, Union

import torch
import torch.nn.functional as F
from torch import nn

from pointcept.models.losses.builder import LOSSES
from pointcept.models.mask3former.matcher import HungarianMatcher as _HungarianMatcher  # type: ignore


def _dice_per_pair(pred_logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    """
    pred_logits: [K]
    target_mask: [K] in {0,1}
    returns scalar dice loss for the pair
    """
    prob = pred_logits.sigmoid()
    numerator = 2 * (prob * target_mask).sum()
    denominator = prob.sum() + target_mask.sum()
    return 1 - (numerator + 1) / (denominator + 1)


@LOSSES.register_module()
class InstanceSegLoss(nn.Module):
    def __init__(
        self,
        cost_mask: float = 1.0,
        cost_dice: float = 1.0,
        num_points: int = 0,
        ignore_index: int = -1,
        loss_weight_bce: float = 1.0,
        loss_weight_dice: float = 1.0,
        cls_weight_matched: float = 2.0,
        cls_weight_noobj: float = 0.1,
        truth_label: str = "segment",
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.loss_weight_bce = loss_weight_bce
        self.loss_weight_dice = loss_weight_dice
        self.cls_weight_matched = cls_weight_matched
        self.cls_weight_noobj = cls_weight_noobj

        # matcher used internally
        self.matcher = _HungarianMatcher(
            cost_class=0.0,
            cost_mask=cost_mask,
            cost_dice=cost_dice,
            num_points=num_points,
            ignore_index=ignore_index,
        )

        self.num_points = num_points
        self.truth_label = truth_label

    def _split_targets(
        self, targets: Union[torch.Tensor, List[torch.Tensor]], counts: List[int]
    ) -> List[Dict[str, torch.Tensor]]:
        if isinstance(targets, torch.Tensor):
            # accept 1D [N] or 2D column [N,1]
            if targets.dim() == 2 and targets.shape[1] == 1:
                targets = targets.squeeze(1)
            assert targets.dim() == 1
            splits: List[torch.Tensor] = []
            start = 0
            for c in counts:
                splits.append(targets[start : start + c])
                start += c
            return [{"labels": t} for t in splits]
        else:
            # ensure list elements are 1D
            out: List[Dict[str, torch.Tensor]] = []
            for t in targets:
                if isinstance(t, torch.Tensor) and t.dim() == 2 and t.shape[1] == 1:
                    t = t.squeeze(1)
                out.append({"labels": t})
            return out

    def forward(self, pred: Dict[str, List[torch.Tensor]], input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        assert isinstance(pred, dict) and "pred_masks" in pred, "pred must be a dict with key 'pred_masks'"
        assert self.truth_label in input_dict, f"input_dict must contain key '{self.truth_label}'"
        pred_masks_list: List[torch.Tensor] = pred["pred_masks"]
        target: Union[torch.Tensor, List[torch.Tensor]] = input_dict[self.truth_label]
        counts = [pm.shape[1] for pm in pred_masks_list]
        targets_list = self._split_targets(target, counts)

        # compute Hungarian matching
        indices = self.matcher({"pred_masks": pred_masks_list}, targets_list)

        # aggregate losses over matched pairs
        total_bce = pred_masks_list[0].new_tensor(0.0)
        total_dice = pred_masks_list[0].new_tensor(0.0)
        total_pairs = 0
        total_cls = pred_masks_list[0].new_tensor(0.0)
        total_cls_norm = pred_masks_list[0].new_tensor(0.0)

        for b, (pm_b, tgt_b, (idx_q, idx_gt)) in enumerate(zip(pred_masks_list, targets_list, indices)):
            if idx_q.numel() == 0:
                continue
            labels_b_full = tgt_b["labels"].to(pm_b.device)
            # filter ignore on points dimension
            if self.ignore_index is not None:
                valid_mask = labels_b_full != self.ignore_index
            else:
                valid_mask = torch.ones_like(labels_b_full, dtype=torch.bool)
            labels_b = labels_b_full[valid_mask]
            pm_b = pm_b[:, valid_mask]

            if labels_b.numel() == 0:
                continue

            uniq_ids, inverse = torch.unique(labels_b, sorted=True, return_inverse=True)
            # optional subsampling for efficiency
            K = pm_b.shape[1]
            sel = None
            if self.num_points and self.num_points > 0 and K > self.num_points:
                sel = torch.randint(0, K, (self.num_points,), device=pm_b.device)
                pm_b = pm_b[:, sel]
                inverse = inverse[sel]

            # build one-hot mask matrix for gt instances: [J, K]
            num_inst = uniq_ids.numel()
            targets_mat = F.one_hot(inverse, num_classes=num_inst).to(dtype=pm_b.dtype).T

            # gather matched predictions and targets
            idx_q = idx_q.to(pm_b.device).long()
            idx_gt = idx_gt.to(pm_b.device).long()
            pred_sel = pm_b[idx_q]  # [M, K]
            gt_sel = targets_mat[idx_gt]  # [M, K]

            # BCE with logits per pair
            bce = F.binary_cross_entropy_with_logits(pred_sel, gt_sel, reduction="none").mean(dim=1)
            total_bce = total_bce + bce.sum()

            # Dice per pair
            prob = pred_sel.sigmoid()
            num = 2 * (prob * gt_sel).sum(dim=1)
            den = prob.sum(dim=1) + gt_sel.sum(dim=1)
            dice = 1 - (num + 1) / (den + 1)
            total_dice = total_dice + dice.sum()

            total_pairs += pred_sel.shape[0]

            # optional classification loss if logits are provided and per-point semantic labels exist
            if "pred_logits" in pred and "segment" in input_dict:
                logits_b = pred["pred_logits"][b]  # [Q, C+1]
                C_plus_1 = logits_b.shape[-1]
                C = C_plus_1 - 1
                # derive per-instance class by majority vote over per-point semantic labels
                seg_all = input_dict["segment"].to(pm_b.device)
                # split per batch to full P_b, then apply same filtering/subsampling as masks
                if isinstance(seg_all, torch.Tensor):
                    start = sum(counts[:b])
                    end = start + counts[b]
                    seg_b_full = seg_all[start:end]
                else:
                    seg_b_full = seg_all[b]
                if seg_b_full.dim() == 2 and seg_b_full.shape[1] == 1:
                    seg_b_full = seg_b_full.squeeze(1)
                # apply ignore filter
                seg_b = seg_b_full[valid_mask]
                # apply optional subsampling consistently
                if sel is not None:
                    seg_b = seg_b[sel]
                uniq_ids, inverse = torch.unique(labels_b, sorted=True, return_inverse=True)
                num_inst = uniq_ids.numel()
                if num_inst > 0:
                    # compute majority class per instance
                    inst_class = seg_b.new_zeros((num_inst,), dtype=torch.long)
                    for j in range(num_inst):
                        cls_vals = seg_b[inverse == j]
                        if cls_vals.numel() == 0:
                            inst_class[j] = 0
                        else:
                            # bincount over valid classes [0..C-1]
                            bc = torch.bincount(torch.clamp(cls_vals, 0, C - 1), minlength=C)
                            inst_class[j] = torch.argmax(bc)

                    # matched queries classification loss
                    if idx_q.numel() > 0:
                        logits_matched = logits_b[idx_q.long(), :C]
                        target_matched = inst_class[idx_gt.long()].clamp(0, C - 1)
                        cls_loss_matched = F.cross_entropy(logits_matched, target_matched, reduction="mean")
                        total_cls = total_cls + self.cls_weight_matched * cls_loss_matched
                        total_cls_norm = total_cls_norm + 1.0

                    # no-object classification loss for unmatched queries
                    Q = logits_b.shape[0]
                    if Q > 0:
                        mask_unmatched = torch.ones(Q, dtype=torch.bool, device=logits_b.device)
                        mask_unmatched[idx_q.long()] = False
                        if mask_unmatched.any():
                            logits_unmatched = logits_b[mask_unmatched]
                            target_noobj = logits_unmatched.new_full((logits_unmatched.shape[0],), C, dtype=torch.long)
                            cls_loss_noobj = F.cross_entropy(logits_unmatched, target_noobj, reduction="mean")
                            total_cls = total_cls + self.cls_weight_noobj * cls_loss_noobj
                            total_cls_norm = total_cls_norm + 1.0

        denom = max(total_pairs, 1)
        loss_masks = self.loss_weight_bce * (total_bce / denom) + self.loss_weight_dice * (total_dice / denom)
        if total_cls_norm > 0:
            loss = loss_masks + (total_cls / total_cls_norm)
        else:
            loss = loss_masks

        return loss

    def compute_components(self, pred: Dict[str, List[torch.Tensor]], input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Returns unweighted component losses for logging and model-level weighting:
          - bce: mean BCE over matched pairs (no criterion weights)
          - dice: mean Dice over matched pairs (no criterion weights)
          - cls_matched: mean CE for matched queries vs instance class (if any)
          - cls_noobj: mean CE for unmatched queries vs no-object (if any)
        Also returns counts for reference.
        """
        assert isinstance(pred, dict) and "pred_masks" in pred
        assert self.truth_label in input_dict
        pred_masks_list: List[torch.Tensor] = pred["pred_masks"]
        target: Union[torch.Tensor, List[torch.Tensor]] = input_dict[self.truth_label]
        counts = [pm.shape[1] for pm in pred_masks_list]
        targets_list = self._split_targets(target, counts)

        # Matching (same as forward)
        indices = self.matcher({"pred_masks": pred_masks_list}, targets_list)

        # Aggregates
        total_bce = pred_masks_list[0].new_tensor(0.0)
        total_dice = pred_masks_list[0].new_tensor(0.0)
        total_pairs = 0

        total_ce_matched = pred_masks_list[0].new_tensor(0.0)
        count_ce_matched = pred_masks_list[0].new_tensor(0.0)
        total_ce_noobj = pred_masks_list[0].new_tensor(0.0)
        count_ce_noobj = pred_masks_list[0].new_tensor(0.0)

        C_cache = None

        for b, (pm_b, tgt_b, (idx_q, idx_gt)) in enumerate(zip(pred_masks_list, targets_list, indices)):
            labels_b_full = tgt_b["labels"].to(pm_b.device)
            # filter ignore on points dimension
            if self.ignore_index is not None:
                valid_mask = labels_b_full != self.ignore_index
            else:
                valid_mask = torch.ones_like(labels_b_full, dtype=torch.bool)
            labels_b = labels_b_full[valid_mask]
            pm_b = pm_b[:, valid_mask]

            if labels_b.numel() == 0:
                # still may have logits for classification no-object
                labels_b = labels_b
            else:
                uniq_ids, inverse = torch.unique(labels_b, sorted=True, return_inverse=True)
                # optional subsampling for efficiency
                K = pm_b.shape[1]
                sel = None
                if self.num_points and self.num_points > 0 and K > self.num_points:
                    sel = torch.randint(0, K, (self.num_points,), device=pm_b.device)
                    pm_b = pm_b[:, sel]
                    inverse = inverse[sel]

                # build one-hot mask matrix for gt instances: [J, K]
                num_inst = uniq_ids.numel()
                if num_inst > 0:
                    targets_mat = F.one_hot(inverse, num_classes=num_inst).to(dtype=pm_b.dtype).T

                    # gather matched predictions and targets
                    if idx_q.numel() > 0:
                        idx_q = idx_q.to(pm_b.device).long()
                        idx_gt = idx_gt.to(pm_b.device).long()
                        pred_sel = pm_b[idx_q]  # [M, K]
                        gt_sel = targets_mat[idx_gt]  # [M, K]

                        # BCE per pair
                        bce = F.binary_cross_entropy_with_logits(pred_sel, gt_sel, reduction="none").mean(dim=1)
                        total_bce = total_bce + bce.sum()

                        # Dice per pair
                        prob = pred_sel.sigmoid()
                        num = 2 * (prob * gt_sel).sum(dim=1)
                        den = prob.sum(dim=1) + gt_sel.sum(dim=1)
                        dice = 1 - (num + 1) / (den + 1)
                        total_dice = total_dice + dice.sum()

                        total_pairs += pred_sel.shape[0]

            # classification components (requires logits and semantic labels)
            if "pred_logits" in pred and "segment" in input_dict:
                logits_b = pred["pred_logits"][b]  # [Q, C+1]
                C_plus_1 = logits_b.shape[-1]
                C = C_plus_1 - 1
                C_cache = C if C_cache is None else C_cache

                seg_all = input_dict["segment"].to(pm_b.device)
                if isinstance(seg_all, torch.Tensor):
                    start = sum(counts[:b])
                    end = start + counts[b]
                    seg_b_full = seg_all[start:end]
                else:
                    seg_b_full = seg_all[b]
                if seg_b_full.dim() == 2 and seg_b_full.shape[1] == 1:
                    seg_b_full = seg_b_full.squeeze(1)
                seg_b = seg_b_full[valid_mask]
                if labels_b.numel() > 0:
                    uniq_ids, inverse = torch.unique(labels_b, sorted=True, return_inverse=True)
                    # consistent subsampling if applied above
                    if 'sel' in locals() and sel is not None:
                        seg_b = seg_b[sel]
                    num_inst = uniq_ids.numel()
                    if num_inst > 0 and idx_q.numel() > 0:
                        inst_class = seg_b.new_zeros((num_inst,), dtype=torch.long)
                        for j in range(num_inst):
                            cls_vals = seg_b[inverse == j]
                            if cls_vals.numel() == 0:
                                inst_class[j] = 0
                            else:
                                bc = torch.bincount(torch.clamp(cls_vals, 0, C - 1), minlength=C)
                                inst_class[j] = torch.argmax(bc)
                        logits_matched = logits_b[idx_q.long(), :C]
                        target_matched = inst_class[idx_gt.long()].clamp(0, C - 1)
                        ce_matched = F.cross_entropy(logits_matched, target_matched, reduction="mean")
                        total_ce_matched = total_ce_matched + ce_matched
                        count_ce_matched = count_ce_matched + 1.0

                # unmatched -> no-object CE
                Q = logits_b.shape[0]
                if Q > 0:
                    mask_unmatched = torch.ones(Q, dtype=torch.bool, device=logits_b.device)
                    if idx_q.numel() > 0:
                        mask_unmatched[idx_q.long()] = False
                    if mask_unmatched.any():
                        logits_unmatched = logits_b[mask_unmatched]
                        target_noobj = logits_unmatched.new_full((logits_unmatched.shape[0],), C, dtype=torch.long)
                        ce_noobj = F.cross_entropy(logits_unmatched, target_noobj, reduction="mean")
                        total_ce_noobj = total_ce_noobj + ce_noobj
                        count_ce_noobj = count_ce_noobj + 1.0

        denom_pairs = max(int(total_pairs), 1)
        comp = {
            "bce": total_bce / denom_pairs,
            "dice": total_dice / denom_pairs,
            "cls_matched": (total_ce_matched / count_ce_matched) if count_ce_matched > 0 else total_bce.new_tensor(0.0),
            "cls_noobj": (total_ce_noobj / count_ce_noobj) if count_ce_noobj > 0 else total_bce.new_tensor(0.0),
            "num_pairs": total_pairs,
            "num_cls_matched": count_ce_matched,
            "num_cls_noobj": count_ce_noobj,
        }
        return comp
