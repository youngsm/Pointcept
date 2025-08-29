"""
Evaluate Hook

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import numpy as np
import wandb
import torch
import torch.distributed as dist
import pointops
from uuid import uuid4

import pointcept.utils.comm as comm
from pointcept.utils.misc import intersection_and_union_gpu

from .default import HookBase
from .builder import HOOKS
from pointcept.models.utils.structure import Point

@HOOKS.register_module()
class ClsEvaluator(HookBase):
    def after_epoch(self):
        if self.trainer.cfg.evaluate:
            self.eval()

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()
        for i, input_dict in enumerate(self.trainer.val_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                output_dict = self.trainer.model(input_dict)
            output = output_dict["cls_logits"]
            loss = output_dict["loss"]
            pred = output.max(1)[1]
            label = input_dict["category"]
            intersection, union, target = intersection_and_union_gpu(
                pred,
                label,
                self.trainer.cfg.data.num_classes,
                self.trainer.cfg.data.ignore_index,
            )
            if comm.get_world_size() > 1:
                dist.all_reduce(intersection), dist.all_reduce(union), dist.all_reduce(
                    target
                )
            intersection, union, target = (
                intersection.cpu().numpy(),
                union.cpu().numpy(),
                target.cpu().numpy(),
            )
            # Here there is no need to sync since sync happened in dist.all_reduce
            self.trainer.storage.put_scalar("val_intersection", intersection)
            self.trainer.storage.put_scalar("val_union", union)
            self.trainer.storage.put_scalar("val_target", target)
            self.trainer.storage.put_scalar("val_loss", loss.item())
            self.trainer.logger.info(
                "Test: [{iter}/{max_iter}] "
                "Loss {loss:.4f} ".format(
                    iter=i + 1, max_iter=len(self.trainer.val_loader), loss=loss.item()
                )
            )
        loss_avg = self.trainer.storage.history("val_loss").avg
        intersection = self.trainer.storage.history("val_intersection").total
        union = self.trainer.storage.history("val_union").total
        target = self.trainer.storage.history("val_target").total
        iou_class = intersection / (union + 1e-10)
        acc_class = intersection / (target + 1e-10)
        m_iou = np.mean(iou_class)
        m_acc = np.mean(acc_class)
        all_acc = sum(intersection) / (sum(target) + 1e-10)
        self.trainer.logger.info(
            "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(
                m_iou, m_acc, all_acc
            )
        )
        for i in range(self.trainer.cfg.data.num_classes):
            self.trainer.logger.info(
                "Class_{idx}-{name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                    idx=i,
                    name=self.trainer.cfg.data.names[i],
                    iou=iou_class[i],
                    accuracy=acc_class[i],
                )
            )
        current_epoch = self.trainer.epoch + 1
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/loss", loss_avg, current_epoch)
            self.trainer.writer.add_scalar("val/mIoU", m_iou, current_epoch)
            self.trainer.writer.add_scalar("val/mAcc", m_acc, current_epoch)
            self.trainer.writer.add_scalar("val/allAcc", all_acc, current_epoch)
        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = all_acc  # save for saver
        self.trainer.comm_info["current_metric_name"] = "allAcc"  # save for saver


@HOOKS.register_module()
class SemSegEvaluator(HookBase):
    def __init__(self, write_cls_iou=False, every_n_steps=0):
        self.write_cls_iou = write_cls_iou
        self.every_n_steps = every_n_steps

    def after_step(self):
        if self.trainer.cfg.evaluate and self.every_n_steps > 0:
            global_iter = self.trainer.comm_info['iter'] + self.trainer.comm_info['iter_per_epoch'] * self.trainer.comm_info['epoch']
            if (global_iter + 1) % self.every_n_steps == 0:
                self.eval()

    def after_epoch(self):
        if self.trainer.cfg.evaluate and self.every_n_steps == 0:
            self.eval()

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()
        
        # Store predictions and ground truth for computing metrics
        all_preds = []
        all_segments = []
        
        for i, input_dict in enumerate(self.trainer.val_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                output_dict = self.trainer.model(input_dict)
            output = output_dict["seg_logits"]
            loss = output_dict["loss"]
            pred = output.max(1)[1]
            segment = input_dict["segment"]
            if "origin_coord" in input_dict.keys():
                idx, _ = pointops.knn_query(
                    1,
                    input_dict["coord"].float(),
                    input_dict["offset"].int(),
                    input_dict["origin_coord"].float(),
                    input_dict["origin_offset"].int(),
                )
                pred = pred[idx.flatten().long()]
                segment = input_dict["origin_segment"]

            segment = segment.squeeze(-1)
            
            # Store predictions and ground truth
            all_preds.append(pred.cpu())
            all_segments.append(segment.cpu())
            
            intersection, union, target = intersection_and_union_gpu(
                pred,
                segment,
                self.trainer.cfg.data.num_classes,
                self.trainer.cfg.data.ignore_index,
            )
            if comm.get_world_size() > 1:
                dist.all_reduce(intersection), dist.all_reduce(union), dist.all_reduce(
                    target
                )
            intersection, union, target = (
                intersection.cpu().numpy(),
                union.cpu().numpy(),
                target.cpu().numpy(),
            )
            # Here there is no need to sync since sync happened in dist.all_reduce
            self.trainer.storage.put_scalar("val_intersection", intersection)
            self.trainer.storage.put_scalar("val_union", union)
            self.trainer.storage.put_scalar("val_target", target)
            self.trainer.storage.put_scalar("val_loss", loss.item())
            info = "Test: [{iter}/{max_iter}] ".format(
                iter=i + 1, max_iter=len(self.trainer.val_loader)
            )
            if "origin_coord" in input_dict.keys():
                info = "Interp. " + info
            self.trainer.logger.info(info + f"Loss {loss.item():.4f} ")
        
        # Compute metrics from all predictions and ground truth
        if comm.get_world_size() > 1:
            all_preds_gathered = comm.gather(all_preds, dst=0)
            all_segments_gathered = comm.gather(all_segments, dst=0)
            if comm.get_rank() == 0:
                all_preds = [p for preds in all_preds_gathered for p in preds]
                all_segments = [s for segments in all_segments_gathered for s in segments]
        
        # Concatenate all predictions and ground truth
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_segments = torch.cat(all_segments, dim=0).numpy()
        
        # Compute per-class metrics
        num_classes = self.trainer.cfg.data.num_classes
        precision_class = np.zeros(num_classes)
        recall_class = np.zeros(num_classes)
        f1_class = np.zeros(num_classes)
        
        for i in range(num_classes):
            # True positives, false positives, false negatives
            pred_i = (all_preds == i)
            gt_i = (all_segments == i)
            if gt_i.sum() > 0 or pred_i.sum() > 0:
                tp = np.logical_and(pred_i, gt_i).sum()
                fp = np.logical_and(pred_i, np.logical_not(gt_i)).sum()
                fn = np.logical_and(np.logical_not(pred_i), gt_i).sum()
                
                precision = tp / (tp + fp + 1e-10)
                recall = tp / (tp + fn + 1e-10)
                f1 = 2 * precision * recall / (precision + recall + 1e-10)
                
                precision_class[i] = precision
                recall_class[i] = recall
                f1_class[i] = f1
        
        m_precision = np.mean(precision_class)
        m_recall = np.mean(recall_class)
        m_f1 = np.mean(f1_class)
        
        # Get IoU and Acc from storage
        loss_avg = self.trainer.storage.history("val_loss").avg
        intersection = self.trainer.storage.history("val_intersection").total
        union = self.trainer.storage.history("val_union").total
        target = self.trainer.storage.history("val_target").total
        iou_class = intersection / (union + 1e-10)
        acc_class = intersection / (target + 1e-10)
        m_iou = np.mean(iou_class)
        m_acc = np.mean(acc_class)
        all_acc = sum(intersection) / (sum(target) + 1e-10)
        
        self.trainer.logger.info(
            "Val result: mIoU/mAcc/allAcc/mPrec/mRec/mF1 {:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f}.".format(
                m_iou, m_acc, all_acc, m_precision, m_recall, m_f1
            )
        )
        # Create a pretty table with per-class metrics
        table_header = "| Class ID | Class Name | IoU | Accuracy | Precision | Recall | F1 |"
        table_separator = "|" + "-" * 10 + "|" + "-" * 12 + "|" + "-" * 8 + "|" + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 8 + "|" + "-" * 6 + "|"
        
        self.trainer.logger.info("Per-class metrics:")
        self.trainer.logger.info(table_header)
        self.trainer.logger.info(table_separator)
        
        for i in range(self.trainer.cfg.data.num_classes):
            self.trainer.logger.info(
                "| {idx:8d} | {name:10s} | {iou:.4f} | {accuracy:.4f} | {precision:.4f} | {recall:.4f} | {f1:.4f} |".format(
                    idx=i,
                    name=self.trainer.cfg.data.names[i],
                    iou=iou_class[i],
                    accuracy=acc_class[i],
                    precision=precision_class[i],
                    recall=recall_class[i],
                    f1=f1_class[i]
                )
            )
        current_iter = self.trainer.comm_info['iter']+1  # noqa: F841
        if self.trainer.writer is not None:
            # wandb.log({"val/loss": loss_avg, "val/mIoU": m_iou, "val/mAcc": m_acc, "val/allAcc": all_acc, "val/mPrecision": m_precision, "val/mRecall": m_recall, "val/mF1": m_f1})
            self.trainer.writer.add_scalar("val/loss", loss_avg, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar("val/mIoU", m_iou, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar("val/mAcc", m_acc, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar("val/allAcc", all_acc, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar("val/mPrecision", m_precision, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar("val/mRecall", m_recall, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar("val/mF1", m_f1, self.trainer.writer.run.step)
            if self.write_cls_iou:
                for i in range(self.trainer.cfg.data.num_classes):
                    self.trainer.writer.add_scalar(
                        f"val/cls_{i}-{self.trainer.cfg.data.names[i]} IoU",
                        iou_class[i],
                        self.trainer.writer.run.step
                    )
                    self.trainer.writer.add_scalar(
                        f"val/cls_{i}-{self.trainer.cfg.data.names[i]} F1",
                        f1_class[i],
                        self.trainer.writer.run.step
                    )

                    self.trainer.writer.add_scalar(
                        f"val/cls_{i}-{self.trainer.cfg.data.names[i]} Precision",
                        precision_class[i],
                        self.trainer.writer.run.step
                    )

                    self.trainer.writer.add_scalar(
                        f"val/cls_{i}-{self.trainer.cfg.data.names[i]} Recall",
                        recall_class[i],
                        self.trainer.writer.run.step
                    )
        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = m_iou  # save for saver
        self.trainer.comm_info["current_metric_name"] = "mIoU"  # save for saver
        self.trainer.model.train()

    def after_train(self):
        self.trainer.logger.info(
            "Best {}: {:.4f}".format("mIoU", self.trainer.best_metric_value)
        )


@HOOKS.register_module()
class InsSegEvaluator(HookBase):
    def __init__(self, segment_ignore_index=(-1,), instance_ignore_index=-1):
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

        self.valid_class_names = None  # update in before train
        self.overlaps = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
        self.min_region_sizes = 100
        self.distance_threshes = float("inf")
        self.distance_confs = -float("inf")

    def before_train(self):
        self.valid_class_names = [
            self.trainer.cfg.data.names[i]
            for i in range(self.trainer.cfg.data.num_classes)
            if i not in self.segment_ignore_index
        ]

    def after_epoch(self):
        if self.trainer.cfg.evaluate:
            self.eval()

    def associate_instances(self, pred, segment, instance):
        segment = segment.cpu().numpy()
        instance = instance.cpu().numpy()
        void_mask = np.in1d(segment, self.segment_ignore_index)

        assert (
            pred["pred_classes"].shape[0]
            == pred["pred_scores"].shape[0]
            == pred["pred_masks"].shape[0]
        )
        assert pred["pred_masks"].shape[1] == segment.shape[0] == instance.shape[0]
        # get gt instances
        gt_instances = dict()
        for i in range(self.trainer.cfg.data.num_classes):
            if i not in self.segment_ignore_index:
                gt_instances[self.trainer.cfg.data.names[i]] = []
        instance_ids, idx, counts = np.unique(
            instance, return_index=True, return_counts=True
        )
        segment_ids = segment[idx]
        for i in range(len(instance_ids)):
            if instance_ids[i] == self.instance_ignore_index:
                continue
            if segment_ids[i] in self.segment_ignore_index:
                continue
            gt_inst = dict()
            gt_inst["instance_id"] = instance_ids[i]
            gt_inst["segment_id"] = segment_ids[i]
            gt_inst["dist_conf"] = 0.0
            gt_inst["med_dist"] = -1.0
            gt_inst["vert_count"] = counts[i]
            gt_inst["matched_pred"] = []
            gt_instances[self.trainer.cfg.data.names[segment_ids[i]]].append(gt_inst)

        # get pred instances and associate with gt
        pred_instances = dict()
        for i in range(self.trainer.cfg.data.num_classes):
            if i not in self.segment_ignore_index:
                pred_instances[self.trainer.cfg.data.names[i]] = []
        instance_id = 0
        for i in range(len(pred["pred_classes"])):
            if pred["pred_classes"][i] in self.segment_ignore_index:
                continue
            pred_inst = dict()
            pred_inst["uuid"] = uuid4()
            pred_inst["instance_id"] = instance_id
            pred_inst["segment_id"] = pred["pred_classes"][i]
            pred_inst["confidence"] = pred["pred_scores"][i]
            pred_inst["mask"] = np.not_equal(pred["pred_masks"][i], 0)
            pred_inst["vert_count"] = np.count_nonzero(pred_inst["mask"])
            pred_inst["void_intersection"] = np.count_nonzero(
                np.logical_and(void_mask, pred_inst["mask"])
            )
            if pred_inst["vert_count"] < self.min_region_sizes:
                continue  # skip if empty
            segment_name = self.trainer.cfg.data.names[pred_inst["segment_id"]]
            matched_gt = []
            for gt_idx, gt_inst in enumerate(gt_instances[segment_name]):
                intersection = np.count_nonzero(
                    np.logical_and(
                        instance == gt_inst["instance_id"], pred_inst["mask"]
                    )
                )
                if intersection > 0:
                    gt_inst_ = gt_inst.copy()
                    pred_inst_ = pred_inst.copy()
                    gt_inst_["intersection"] = intersection
                    pred_inst_["intersection"] = intersection
                    matched_gt.append(gt_inst_)
                    gt_inst["matched_pred"].append(pred_inst_)
            pred_inst["matched_gt"] = matched_gt
            pred_instances[segment_name].append(pred_inst)
            instance_id += 1
        return gt_instances, pred_instances

    def evaluate_matches(self, scenes):
        overlaps = self.overlaps
        min_region_sizes = [self.min_region_sizes]
        dist_threshes = [self.distance_threshes]
        dist_confs = [self.distance_confs]

        # results: class x overlap
        ap_table = np.zeros(
            (len(dist_threshes), len(self.valid_class_names), len(overlaps)), float
        )
        for di, (min_region_size, distance_thresh, distance_conf) in enumerate(
            zip(min_region_sizes, dist_threshes, dist_confs)
        ):
            for oi, overlap_th in enumerate(overlaps):
                pred_visited = {}
                for scene in scenes:
                    for _ in scene["pred"]:
                        for label_name in self.valid_class_names:
                            for p in scene["pred"][label_name]:
                                if "uuid" in p:
                                    pred_visited[p["uuid"]] = False
                for li, label_name in enumerate(self.valid_class_names):
                    y_true = np.empty(0)
                    y_score = np.empty(0)
                    hard_false_negatives = 0
                    has_gt = False
                    has_pred = False
                    for scene in scenes:
                        pred_instances = scene["pred"][label_name]
                        gt_instances = scene["gt"][label_name]
                        # filter groups in ground truth
                        gt_instances = [
                            gt
                            for gt in gt_instances
                            if gt["vert_count"] >= min_region_size
                            and gt["med_dist"] <= distance_thresh
                            and gt["dist_conf"] >= distance_conf
                        ]
                        if gt_instances:
                            has_gt = True
                        if pred_instances:
                            has_pred = True

                        cur_true = np.ones(len(gt_instances))
                        cur_score = np.ones(len(gt_instances)) * (-float("inf"))
                        cur_match = np.zeros(len(gt_instances), dtype=bool)
                        # collect matches
                        for gti, gt in enumerate(gt_instances):
                            found_match = False
                            for pred in gt["matched_pred"]:
                                # greedy assignments
                                if pred_visited[pred["uuid"]]:
                                    continue
                                overlap = float(pred["intersection"]) / (
                                    gt["vert_count"]
                                    + pred["vert_count"]
                                    - pred["intersection"]
                                )
                                if overlap > overlap_th:
                                    confidence = pred["confidence"]
                                    # if already have a prediction for this gt,
                                    # the prediction with the lower score is automatically a false positive
                                    if cur_match[gti]:
                                        max_score = max(cur_score[gti], confidence)
                                        min_score = min(cur_score[gti], confidence)
                                        cur_score[gti] = max_score
                                        # append false positive
                                        cur_true = np.append(cur_true, 0)
                                        cur_score = np.append(cur_score, min_score)
                                        cur_match = np.append(cur_match, True)
                                    # otherwise set score
                                    else:
                                        found_match = True
                                        cur_match[gti] = True
                                        cur_score[gti] = confidence
                                        pred_visited[pred["uuid"]] = True
                            if not found_match:
                                hard_false_negatives += 1
                        # remove non-matched ground truth instances
                        cur_true = cur_true[cur_match]
                        cur_score = cur_score[cur_match]

                        # collect non-matched predictions as false positive
                        for pred in pred_instances:
                            found_gt = False
                            for gt in pred["matched_gt"]:
                                overlap = float(gt["intersection"]) / (
                                    gt["vert_count"]
                                    + pred["vert_count"]
                                    - gt["intersection"]
                                )
                                if overlap > overlap_th:
                                    found_gt = True
                                    break
                            if not found_gt:
                                num_ignore = pred["void_intersection"]
                                for gt in pred["matched_gt"]:
                                    if gt["segment_id"] in self.segment_ignore_index:
                                        num_ignore += gt["intersection"]
                                    # small ground truth instances
                                    if (
                                        gt["vert_count"] < min_region_size
                                        or gt["med_dist"] > distance_thresh
                                        or gt["dist_conf"] < distance_conf
                                    ):
                                        num_ignore += gt["intersection"]
                                proportion_ignore = (
                                    float(num_ignore) / pred["vert_count"]
                                )
                                # if not ignored append false positive
                                if proportion_ignore <= overlap_th:
                                    cur_true = np.append(cur_true, 0)
                                    confidence = pred["confidence"]
                                    cur_score = np.append(cur_score, confidence)

                        # append to overall results
                        y_true = np.append(y_true, cur_true)
                        y_score = np.append(y_score, cur_score)

                    # compute average precision
                    if has_gt and has_pred:
                        # compute precision recall curve first

                        # sorting and cumsum
                        score_arg_sort = np.argsort(y_score)
                        y_score_sorted = y_score[score_arg_sort]
                        y_true_sorted = y_true[score_arg_sort]
                        y_true_sorted_cumsum = np.cumsum(y_true_sorted)

                        # unique thresholds
                        (thresholds, unique_indices) = np.unique(
                            y_score_sorted, return_index=True
                        )
                        num_prec_recall = len(unique_indices) + 1

                        # prepare precision recall
                        num_examples = len(y_score_sorted)
                        # https://github.com/ScanNet/ScanNet/pull/26
                        # all predictions are non-matched but also all of them are ignored and not counted as FP
                        # y_true_sorted_cumsum is empty
                        # num_true_examples = y_true_sorted_cumsum[-1]
                        num_true_examples = (
                            y_true_sorted_cumsum[-1]
                            if len(y_true_sorted_cumsum) > 0
                            else 0
                        )
                        precision = np.zeros(num_prec_recall)
                        recall = np.zeros(num_prec_recall)

                        # deal with the first point
                        y_true_sorted_cumsum = np.append(y_true_sorted_cumsum, 0)
                        # deal with remaining
                        for idx_res, idx_scores in enumerate(unique_indices):
                            cumsum = y_true_sorted_cumsum[idx_scores - 1]
                            tp = num_true_examples - cumsum
                            fp = num_examples - idx_scores - tp
                            fn = cumsum + hard_false_negatives
                            p = float(tp) / (tp + fp)
                            r = float(tp) / (tp + fn)
                            precision[idx_res] = p
                            recall[idx_res] = r

                        # first point in curve is artificial
                        precision[-1] = 1.0
                        recall[-1] = 0.0

                        # compute average of precision-recall curve
                        recall_for_conv = np.copy(recall)
                        recall_for_conv = np.append(recall_for_conv[0], recall_for_conv)
                        recall_for_conv = np.append(recall_for_conv, 0.0)

                        stepWidths = np.convolve(
                            recall_for_conv, [-0.5, 0, 0.5], "valid"
                        )
                        # integrate is now simply a dot product
                        ap_current = np.dot(precision, stepWidths)

                    elif has_gt:
                        ap_current = 0.0
                    else:
                        ap_current = float("nan")
                    ap_table[di, li, oi] = ap_current
        d_inf = 0
        o50 = np.where(np.isclose(self.overlaps, 0.5))
        o25 = np.where(np.isclose(self.overlaps, 0.25))
        oAllBut25 = np.where(np.logical_not(np.isclose(self.overlaps, 0.25)))
        ap_scores = dict()
        ap_scores["all_ap"] = np.nanmean(ap_table[d_inf, :, oAllBut25])
        ap_scores["all_ap_50%"] = np.nanmean(ap_table[d_inf, :, o50])
        ap_scores["all_ap_25%"] = np.nanmean(ap_table[d_inf, :, o25])
        ap_scores["classes"] = {}
        for li, label_name in enumerate(self.valid_class_names):
            ap_scores["classes"][label_name] = {}
            ap_scores["classes"][label_name]["ap"] = np.average(
                ap_table[d_inf, li, oAllBut25]
            )
            ap_scores["classes"][label_name]["ap50%"] = np.average(
                ap_table[d_inf, li, o50]
            )
            ap_scores["classes"][label_name]["ap25%"] = np.average(
                ap_table[d_inf, li, o25]
            )
        return ap_scores

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()
        scenes = []
        for i, input_dict in enumerate(self.trainer.val_loader):
            assert (
                len(input_dict["offset"]) == 1
            )  # currently only support bs 1 for each GPU
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                output_dict = self.trainer.model(input_dict)

            loss = output_dict["loss"]

            segment = input_dict["segment"]
            instance = input_dict["instance"]
            # map to origin
            if "origin_coord" in input_dict.keys():
                idx, _ = pointops.knn_query(
                    1,
                    input_dict["coord"].float(),
                    input_dict["offset"].int(),
                    input_dict["origin_coord"].float(),
                    input_dict["origin_offset"].int(),
                )
                idx = idx.cpu().flatten().long()
                output_dict["pred_masks"] = output_dict["pred_masks"][:, idx]
                segment = input_dict["origin_segment"]
                instance = input_dict["origin_instance"]

            gt_instances, pred_instance = self.associate_instances(
                output_dict, segment, instance
            )
            scenes.append(dict(gt=gt_instances, pred=pred_instance))

            self.trainer.storage.put_scalar("val_loss", loss.item())
            self.trainer.logger.info(
                "Test: [{iter}/{max_iter}] "
                "Loss {loss:.4f} ".format(
                    iter=i + 1, max_iter=len(self.trainer.val_loader), loss=loss.item()
                )
            )

        loss_avg = self.trainer.storage.history("val_loss").avg
        comm.synchronize()
        scenes_sync = comm.gather(scenes, dst=0)
        scenes = [scene for scenes_ in scenes_sync for scene in scenes_]
        ap_scores = self.evaluate_matches(scenes)
        all_ap = ap_scores["all_ap"]
        all_ap_50 = ap_scores["all_ap_50%"]
        all_ap_25 = ap_scores["all_ap_25%"]
        self.trainer.logger.info(
            "Val result: mAP/AP50/AP25 {:.4f}/{:.4f}/{:.4f}.".format(
                all_ap, all_ap_50, all_ap_25
            )
        )
        for i, label_name in enumerate(self.valid_class_names):
            ap = ap_scores["classes"][label_name]["ap"]
            ap_50 = ap_scores["classes"][label_name]["ap50%"]
            ap_25 = ap_scores["classes"][label_name]["ap25%"]
            self.trainer.logger.info(
                "Class_{idx}-{name} Result: AP/AP50/AP25 {AP:.4f}/{AP50:.4f}/{AP25:.4f}".format(
                    idx=i, name=label_name, AP=ap, AP50=ap_50, AP25=ap_25
                )
            )
        # current_epoch kept for potential downstream use
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/loss", loss_avg)
            self.trainer.writer.add_scalar("val/mAP", all_ap)
            self.trainer.writer.add_scalar("val/AP50", all_ap_50)
            self.trainer.writer.add_scalar("val/AP25", all_ap_25)
        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = all_ap_50  # save for saver
        self.trainer.comm_info["current_metric_name"] = "AP50"  # save for saver
        self.trainer.model.train()

    def after_train(self):
        self.trainer.logger.info(
            "Best {}: {:.4f}".format("mIoU", self.trainer.best_metric_value)
        )


@HOOKS.register_module()
class PanopticEvaluator(HookBase):
    def __init__(self, every_n_steps=0):
        self.every_n_steps = every_n_steps

    def after_step(self):
        if self.trainer.cfg.evaluate and self.every_n_steps > 0:
            global_iter = self.trainer.comm_info['iter'] + self.trainer.comm_info['iter_per_epoch'] * self.trainer.comm_info['epoch']
            if (global_iter + 1) % self.every_n_steps == 0:
                self.eval()

    def after_epoch(self):
        if self.trainer.cfg.evaluate and self.every_n_steps == 0:
            self.eval()

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Panoptic Evaluation >>>>>>>>>>>>>>>>>")
        self.trainer.model.eval()

        num_classes = self.trainer.cfg.data.num_classes
        ignore_index = self.trainer.cfg.data.ignore_index

        # accumulators per class
        sum_iou = np.zeros(num_classes, dtype=np.float64)
        tp = np.zeros(num_classes, dtype=np.float64)
        fp = np.zeros(num_classes, dtype=np.float64)
        fn = np.zeros(num_classes, dtype=np.float64)

        for i, input_dict in enumerate(self.trainer.val_loader):
            assert len(input_dict["offset"]) == 1
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)

            with torch.no_grad():
                output_dict = self.trainer.model(input_dict)

            # map predictions/gt to origin if needed
            seg = input_dict["segment"]
            inst = input_dict.get("instance", input_dict.get("cluster", None))
            if inst is None:
                self.trainer.logger.warning("PanopticEvaluator: missing 'instance'/'cluster' in dataset; skipping")
                continue
            if "origin_coord" in input_dict.keys():
                idx, _ = pointops.knn_query(
                    1,
                    input_dict["coord"].float(),
                    input_dict["offset"].int(),
                    input_dict["origin_coord"].float(),
                    input_dict["origin_offset"].int(),
                )
                idx = idx.cpu().flatten().long().to(seg.device)
                seg = input_dict["origin_segment"].to(seg.device)
                inst = (input_dict.get("origin_instance", input_dict.get("origin_cluster", inst))
                        .to(seg.device))
                # remap predicted panoptic segment ids to origin indexing
                pan_b = output_dict["panoptic"][0]
                seg_ids = pan_b["segment_ids"][idx]
            else:
                pan_b = output_dict["panoptic"][0]
                seg_ids = pan_b["segment_ids"]

            # build pred segments by class
            segments_info = pan_b["segments_info"]
            # map seg id -> class
            segid_to_class = {int(s["id"]): int(s["category_id"]) for s in segments_info}

            # for each class, collect predicted masks and gt masks and compute PQ
            seg_np = seg.squeeze(-1).cpu().numpy() if seg.dim() == 2 else seg.cpu().numpy()
            inst_np = inst.squeeze(-1).cpu().numpy() if inst.dim() == 2 else inst.cpu().numpy()
            pred_ids_np = seg_ids.cpu().numpy()

            # precompute predicted masks per seg id
            unique_pred_ids = np.unique(pred_ids_np)
            pred_masks_by_class = {c: [] for c in range(num_classes)}
            pred_ids_by_class = {c: [] for c in range(num_classes)}
            for sid in unique_pred_ids:
                if sid < 0:
                    continue
                cls = segid_to_class.get(int(sid), -1)
                if cls == -1 or cls == ignore_index:
                    continue
                mask = (pred_ids_np == sid)
                if mask.any():
                    pred_masks_by_class[cls].append(mask)
                    pred_ids_by_class[cls].append(int(sid))

            # merge all predicted LED ("stuff") segments into a single region
            # to avoid multiple FPs when GT uses a single stuff region
            try:
                names = getattr(self.trainer.cfg.data, 'names', None)
            except Exception:
                names = None
            if isinstance(names, (list, tuple)):
                led_idx = None
                for i, nm in enumerate(names):
                    if isinstance(nm, str) and nm.lower() == 'led':
                        led_idx = i
                        break
                if led_idx is not None and led_idx in pred_masks_by_class:
                    masks_led = pred_masks_by_class[led_idx]
                    if len(masks_led) > 1:
                        merged = masks_led[0].copy()
                        for m in masks_led[1:]:
                            merged |= m
                        pred_masks_by_class[led_idx] = [merged]
                        # keep one id for bookkeeping (not used downstream for PQ)
                        ids_led = pred_ids_by_class.get(led_idx, [])
                        pred_ids_by_class[led_idx] = ids_led[:1] if len(ids_led) > 0 else []

            # gt masks by class (split by instance; stuff instance id == -1 grouped as one per class)
            for c in range(num_classes):
                if c == ignore_index:
                    continue
                gt_points_c = (seg_np == c)
                if not gt_points_c.any() and len(pred_masks_by_class[c]) == 0:
                    continue

                # build gt instances for class c
                gt_masks = []
                if gt_points_c.any():
                    inst_ids_c = inst_np[gt_points_c]
                    # collect unique instance ids among class points
                    unique_ids = np.unique(inst_ids_c)
                    # group -1 (stuff) as single segment
                    if -1 in unique_ids:
                        mask_stuff = gt_points_c & (inst_np == -1)
                        if mask_stuff.any():
                            gt_masks.append(mask_stuff)
                        unique_ids = unique_ids[unique_ids != -1]
                    for iid in unique_ids:
                        mask_i = gt_points_c & (inst_np == iid)
                        if mask_i.any():
                            gt_masks.append(mask_i)

                preds_c = pred_masks_by_class[c]
                # match by IoU>0.5 greedy
                used_gt = [False] * len(gt_masks)
                used_pred = [False] * len(preds_c)
                for pi, pmask in enumerate(preds_c):
                    best_iou = 0.0
                    best_g = -1
                    for gi, gmask in enumerate(gt_masks):
                        if used_gt[gi]:
                            continue
                        inter = np.logical_and(pmask, gmask).sum()
                        if inter == 0:
                            continue
                        union = np.logical_or(pmask, gmask).sum()
                        iou = inter / (union + 1e-10)
                        if iou > best_iou:
                            best_iou = iou
                            best_g = gi
                    if best_g >= 0 and best_iou > 0.5:
                        sum_iou[c] += best_iou
                        tp[c] += 1
                        used_gt[best_g] = True
                        used_pred[pi] = True

                fp[c] += float(len(preds_c) - sum(used_pred))
                fn[c] += float(len(gt_masks) - sum(used_gt))

        # reduce across processes
        metrics = np.stack([sum_iou, tp, fp, fn], axis=0)
        if comm.get_world_size() > 1:
            tensor = torch.from_numpy(metrics).cuda()
            dist.all_reduce(tensor)
            metrics = tensor.cpu().numpy()
        sum_iou, tp, fp, fn = metrics

        # compute PQ per class and mean
        pq_class = np.zeros(num_classes)
        valid = []
        for c in range(num_classes):
            if c == ignore_index:
                pq_class[c] = np.nan
                continue
            denom = tp[c] + 0.5 * fp[c] + 0.5 * fn[c]
            if denom > 0:
                pq_class[c] = sum_iou[c] / denom
                valid.append(c)
            else:
                pq_class[c] = np.nan
        pq = np.nanmean(pq_class[valid]) if valid else 0.0

        self.trainer.logger.info(
            "Panoptic PQ: {:.4f}".format(pq)
        )
        for c in valid:
            self.trainer.logger.info(
                f"Class_{c}-{self.trainer.cfg.data.names[c]} PQ {pq_class[c]:.4f} (TP {tp[c]:.0f} FP {fp[c]:.0f} FN {fn[c]:.0f})"
            )

        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/PQ", pq, self.trainer.writer.run.step)
        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Panoptic Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = pq
        self.trainer.comm_info["current_metric_name"] = "PQ"
        self.trainer.model.train()

@HOOKS.register_module()
class BinarySegEvaluator(HookBase):
    def __init__(self, threshold=0.5, write_metrics=False, every_n_epochs=1):
        self.threshold = threshold
        self.write_metrics = write_metrics
        self.every_n_epochs = every_n_epochs

    def after_epoch(self):
        if self.trainer.cfg.evaluate:
            if self.every_n_epochs == 0:
                self.eval()
            else:
                if (self.trainer.epoch + 1) % self.every_n_epochs == 0:
                    self.eval()

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()

        # Store predictions and ground truth
        all_probs = []
        all_preds = []
        all_labels = []

        for i, input_dict in enumerate(self.trainer.val_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)

            with torch.no_grad():
                output_dict = self.trainer.model(input_dict)

            # Get binary logits and convert to probabilities
            logits = output_dict["seg_logits"].squeeze(1)  # Assuming shape [B, 1, N]
            probs = torch.sigmoid(logits)

            # Get binary predictions based on threshold
            preds = (probs > self.threshold).float()

            # Get ground truth
            labels = input_dict["query_truth"].float().squeeze(-1)

            # Handle original coordinate mapping if needed
            if "origin_coord" in input_dict.keys():
                idx, _ = pointops.knn_query(
                    1,
                    input_dict["coord"].float(),
                    input_dict["offset"].int(),
                    input_dict["origin_coord"].float(),
                    input_dict["origin_offset"].int(),
                )
                preds = preds[idx.flatten().long()]
                probs = probs[idx.flatten().long()]
                labels = input_dict["origin_segment"].float().squeeze(-1)

            # Calculate loss
            loss = output_dict["loss"]

            # Store for later calculation
            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

            # Report batch loss
            curr_iter = (self.trainer.comm_info["iter"] + 1) * (self.trainer.epoch + 1)
            self.trainer.storage.put_scalar("val_loss", loss.item(), curr_iter)
            info = "Test: [{iter}/{max_iter}] ".format(
                iter=i + 1, max_iter=len(self.trainer.val_loader)
            )
            if "origin_coord" in input_dict.keys():
                info = "Interp. " + info

            self.trainer.logger.info(info + "Loss {loss:.4f} ".format(loss=loss.item()))

        # Gather results from all processes if distributed
        if comm.get_world_size() > 1:
            all_probs_gathered = comm.gather(all_probs, dst=0)
            all_preds_gathered = comm.gather(all_preds, dst=0)
            all_labels_gathered = comm.gather(all_labels, dst=0)

            if comm.get_rank() == 0:
                all_probs = [p for probs in all_probs_gathered for p in probs]
                all_preds = [p for preds in all_preds_gathered for p in preds]
                all_labels = [labels_i for labels in all_labels_gathered for labels_i in labels]

        # Concatenate all predictions and ground truth
        all_probs = torch.cat(all_probs, dim=0).numpy()
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()

        # Get average loss
        loss_avg = self.trainer.storage.history("val_loss").avg

        # Calculate binary classification metrics
        true_pos = np.logical_and(all_preds == 1, all_labels == 1).sum()
        true_neg = np.logical_and(all_preds == 0, all_labels == 0).sum()
        false_pos = np.logical_and(all_preds == 1, all_labels == 0).sum()
        false_neg = np.logical_and(all_preds == 0, all_labels == 1).sum()

        accuracy = (true_pos + true_neg) / (
            true_pos + true_neg + false_pos + false_neg + 1e-10
        )
        precision = true_pos / (true_pos + false_pos + 1e-10)
        recall = true_pos / (true_pos + false_neg + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)

        # Calculate IoU (Jaccard index) for each class
        iou_pos = true_pos / (
            true_pos + false_pos + false_neg + 1e-10
        )  # IoU for positive class
        iou_neg = true_neg / (
            true_neg + false_pos + false_neg + 1e-10
        )  # IoU for negative class
        m_iou = (iou_pos + iou_neg) / 2  # Mean IoU

        # Calculate AUC-ROC if sklearn is available
        try:
            from sklearn.metrics import roc_auc_score

            auc_roc = roc_auc_score(all_labels, all_probs)
        except (ImportError, ValueError):
            auc_roc = 0.0

        # Log results
        self.trainer.logger.info(
            "Val result: Loss/Acc/Prec/Rec/F1/IoU/AUC {:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
                loss_avg, accuracy, precision, recall, f1, m_iou, auc_roc
            )
        )

        # Log confusion matrix
        self.trainer.logger.info("Confusion Matrix:")
        self.trainer.logger.info("| Pred \\ GT | Negative | Positive |")
        self.trainer.logger.info("|-----------|----------|----------|")
        self.trainer.logger.info(
            "| Negative  | {:8d} | {:8d} |".format(int(true_neg), int(false_neg))
        )
        self.trainer.logger.info(
            "| Positive  | {:8d} | {:8d} |".format(int(false_pos), int(true_pos))
        )

        # Write to tensorboard
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/loss", loss_avg, curr_iter)
            self.trainer.writer.add_scalar("val/accuracy", accuracy, curr_iter)
            self.trainer.writer.add_scalar("val/precision", precision, curr_iter)
            self.trainer.writer.add_scalar("val/recall", recall, curr_iter)
            self.trainer.writer.add_scalar("val/f1", f1, curr_iter)
            self.trainer.writer.add_scalar("val/mIoU", m_iou, curr_iter)
            self.trainer.writer.add_scalar("val/auc_roc", auc_roc, curr_iter)

            # Class-specific metrics
            if self.write_metrics:
                # Positive class metrics
                self.trainer.writer.add_scalar(
                    "val/cls_positive_iou", iou_pos, curr_iter
                )
                self.trainer.writer.add_scalar(
                    "val/cls_positive_precision", precision, curr_iter
                )
                self.trainer.writer.add_scalar(
                    "val/cls_positive_recall", recall, curr_iter
                )

                # Negative class metrics
                self.trainer.writer.add_scalar(
                    "val/cls_negative_iou", iou_neg, curr_iter
                )
                neg_precision = true_neg / (true_neg + false_neg + 1e-10)
                neg_recall = true_neg / (true_neg + false_pos + 1e-10)
                self.trainer.writer.add_scalar(
                    "val/cls_negative_precision", neg_precision, curr_iter
                )
                self.trainer.writer.add_scalar(
                    "val/cls_negative_recall", neg_recall, curr_iter
                )

        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = f1  # save F1 for saver
        self.trainer.comm_info["current_metric_name"] = "F1"  # save for saver

    def after_train(self):
        self.trainer.logger.info(
            "Best {}: {:.4f}".format("F1", self.trainer.best_metric_value)
        )

@HOOKS.register_module()
class PretrainEvaluator(HookBase):
    def __init__(self, write_cls_iou=True, every_n_steps=1, max_train_events=250, max_test_events=250, class_weights=None, prefix=""):
        self.write_cls_iou = write_cls_iou
        self.every_n_steps = every_n_steps
        self.max_train_events = max_train_events
        self.max_test_events = max_test_events
        self.class_weights = class_weights
        self.prefix = prefix
        
    def after_step(self):
        if self.trainer.cfg.evaluate and self.every_n_steps > 0:
            global_iter = self.trainer.comm_info['iter'] + self.trainer.comm_info['iter_per_epoch'] * self.trainer.comm_info['epoch']
            if (global_iter + 1) % self.every_n_steps == 0:
                if comm.get_world_size() > 1:
                    if comm.get_rank() == 0:
                        self.eval()
                else:
                    self.eval()

    def after_epoch(self):
        if self.trainer.cfg.evaluate and self.every_n_steps == 0:
            if comm.get_world_size() > 1:
                if comm.get_rank() == 0:
                    self.eval()
            else:
                self.eval()

    def _unwrap_model(self):
        if isinstance(self.trainer.model, torch.nn.parallel.DistributedDataParallel):
            return self.trainer.model.module
        return self.trainer.model

    def _process_batch_with_offsets(self, input_dict):
        """Process a batch and extract features properly using offsets to handle multiple events"""
        for key in input_dict.keys():
            if isinstance(input_dict[key], torch.Tensor):
                input_dict[key] = input_dict[key].cuda(non_blocking=True)

        
        with torch.inference_mode():
            point = self._unwrap_model().teacher["backbone"](input_dict)
            for _ in range(2):
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = point.feat[inverse]
                point = parent
        
        # Get features, labels, and offset information
        features = point.feat[point.inverse]  # [N, C]
        labels = point.segment.squeeze(-1)[point.inverse]  # [N]
        offsets = [0] + input_dict['offset'].cpu().tolist()  # Batch offsets
        # Process features by batch using offsets
        batch_features = []
        batch_labels = []
        
        # Use offsets to separate points from different events in the batch
        for i in range(len(offsets) - 1):
            start_idx = offsets[i]
            end_idx = offsets[i + 1]
            
            # Extract features and labels for this event
            event_features = features[start_idx:end_idx]
            event_labels = labels[start_idx:end_idx]
            
            # Add global context by concatenating mean features (like in notebook)
            batch_mean = torch.mean(event_features, dim=0, keepdim=True)
            features_with_context = torch.cat([event_features, batch_mean.expand(event_features.shape[0], -1)], dim=1)
            
            batch_features.append(features_with_context.cpu())
            batch_labels.append(event_labels.cpu())
            
        return batch_features, batch_labels

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()

        # Collect features and labels from events
        train_features = []
        train_labels = []
        test_features = []
        test_labels = []
        
        event_count = 0
        
        for i, input_dict in enumerate(self.trainer.val_loader):
            batch_features, batch_labels = self._process_batch_with_offsets(input_dict)
            
            # Process each event in the batch
            for event_features, event_labels in zip(batch_features, batch_labels):
                if event_count < self.max_train_events:
                    train_features.append(event_features)
                    train_labels.append(event_labels)
                elif event_count < self.max_train_events + self.max_test_events:
                    test_features.append(event_features)
                    test_labels.append(event_labels)
                else:
                    break
                    
                event_count += 1
                
            # Stop if we have enough events
            if event_count >= self.max_train_events + self.max_test_events:
                break
        
        # Concatenate all features and labels
        if not train_features or not test_features:
            self.trainer.logger.error("Not enough events for train/test split")
            return
            
        X_train = torch.cat(train_features, dim=0)
        y_train = torch.cat(train_labels, dim=0)
        X_test = torch.cat(test_features, dim=0)
        y_test = torch.cat(test_labels, dim=0)

        self.trainer.logger.info(f"Train events: {len(train_features)}, Test events: {len(test_features)}")
        self.trainer.logger.info(f"Train features: {X_train.shape}, Test features: {X_test.shape}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_dim = X_train.shape[1]

        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import TensorDataset, DataLoader
        import torch.nn.functional as F
        from torch.nn.modules.loss import _WeightedLoss
        from typing import Optional
        from torch import Tensor

        class SoftmaxFocalLoss(_WeightedLoss):
            def __init__(
                self,
                weight: Optional[Tensor] = None,
                size_average: Optional[bool] = None,
                reduce: Optional[bool] = None,
                reduction: str = "mean",
                gamma: float = 2,
                ignore_index: int = -1,
            ):
                super().__init__(weight, size_average, reduce, reduction)
                self.gamma = gamma
                self.ignore_index = ignore_index

            def forward(self, logits, labels):
                flattened_logits = logits.reshape(-1, logits.shape[-1])
                flattened_labels = labels.view(-1)

                p_t = flattened_logits.softmax(dim=-1)
                ce_loss = F.cross_entropy(
                    flattened_logits,
                    flattened_labels,
                    reduction="none",
                    ignore_index=self.ignore_index,
                )  # -log(p_t)

                alpha_t = self.weight if self.weight is not None else torch.ones(flattened_logits.shape[-1]).to(device)
                # alpha_t = labels.ne(-1).sum() / labels[labels.ne(-1)].bincount()
                loss = (
                    alpha_t[flattened_labels]
                    * ((1 - p_t[torch.arange(p_t.shape[0]), flattened_labels]) ** self.gamma)
                    * ce_loss
                )

                if self.reduction == "mean":
                    loss = loss.sum() / labels.ne(self.ignore_index).sum()
                elif self.reduction == "sum":
                    loss = loss.sum()
                elif self.reduction == "none":
                    pass
                else:
                    raise ValueError(f"Invalid reduction: {self.reduction}")
                return loss

        num_classes = int(y_train.max().item()) + 1
        clf = nn.Linear(input_dim, num_classes).to(device)

        X_train = X_train.to(device)
        y_train = y_train.to(device)
        X_test = X_test.to(device)
        y_test = y_test.to(device)

        # compute class weights from y_train
        with torch.no_grad():
            labels_flat = y_train.view(-1)
            num_classes_ = int(labels_flat.max().item()) + 1
            class_counts = torch.bincount(labels_flat, minlength=num_classes_).float()
            class_weights = 1.0 / (class_counts + 1e-6)
            class_weights = class_weights / class_weights.sum() * num_classes_


        criterion = SoftmaxFocalLoss(weight=class_weights.to(device) if self.class_weights is not None else None)
        optimizer = optim.AdamW(clf.parameters(), lr=0.001, weight_decay=0.01)

        # add inverse sqrt lr scheduler
        def inv_sqrt_lr_lambda(step):
            return 1.0 / (step ** 0.5) if step > 0 else 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=inv_sqrt_lr_lambda)

        batch_size = 256
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        num_epochs = 10
        # early stopping placeholders (not used)
        patience = 5  # noqa: F841
        best_test_loss = float("inf")  # noqa: F841
        epochs_no_improve = 0  # noqa: F841
        best_state_dict = None  # noqa: F841
        stop_training = False

        global_step = 0
        for epoch in range(num_epochs):
            if stop_training:
                break
            clf.train()
            running_loss = 0.0
            num_samples = 0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                optimizer.zero_grad()
                outputs = clf(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                scheduler.step()
                global_step += 1
                running_loss += loss.item() * inputs.size(0)
                num_samples += inputs.size(0)
                clf.train()
            
            epoch_loss = running_loss / len(train_dataset)
            clf.eval()
            with torch.no_grad():
                test_outputs = clf(X_test)
                final_test_loss = criterion(test_outputs, y_test).item()
            self.trainer.logger.info(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {epoch_loss:.4f}, Test Loss: {final_test_loss:.4f}")
            clf.train()

        clf.eval()
        with torch.no_grad():
            test_outputs = clf(X_test)
            _, test_preds = torch.max(test_outputs, 1)
            test_preds = test_preds.cpu()

        y_test = y_test.cpu()

        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(y_test, test_preds, average=None, zero_division=0, labels=range(num_classes))
        recall = recall_score(y_test, test_preds, average=None, zero_division=0, labels=range(num_classes))
        f1 = f1_score(y_test, test_preds, average=None, zero_division=0, labels=range(num_classes))

        m_precision = np.mean(precision)
        m_recall = np.mean(recall)
        m_f1 = np.mean(f1)

        intersection = np.zeros(num_classes)
        union = np.zeros(num_classes)
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        for c in range(num_classes):
            pred_c = (test_preds == c)
            true_c = (y_test == c)
            intersection[c] = np.logical_and(pred_c, true_c).sum()
            union[c] = np.logical_or(pred_c, true_c).sum()
        for true_label, pred_label in zip(y_test, test_preds):
            cm[int(true_label), int(pred_label)] += 1
        iou_class = intersection / (union + 1e-10)
        m_iou = np.mean(iou_class)
        self.trainer.storage.put_scalar(f"{self.prefix}val_intersection", intersection)
        self.trainer.storage.put_scalar(f"{self.prefix}val_union", union)
        self.trainer.storage.put_scalar(f"{self.prefix}val_target", np.sum(cm, axis=1))
        
        self.trainer.logger.info(
            "Val result: mIoU/mPrec/mRec/mF1 {:.4f}/{:.4f}/{:.4f}/{:.4f}.".format(
                m_iou, m_precision, m_recall, m_f1
            )
        )
        
        from rich.table import Table
        from rich.console import Console

        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("ClassIdx", justify="right")
        table.add_column("Name")
        table.add_column("IoU", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("Support", justify="right")

        class_support = np.sum(cm, axis=1)
        for i in range(num_classes):
            table.add_row(
                str(i),
                str(self.trainer.cfg.data.names[i]),
                f"{iou_class[i]:.4f}",
                f"{precision[i]:.4f}",
                f"{recall[i]:.4f}",
                f"{f1[i]:.4f}",
                str(class_support[i]),
            )

        console = Console(file=None, width=100, record=True)
        console.print(table)
        table_str = console.export_text()  # noqa: F841

        import pandas as pd
        label_names = [str(n) for n in self.trainer.cfg.data.names[:num_classes]]
        cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
        self.trainer.logger.info("Confusion Matrix (rows=true, cols=pred):\n" + cm_df.to_string())

        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar(f"{self.prefix}val/mIoU", m_iou, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar(f"{self.prefix}val/mPrecision", m_precision, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar(f"{self.prefix}val/mRecall", m_recall, self.trainer.writer.run.step)
            self.trainer.writer.add_scalar(f"{self.prefix}val/mF1", m_f1, self.trainer.writer.run.step)

            if self.write_cls_iou:
                for i in range(num_classes):
                    self.trainer.writer.add_scalar(
                        f"{self.prefix}val/cls_{i}-{self.trainer.cfg.data.names[i]} IoU",
                        iou_class[i],
                        self.trainer.writer.run.step
                    )
                    self.trainer.writer.add_scalar(
                        f"{self.prefix}val/cls_{i}-{self.trainer.cfg.data.names[i]} F1",
                        f1[i],
                        self.trainer.writer.run.step
                    )
                    self.trainer.writer.add_scalar(
                        f"{self.prefix}val/cls_{i}-{self.trainer.cfg.data.names[i]} Precision",
                        precision[i],
                        self.trainer.writer.run.step
                    )
                    self.trainer.writer.add_scalar(
                        f"{self.prefix}val/cls_{i}-{self.trainer.cfg.data.names[i]} Recall",
                        recall[i],
                        self.trainer.writer.run.step
                    )

        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info[f"{self.prefix}current_metric_value"] = m_f1
        self.trainer.comm_info[f"{self.prefix}current_metric_name"] = "mF1"
        self.trainer.model.train()
