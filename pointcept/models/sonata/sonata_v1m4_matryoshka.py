"""
Sonata v1m1 Base

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

from itertools import chain
from packaging import version
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch_scatter
from timm.models.layers import trunc_normal_

import pointops
from pointcept.models.utils.structure import Point
from pointcept.models.builder import MODELS, build_model
from pointcept.models.modules import PointModel
from pointcept.models.utils import offset2batch, offset2bincount, batch2offset
from pointcept.utils.comm import get_world_size, all_gather
from pointcept.utils.scheduler import CosineScheduler
from pointcept.utils.fsdp import get_fsdp_wrapper, is_fsdp, get_fsdp_modules


class OnlineCluster(nn.Module):
    def __init__(
        self,
        hidden_channels=4096,
        embed_channels=512,
        num_prototypes=4096,
        nesting_list=None,
    ):
        super().__init__()

        self.nesting_list = [hidden_channels // 2, hidden_channels] if nesting_list is None else nesting_list

        self.matryoshka_projs = nn.ModuleList(
            [
                nn.Linear(dim, dim) for dim in self.nesting_list
            ]
        )

        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, hidden_channels),
                    nn.GELU(),
                    nn.Linear(hidden_channels, embed_channels),
                )
                for dim in self.nesting_list
            ]
        )

        # Output projection layers with scaling based on nesting dimension ratio
        if version.parse(torch.__version__) >= version.parse("2.1.0"):
            weight_norm = torch.nn.utils.parametrizations.weight_norm
        else:
            weight_norm = torch.nn.utils.weight_norm

        self.last_layers = nn.ModuleList(
            [
                weight_norm(
                    nn.Linear(
                        embed_channels,
                        int(num_prototypes * (dim / self.nesting_list[-1])),
                        bias=False,
                    )
                )
                for dim in self.nesting_list
            ]
        )

        for layer in self.last_layers:
            # layer.weight_g.data.fill_(1)
            layer.parametrizations.weight.original0.data.fill_(1)
            layer.parametrizations.weight.original0.requires_grad = False

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # def forward(self, feat):
    #     feat = self.mlp(feat)
    #     eps = 1e-6 if feat.dtype == torch.float16 else 1e-12
    #     feat = nn.functional.normalize(feat, dim=-1, p=2, eps=eps)
    #     similarity = self.prototype(feat)
    #     return similarity

    def forward(self, feat):
        # x shape: [batch_size, in_dim]
        outputs = []

        for i, dim in enumerate(self.nesting_list):
            # Project input to the appropriate nesting dimension
            h = self.matryoshka_projs[i](feat[..., :dim])

            # Pass through MLP
            h = self.mlps[i](h)

            # Normalize
            eps = 1e-6 if h.dtype == torch.float16 else 1e-12
            h = nn.functional.normalize(h, dim=-1, p=2, eps=eps)

            # Final projection
            out = self.last_layers[i](h)
            outputs.append(out)

        return tuple(outputs)


@MODELS.register_module("Sonata-v1m4")
class Sonata(PointModel):
    def __init__(
        self,
        backbone,
        head_hidden_channels=4096,
        head_embed_channels=512,
        head_num_prototypes=4096,
        teacher_custom=None,
        num_global_view=2,
        num_local_view=4,
        mask_size_start=0.1,
        mask_size_base=0.4,
        mask_size_warmup_ratio=0.05,
        mask_ratio_start=0.3,
        mask_ratio_base=0.7,
        mask_ratio_warmup_ratio=0.05,
        mask_jitter=None,
        teacher_temp_start=0.04,
        teacher_temp_base=0.07,
        teacher_temp_warmup_ratio=0.05,
        student_temp=0.1,
        mask_loss_weight=2 / 8,
        roll_mask_loss_weight=2 / 8,
        unmask_loss_weight=4 / 8,
        momentum_base=0.996,
        momentum_final=1,
        match_max_k=8,
        match_max_r=0.08,
        up_cast_level=2,
        head_nesting_list=None,
    ):
        super(Sonata, self).__init__()
        self.mask_loss_weight = mask_loss_weight
        self.roll_mask_loss_weight = roll_mask_loss_weight
        self.unmask_loss_weight = unmask_loss_weight

        self.num_global_view = num_global_view
        self.num_local_view = num_local_view

        # masking and scheduler
        self.mask_size = mask_size_start
        self.mask_size_start = mask_size_start
        self.mask_size_base = mask_size_base
        self.mask_size_warmup_ratio = mask_size_warmup_ratio
        self.mask_size_scheduler = None

        self.mask_ratio = mask_ratio_start
        self.mask_ratio_start = mask_ratio_start
        self.mask_ratio_base = mask_ratio_base
        self.mask_ratio_warmup_ratio = mask_ratio_warmup_ratio
        self.mask_ratio_scheduler = None

        self.mask_jitter = mask_jitter

        # temperature and scheduler
        self.teacher_temp = teacher_temp_start
        self.teacher_temp_start = teacher_temp_start
        self.teacher_temp_base = teacher_temp_base
        self.teacher_temp_warmup_ratio = teacher_temp_warmup_ratio
        self.teacher_temp_scheduler = None
        self.student_temp = student_temp

        # momentum and scheduler
        self.momentum = momentum_base
        self.momentum_base = momentum_base
        self.momentum_final = momentum_final
        self.momentum_scheduler = None

        # dynamic matching
        self.match_max_k = match_max_k
        self.match_max_r = match_max_r

        # up cast level
        self.up_cast_level = up_cast_level

        # one of unmask, mask, roll mask loss enable
        assert unmask_loss_weight + mask_loss_weight + roll_mask_loss_weight > 0
        # roll mask loss need more than one global view
        assert num_global_view > 1 or roll_mask_loss_weight == 0
        # current roll mask only support two global views
        assert num_global_view == 1 or num_global_view == 2

        student_model_dict = dict()
        teacher_model_dict = dict()
        if teacher_custom is None:
            teacher_custom = {}
        student_backbone = build_model(backbone)
        # turn off parameters like drop path for teacher model
        backbone.update(teacher_custom)

        teacher_backbone = build_model(backbone)
        student_model_dict["backbone"] = student_backbone
        teacher_model_dict["backbone"] = teacher_backbone

        head = partial(
            OnlineCluster,
            hidden_channels=head_hidden_channels,
            embed_channels=head_embed_channels,
            num_prototypes=head_num_prototypes,
            nesting_list=head_nesting_list,
        )
        if self.mask_loss_weight > 0 or self.roll_mask_loss_weight > 0:
            student_model_dict["mask_head"] = head()
            teacher_model_dict["mask_head"] = head()
        if self.unmask_loss_weight > 0:
            student_model_dict["unmask_head"] = head()
            teacher_model_dict["unmask_head"] = head()

        self.student = nn.ModuleDict(student_model_dict)
        self.teacher = nn.ModuleDict(teacher_model_dict)
        for k, v in self.student.items():
            self.teacher[k].load_state_dict(self.student[k].state_dict())
        for p in self.teacher.parameters():
            p.requires_grad = False
        
        # FSDP-related attributes
        self.need_to_synchronize_fsdp_streams = True
        self.is_fsdp_prepared = False

    def before_train(self):
        # make ModelHook after CheckPointLoader
        total_steps = self.trainer.cfg.scheduler.total_steps
        curr_step = self.trainer.start_epoch * len(self.trainer.train_loader)
        # mask size scheduler
        self.mask_size_scheduler = CosineScheduler(
            start_value=self.mask_size_start,
            base_value=self.mask_size_base,
            final_value=self.mask_size_base,
            warmup_iters=int(total_steps * self.mask_size_warmup_ratio),
            total_iters=total_steps,
        )
        self.mask_size_scheduler.iter = curr_step

        # mask ratio scheduler
        self.mask_ratio_scheduler = CosineScheduler(
            start_value=self.mask_ratio_start,
            base_value=self.mask_ratio_base,
            final_value=self.mask_ratio_base,
            warmup_iters=int(total_steps * self.mask_ratio_warmup_ratio),
            total_iters=total_steps,
        )
        self.mask_ratio_scheduler.iter = curr_step

        # teacher temperature scheduler
        self.teacher_temp_scheduler = CosineScheduler(
            start_value=self.teacher_temp_start,
            base_value=self.teacher_temp_base,
            final_value=self.teacher_temp_base,
            warmup_iters=int(total_steps * self.teacher_temp_warmup_ratio),
            total_iters=total_steps,
        )
        self.teacher_temp_scheduler.iter = curr_step

        # momentum scheduler
        self.momentum_scheduler = CosineScheduler(
            base_value=self.momentum_base,
            final_value=self.momentum_final,
            total_iters=total_steps,
        )
        self.momentum_scheduler.iter = curr_step

    def before_step(self):
        # update parameters from schedulers
        self.mask_size = self.mask_size_scheduler.step()
        self.mask_ratio = self.mask_ratio_scheduler.step()
        self.teacher_temp = self.teacher_temp_scheduler.step()
        self.momentum = self.momentum_scheduler.step()

        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar(
                "params/mask_size",
                self.mask_size,
                self.mask_size_scheduler.iter,
            )
            self.trainer.writer.add_scalar(
                "params/mask_ratio",
                self.mask_ratio,
                self.mask_ratio_scheduler.iter,
            )
            self.trainer.writer.add_scalar(
                "params/teacher_temp",
                self.teacher_temp,
                self.teacher_temp_scheduler.iter,
            )
            self.trainer.writer.add_scalar(
                "params/momentum",
                self.momentum,
                self.momentum_scheduler.iter,
            )

    def after_step(self):
        # EMA update teacher
        if self.is_fsdp_prepared:
            # Use FSDP-aware teacher update
            student_param_list = []
            teacher_param_list = []
            
            with torch.no_grad():
                student_model = self.student
                teacher_model = self.teacher
                momentum = self.momentum
                
                # Handle both FSDP wrapped models and regular models
                if isinstance(student_model, dict) and isinstance(teacher_model, dict):
                    # Handle modular models like Sonata with separate components
                    for key in student_model.keys():
                        if is_fsdp(student_model[key]) and is_fsdp(teacher_model[key]):
                            # FSDP wrapped modules
                            for ms, mt in zip(get_fsdp_modules(student_model[key]), get_fsdp_modules(teacher_model[key])):
                                student_param_list.extend(ms.params)
                                teacher_param_list.extend(mt.params)
                        else:
                            # Regular modules
                            student_param_list.extend(list(student_model[key].parameters()))
                            teacher_param_list.extend(list(teacher_model[key].parameters()))
                else:
                    # Handle single model case
                    if is_fsdp(student_model) and is_fsdp(teacher_model):
                        for ms, mt in zip(get_fsdp_modules(student_model), get_fsdp_modules(teacher_model)):
                            student_param_list.extend(ms.params)
                            teacher_param_list.extend(mt.params)
                    else:
                        student_param_list.extend(list(student_model.parameters()))
                        teacher_param_list.extend(list(teacher_model.parameters()))
                
                # Perform EMA update
                if teacher_param_list and student_param_list:
                    torch._foreach_mul_(teacher_param_list, momentum)
                    torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - momentum)
        else:
            # Standard teacher update
            with torch.no_grad():
                m = self.momentum
                student_param_list = list(self.student.parameters())
                teacher_param_list = list(self.teacher.parameters())
                torch._foreach_mul_(teacher_param_list, m)
                torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)

    @staticmethod
    def sinkhorn_knopp(feat, temp, num_iter=3):
        feat = feat.float()
        q = torch.exp(feat / temp).t()
        n = sum(all_gather(q.shape[1]))  # number of samples to assign
        k = q.shape[0]  # number of prototypes

        # make the matrix sums to 1
        sum_q = q.sum()
        if get_world_size() > 1:
            dist.all_reduce(sum_q)
        q = q / sum_q

        for i in range(num_iter):
            # normalize each row: total weight per prototype must be 1/k
            q_row_sum = q.sum(dim=1, keepdim=True)
            if get_world_size() > 1:
                dist.all_reduce(q_row_sum)
            q = q / q_row_sum / k

            # normalize each column: total weight per sample must be 1/n
            q = q / q.sum(dim=0, keepdim=True) / n

        q *= n  # the columns must sum to 1 so that Q is an assignment
        return q.t()

    def generate_mask(self, coord, offset):
        batch = offset2batch(offset)
        mask_size = self.mask_size
        mask_ratio = self.mask_ratio

        # Grouping points with grid patch
        min_coord = torch_scatter.segment_coo(coord, batch, reduce="min")
        grid_coord = ((coord - min_coord[batch]) // mask_size).int()
        grid_coord = torch.cat([batch.unsqueeze(-1), grid_coord], dim=-1)
        unique, point_cluster, counts = torch.unique(
            grid_coord, dim=0, sorted=True, return_inverse=True, return_counts=True
        )
        patch_num = unique.shape[0]
        mask_patch_num = int(patch_num * mask_ratio)
        patch_index = torch.randperm(patch_num, device=coord.device)
        mask_patch_index = patch_index[:mask_patch_num]
        point_mask = torch.isin(point_cluster, mask_patch_index)
        return point_mask, point_cluster

    @torch.no_grad()
    def match_neighbour(
        self,
        view1_coord,
        view1_offset,
        view2_coord,
        view2_offset,
    ):
        index2, distance = pointops.knn_query(
            1,
            view2_coord.float(),
            view2_offset.int(),
            view1_coord.float(),
            view1_offset.int(),
        )
        index1 = torch.arange(
            index2.shape[0], device=index2.device, dtype=torch.long
        ).unsqueeze(-1)
        index = torch.cat([index1, index2], dim=-1)[distance.squeeze(-1) < self.match_max_r]
        return index

    @torch.no_grad()
    def roll_point(self, point):
        n = self.num_global_view
        # [pc1, pc1', pc2, pc2'] -> [pc1', pc1, pc2', pc2], only support num_global_view == 2
        bs = len(point.offset) // self.num_global_view
        data_dict = {}
        for key in point.keys():
            if key in ["feat", "coord", "origin_coord", "batch"]:
                v = point[key]
                if isinstance(v, tuple):
                    # process each tensor in the tuple
                    value = tuple(
                        chain(*[t.split(offset2bincount(point.offset).tolist())[n * b : n * (b + 1)][::-1] for b in range(bs)])
                        for t in v
                    )
                    if key == "batch":
                        value = tuple([torch.ones_like(t) * i for i, t in enumerate(val)] for val in value)
                    data_dict[key] = tuple(torch.cat(list(val), dim=0) for val in value)
                else:
                    value = v.split(offset2bincount(point.offset).tolist())
                    value = chain(*[value[n * b : n * (b + 1)][::-1] for b in range(bs)])
                    if key == "batch":
                        value = [torch.ones_like(v) * i for i, v in enumerate(value)]
                    data_dict[key] = torch.cat(list(value), dim=0)
        return Point(data_dict)

    def up_cast(self, point):
        for _ in range(self.up_cast_level):
            assert "pooling_parent" in point.keys()
            assert "pooling_inverse" in point.keys()
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        return point

    def prepare_for_distributed_training(self, fsdp_config=None, modules_to_wrap=None):
        """
        Prepare model for FSDP distributed training.
        
        Args:
            fsdp_config: FSDP configuration object with settings for student/teacher components
            modules_to_wrap: Set of module types to wrap with FSDP
        """
        if self.is_fsdp_prepared:
            return
            
        if fsdp_config is None:
            raise ValueError("fsdp_config must be provided for FSDP preparation")
            
        # Synchronize all student subnetworks across GPUs first
        for k, v in self.student.items():
            self.teacher[k].load_state_dict(self.student[k].state_dict())
            
            # Get component-specific FSDP config
            if hasattr(fsdp_config, 'student') and k in fsdp_config.student:
                student_config = fsdp_config.student[k]
            else:
                student_config = fsdp_config
                
            if hasattr(fsdp_config, 'teacher') and k in fsdp_config.teacher:
                teacher_config = fsdp_config.teacher[k]
            else:
                teacher_config = fsdp_config
            
            # Wrap with FSDP
            student_wrapper = get_fsdp_wrapper(student_config, modules_to_wrap)
            teacher_wrapper = get_fsdp_wrapper(teacher_config, modules_to_wrap)
            
            self.student[k] = student_wrapper(self.student[k])
            self.teacher[k] = teacher_wrapper(self.teacher[k])
            
        self.is_fsdp_prepared = True

    def fsdp_synchronize_streams(self):
        """Synchronize CUDA streams for FSDP models."""
        if self.need_to_synchronize_fsdp_streams and self.is_fsdp_prepared:
            torch.cuda.synchronize()
            
            # Handle modular models
            if isinstance(self.student, dict) and isinstance(self.teacher, dict):
                for key in self.student.keys():
                    if hasattr(self.student[key], '_streams') and hasattr(self.teacher[key], '_streams'):
                        self.teacher[key]._streams = self.student[key]._streams
            else:
                # Handle single model case
                if hasattr(self.student, '_streams') and hasattr(self.teacher, '_streams'):
                    self.teacher._streams = self.student._streams
            self.need_to_synchronize_fsdp_streams = False

    def forward(self, data_dict, return_point=False):
        if return_point:
            point = self.teacher.backbone(data_dict)
            for _ in range(self.up_cast_level):
                assert "pooling_parent" in point.keys()
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            return dict(point=point)

        # prepare global_point, mask_global_point, local_point
        with torch.no_grad():
            # global_point & masking
            global_point = Point(
                feat=data_dict["global_feat"],
                coord=data_dict["global_coord"],
                origin_coord=data_dict["global_origin_coord"],
                offset=data_dict["global_offset"],
                grid_size=data_dict["grid_size"][0],
            )
            global_mask, global_cluster = self.generate_mask(
                global_point.coord, global_point.offset
            )
            mask_global_coord = global_point.coord.clone().detach()
            if self.mask_jitter is not None:
                mask_global_coord[global_mask] += torch.clip(
                    torch.randn_like(mask_global_coord[global_mask]).mul(
                        self.mask_jitter
                    ),
                    max=self.mask_jitter * 2,
                )

            mask_global_point = Point(
                feat=data_dict["global_feat"],
                coord=mask_global_coord,
                origin_coord=data_dict["global_origin_coord"],
                mask=global_mask,
                offset=data_dict["global_offset"],
                grid_size=data_dict["grid_size"][0],
            )

            # local point & matching
            local_point = Point(
                feat=data_dict["local_feat"],
                coord=data_dict["local_coord"],
                origin_coord=data_dict["local_origin_coord"],
                offset=data_dict["local_offset"],
                grid_size=data_dict["grid_size"][0],
            )

            # create result dictionary for return
            result_dict = dict(loss=[])
            # teacher backbone forward (shared with mask and unmask)
            global_point_ = self.teacher.backbone(global_point)
            global_point_ = self.up_cast(global_point_)
            global_feat = global_point_.feat
            
        if self.mask_loss_weight > 0 or self.roll_mask_loss_weight > 0:
            # teacher head forward
            with torch.no_grad():
                global_point_.feat = self.teacher.mask_head(global_feat)
            # student forward
            mask_global_point_ = self.student.backbone(mask_global_point)
            mask_global_point_ = self.up_cast(mask_global_point_)
            mask_pred_sim = self.student.mask_head(mask_global_point_.feat)

            if self.mask_loss_weight > 0:
                with torch.no_grad():
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        global_point_.origin_coord,
                        global_point_.offset,
                    )
                    # teacher forward
                    mask_target_sim = tuple(self.sinkhorn_knopp(
                        global_point_.feat[i][match_index[:, 1]],
                        self.teacher_temp,
                    ) for i in range(len(global_point_.feat)))

                # loss
                total_mask_loss = 0
                for targ, pred in zip(mask_target_sim, mask_pred_sim):
                    mask_loss = -torch.sum(
                        targ
                        * F.log_softmax(
                            pred[match_index[:, 0]] / self.student_temp, dim=-1
                        ),
                        dim=-1,
                    )
                    total_mask_loss += torch_scatter.segment_coo(
                        mask_loss,
                        index=mask_global_point_.batch[match_index[:, 0]],
                        reduce="mean",
                    ).mean()
                result_dict["mask_loss"] = total_mask_loss
                result_dict["loss"].append(total_mask_loss * self.mask_loss_weight)

            if self.roll_mask_loss_weight > 0:
                roll_global_point_ = self.roll_point(global_point_)
                with torch.no_grad():
                    # match index for pred and roll target
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        roll_global_point_.origin_coord,
                        roll_global_point_.offset,
                    )
                    # teacher forward
                    roll_mask_target_sim = tuple(self.sinkhorn_knopp(
                        roll_global_point_.feat[i][match_index[:, 1]],
                        self.teacher_temp,
                    ) for i in range(len(roll_global_point_.feat)))

                total_roll_mask_loss = 0
                for targ, pred in zip(roll_mask_target_sim, mask_pred_sim):
                    roll_mask_loss = -torch.sum(
                        targ
                        * F.log_softmax(
                            pred[match_index[:, 0]] / self.student_temp, dim=-1
                        ),
                        dim=-1,
                    )
                    roll_mask_loss = torch_scatter.segment_coo(
                        roll_mask_loss,
                        index=mask_global_point_.batch[match_index[:, 0]],
                        reduce="mean",
                    ).mean()
                    total_roll_mask_loss += roll_mask_loss
                result_dict["roll_mask_loss"] = total_roll_mask_loss
                result_dict["loss"].append(total_roll_mask_loss * self.roll_mask_loss_weight)

        if self.unmask_loss_weight > 0:
            # teacher head forward
            with torch.no_grad():
                global_point_.feat = self.teacher.unmask_head(global_feat)
            # student forward
            local_point_ = self.student.backbone(local_point)
            local_point_ = self.up_cast(local_point_)
            unmask_pred_sim = self.student.unmask_head(local_point_.feat)
            with torch.no_grad():
                principal_view_mask = global_point_.batch % self.num_global_view == 0
                principal_view_batch = (
                    global_point_.batch[principal_view_mask] // self.num_global_view
                )
                match_index = self.match_neighbour(
                    local_point_.origin_coord,
                    local_point_.offset[self.num_local_view - 1 :: self.num_local_view],
                    global_point_.origin_coord[principal_view_mask],
                    batch2offset(principal_view_batch),
                )
                # teacher forward
                unmask_target_sim = tuple(self.sinkhorn_knopp(
                    global_point_.feat[i][principal_view_mask][match_index[:, 1]],
                    self.teacher_temp,
                ) for i in range(len(global_point_.feat)))
            # loss
            total_unmask_loss = 0
            for targ, pred in zip(unmask_target_sim, unmask_pred_sim):
                unmask_loss = -torch.sum(
                    targ
                    * F.log_softmax(
                        pred[match_index[:, 0]] / self.student_temp, dim=-1
                    ),
                    dim=-1,
                )
                unmask_loss = torch_scatter.segment_coo(
                    unmask_loss,
                    index=local_point_.batch[match_index[:, 0]],
                    reduce="mean",
                ).mean()
                total_unmask_loss += unmask_loss
            result_dict["unmask_loss"] = total_unmask_loss
            result_dict["loss"].append(total_unmask_loss * self.unmask_loss_weight)
        result_dict["loss"] = sum(result_dict["loss"])

        # Reshard FSDP teacher model after all teacher operations
        if self.is_fsdp_prepared:
            from pointcept.utils.fsdp import reshard_fsdp_model

            reshard_fsdp_model(self.teacher)


        if get_world_size() > 1:
            for loss in result_dict.values():
                loss = loss.clone()
                dist.nn.all_reduce(loss, op=dist.ReduceOp.SUM)
                loss.div_(get_world_size())
                # dist.all_reduce(loss, op=dist.ReduceOp.AVG)


        # Synchronize FSDP streams if needed
        self.fsdp_synchronize_streams()
        
        return result_dict
