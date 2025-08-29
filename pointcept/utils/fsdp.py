"""
FSDP utilities for Pointcept

Author: Adapted from DINOv2 implementation
Please cite our work if the code is helpful to you.
"""

import os
from typing import Any, Set
import logging

import torch
import torch.distributed as dist
from functools import partial
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.distributed.fsdp._runtime_utils import _reshard

import pointcept.utils.comm as comm

logger = logging.getLogger(__name__)


def _resolve_module_from_string(module_str):
    """
    Resolve a module class from a string import path.
    
    Args:
        module_str: String like "pointcept.models.point_transformer_v3.BlockChunk"
        
    Returns:
        The actual module class
    """
    try:
        module_path, class_name = module_str.rsplit('.', 1)
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except Exception as e:
        logger.warning(f"Failed to import module {module_str}: {e}")
        return None


def _resolve_modules_to_wrap(modules_to_wrap):
    """
    Convert modules_to_wrap to a set of actual module classes.
    
    Args:
        modules_to_wrap: List/set of module classes or string names
        
    Returns:
        Set of actual module classes
    """
    if not modules_to_wrap:
        return set()
    
    resolved_modules = set()
    for module in modules_to_wrap:
        if isinstance(module, str):
            # String module name - resolve to actual class
            resolved_module = _resolve_module_from_string(module)
            if resolved_module is not None:
                resolved_modules.add(resolved_module)
        else:
            # Already a module class
            resolved_modules.add(module)
    
    return resolved_modules


def get_fsdp_wrapper(fsdp_config, modules_to_wrap: Set = None):
    """
    Create FSDP wrapper function based on configuration.
    
    Args:
        fsdp_config: Configuration object with FSDP settings
        modules_to_wrap: Set/list of module types to wrap with FSDP (can be strings or classes)
    
    Returns:
        Partial function for FSDP wrapping
    """
    # Resolve string module names to actual classes
    modules_to_wrap = _resolve_modules_to_wrap(modules_to_wrap)
    
    sharding_strategy_dict = {
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
    }

    dtype_dict = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }

    # Handle both nested and flat config structures
    if hasattr(fsdp_config, 'mixed_precision'):
        mixed_precision_config = MixedPrecision(
            param_dtype=dtype_dict[fsdp_config.mixed_precision.param_dtype],
            reduce_dtype=dtype_dict[fsdp_config.mixed_precision.reduce_dtype],
            buffer_dtype=dtype_dict[fsdp_config.mixed_precision.buffer_dtype],
        )
        sharding_strategy = sharding_strategy_dict[fsdp_config.sharding_strategy]
    else:
        # Fallback for simpler config structure
        mixed_precision_config = MixedPrecision(
            param_dtype=dtype_dict.get(getattr(fsdp_config, 'param_dtype', 'fp32'), torch.float32),
            reduce_dtype=dtype_dict.get(getattr(fsdp_config, 'reduce_dtype', 'fp32'), torch.float32),
            buffer_dtype=dtype_dict.get(getattr(fsdp_config, 'buffer_dtype', 'fp32'), torch.float32),
        )
        sharding_strategy = sharding_strategy_dict.get(
            getattr(fsdp_config, 'sharding_strategy', 'FULL_SHARD'), 
            ShardingStrategy.FULL_SHARD
        )

    local_rank = comm.get_local_rank()

    fsdp_wrapper = partial(
        FSDP,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_config,
        device_id=local_rank,
        sync_module_states=True,
        use_orig_params=True,
        auto_wrap_policy=ModuleWrapPolicy(modules_to_wrap) if modules_to_wrap else None,
    )
    return fsdp_wrapper


def is_fsdp(x):
    """Check if model is wrapped with FSDP."""
    return isinstance(x, FSDP)


def is_sharded_fsdp(x):
    """Check if model is sharded FSDP (not NO_SHARD)."""
    return is_fsdp(x) and x.sharding_strategy is not ShardingStrategy.NO_SHARD


def free_if_fsdp(x):
    """Free FSDP parameters if model is sharded."""
    if is_sharded_fsdp(x):
        handles = x._handles
        true_list = [True for h in handles]
        _reshard(x, handles, true_list)


def get_fsdp_modules(x):
    """Get all FSDP modules from a model."""
    return FSDP.fsdp_modules(x)


def reshard_fsdp_model(x):
    """Reshard all FSDP modules in a model."""
    for m in get_fsdp_modules(x):
        free_if_fsdp(m)


def rankstr():
    """Get rank string for file naming."""
    return f"rank_{comm.get_rank()}"


class FSDPCheckpointer:
    """
    FSDP-aware checkpointer that handles distributed state dict saving/loading.
    
    Note: This is a simplified version without fvcore dependency.
    For full compatibility, consider using fvcore.common.checkpoint.Checkpointer as base.
    """
    
    def __init__(self, model, save_dir, save_to_disk=True, logger=None):
        self.model = model
        self.save_dir = save_dir
        self.save_to_disk = save_to_disk
        self.logger = logger or logging.getLogger(__name__)
        self.checkpointables = {}
        
    def add_checkpointable(self, key, obj):
        """Add an object with state_dict() method to be checkpointed."""
        self.checkpointables[key] = obj
    
    def save(self, name: str, **kwargs: Any) -> None:
        """
        Save model and checkpointables to a file.

        Args:
            name (str): name of the file.
            kwargs (dict): extra arbitrary data to save.
        """
        if not self.save_dir or not self.save_to_disk:
            return

        # Ensure save directory exists
        os.makedirs(self.save_dir, exist_ok=True)

        data = {}
        with FSDP.state_dict_type(self.model, StateDictType.LOCAL_STATE_DICT):
            data["model"] = self.model.state_dict()

        for key, obj in self.checkpointables.items():
            data[key] = obj.state_dict()
        data.update(kwargs)

        basename = f"{name}.{rankstr()}.pth"
        save_file = os.path.join(self.save_dir, basename)
        assert os.path.basename(save_file) == basename, basename
        self.logger.info("Saving checkpoint to {}".format(save_file))
        torch.save(data, save_file)
        self.tag_last_checkpoint(basename)

    def load(self, path=None, checkpointables=None):
        """Load checkpoint from path."""
        if path is None:
            path = self.get_checkpoint_file()
        
        if not path or not os.path.exists(path):
            self.logger.info("No checkpoint found.")
            return {}
            
        self.logger.info(f"Loading checkpoint from {path}")
        with FSDP.state_dict_type(self.model, StateDictType.LOCAL_STATE_DICT):
            checkpoint = torch.load(path, map_location="cpu")
            
            # Load model state
            if "model" in checkpoint:
                self.model.load_state_dict(checkpoint["model"], strict=False)
                
            # Load other checkpointables
            for key, obj in self.checkpointables.items():
                if key in checkpoint:
                    obj.load_state_dict(checkpoint[key])
                    
        return checkpoint

    def has_checkpoint(self) -> bool:
        """
        Returns:
            bool: whether a checkpoint exists in the target directory.
        """
        save_file = os.path.join(self.save_dir, f"last_checkpoint.{rankstr()}")
        return os.path.exists(save_file)

    def get_checkpoint_file(self) -> str:
        """
        Returns:
            str: The latest checkpoint file in target directory.
        """
        save_file = os.path.join(self.save_dir, f"last_checkpoint.{rankstr()}")
        try:
            with open(save_file, "r") as f:
                last_saved = f.read().strip()
        except IOError:
            return ""
        return os.path.join(self.save_dir, last_saved)

    def tag_last_checkpoint(self, last_filename_basename: str) -> None:
        """
        Tag the last checkpoint.

        Args:
            last_filename_basename (str): the basename of the last filename.
        """
        if dist.is_initialized():
            dist.barrier()
        save_file = os.path.join(self.save_dir, f"last_checkpoint.{rankstr()}")
        with open(save_file, "w") as f:
            f.write(last_filename_basename)

# Expose ShardedGradScaler for compatibility
ShardedGradScaler = ShardedGradScaler