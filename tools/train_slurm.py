"""
SLURM-Native Training Script

This script is designed to work with SLURM's native multi-processing,
similar to PyTorch Lightning's approach. Each SLURM task becomes one
PyTorch distributed process directly.

Author: Modified from original Pointcept train.py
"""

import sys
import os
import logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
from pointcept.engines.defaults import (
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.train import TRAINERS
from pointcept.utils import comm
import pointcept

print("="*100)
print(pointcept.__file__)
print("="*100)

def get_slurm_env():
    """Extract SLURM environment variables."""
    return {
        'job_id': os.environ.get('SLURM_JOB_ID'),
        'ntasks': int(os.environ.get('SLURM_NTASKS', 1)),
        'ntasks_per_node': int(os.environ.get('SLURM_NTASKS_PER_NODE', 1)),
        'nnodes': int(os.environ.get('SLURM_NNODES', 1)),
        'node_id': int(os.environ.get('SLURM_NODEID', 0)),
        'proc_id': int(os.environ.get('SLURM_PROCID', 0)),
        'local_id': int(os.environ.get('SLURM_LOCALID', 0)),
        'nodelist': os.environ.get('SLURM_NODELIST', '127.0.0.1'),
    }

def setup_slurm_distributed():
    """Initialize distributed training using SLURM environment."""
    if not all(env_var in os.environ for env_var in ['SLURM_PROCID', 'SLURM_NTASKS']):
        # Not running under SLURM, fall back to single GPU
        return False
    
    slurm_env = get_slurm_env()
    logger = logging.getLogger(__name__)
    
    # Set up distributed environment variables
    world_size = slurm_env['ntasks']
    rank = slurm_env['proc_id']
    local_rank = slurm_env['local_id']
    
    # Set CUDA device
    torch.cuda.set_device(local_rank)
    
    # Get master address from SLURM_NODELIST
    if 'MASTER_ADDR' not in os.environ:
        # Extract first node from SLURM_NODELIST
        nodelist = slurm_env['nodelist']
        if '[' in nodelist:
            # Format like: node[1-4] -> node1
            base = nodelist.split('[')[0]
            indices = nodelist.split('[')[1].split(']')[0]
            first_index = indices.split(',')[0].split('-')[0]
            master_addr = f"{base}{first_index}"
        elif ',' in nodelist:
            # Format like: node1,node2,node3 -> node1
            master_addr = nodelist.split(',')[0]
        else:
            # Single node
            master_addr = nodelist
        os.environ['MASTER_ADDR'] = master_addr
    
    # Set master port
    if 'MASTER_PORT' not in os.environ:
        # Use job ID to generate a unique port
        job_id = slurm_env['job_id']
        if job_id and len(job_id) >= 4:
            port = 20000 + int(job_id[-4:]) % 10000
        else:
            port = 29500  # Default
        os.environ['MASTER_PORT'] = str(port)
    
    logger.info(f"Initializing distributed training:")
    logger.info(f"  - World size: {world_size}")
    logger.info(f"  - Rank: {rank}")
    logger.info(f"  - Local rank: {local_rank}")
    logger.info(f"  - Master: {os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}")
    
    # Initialize process group
    dist.init_process_group(
        backend='nccl',
        world_size=world_size,
        rank=rank,
    )
    
    # Setup local process group for intra-node communication
    comm._LOCAL_PROCESS_GROUP = None
    nodes = slurm_env['nnodes']
    tasks_per_node = slurm_env['ntasks_per_node']
    
    for i in range(nodes):
        ranks_on_node = list(range(i * tasks_per_node, (i + 1) * tasks_per_node))
        pg = dist.new_group(ranks_on_node)
        if i == slurm_env['node_id']:
            comm._LOCAL_PROCESS_GROUP = pg
    
    return True

def main_worker(cfg):
    """Main worker function that runs the training."""
    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    trainer.train()

def default_argument_parser_slurm():
    """Argument parser adapted for SLURM native mode."""
    parser = default_argument_parser()
    
    # Add SLURM-specific options
    parser.add_argument(
        "--slurm-native",
        action="store_true",
        help="Use SLURM native multi-processing (no torch.multiprocessing.spawn)"
    )
    
    return parser

def main():
    """Main entry point."""
    logging.basicConfig(level=logging.INFO)
    
    args = default_argument_parser_slurm().parse_args()
    cfg = default_config_parser(args.config_file, args.options)
    
    # Check if we should use SLURM native mode
    use_slurm = args.slurm_native or 'SLURM_PROCID' in os.environ
    
    if use_slurm and setup_slurm_distributed():
        # Running under SLURM with native multi-processing
        print("Using SLURM native distributed training")
        main_worker(cfg)
    else:
        # Fall back to original launch mechanism
        print("Using original launch mechanism")
        from pointcept.engines.launch import launch
        launch(
            main_worker,
            num_gpus_per_machine=args.num_gpus,
            num_machines=args.num_machines,
            machine_rank=args.machine_rank,
            dist_url=args.dist_url,
            cfg=(cfg,),
        )

if __name__ == "__main__":
    main()