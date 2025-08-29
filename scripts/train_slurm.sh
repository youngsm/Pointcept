#!/bin/sh

cd $(dirname $(dirname "$0")) || exit
ROOT_DIR=$(pwd)
PYTHON=python

TRAIN_CODE=train_slurm.py

DATASET=scannet
CONFIG="None"
EXP_NAME=debug
WEIGHT="None"
RESUME=false
NUM_GPU=None
NUM_MACHINE=1
DIST_URL="auto"
SLURM_NATIVE=false

while getopts "p:d:c:n:w:g:m:r:s" opt; do
  case $opt in
    p)
      PYTHON=$OPTARG
      ;;
    d)
      DATASET=$OPTARG
      ;;
    c)
      CONFIG=$OPTARG
      ;;
    n)
      EXP_NAME=$OPTARG
      ;;
    w)
      WEIGHT=$OPTARG
      ;;
    r)
      RESUME=$OPTARG
      ;;
    g)
      NUM_GPU=$OPTARG
      ;;
    m)
      NUM_MACHINE=$OPTARG
      ;;
    s)
      SLURM_NATIVE=true
      ;;
    \?)
      echo "Invalid option: -$OPTARG"
      ;;
  esac
done

if [ "${NUM_GPU}" = 'None' ]
then
  NUM_GPU=`$PYTHON -c 'import torch; print(torch.cuda.device_count())'`
fi

echo "Experiment name: $EXP_NAME"
echo "Python interpreter dir: $PYTHON"
echo "Dataset: $DATASET"
echo "Config: $CONFIG"
echo "GPU Num: $NUM_GPU"
echo "Machine Num: $NUM_MACHINE"
echo "SLURM Native: $SLURM_NATIVE"

# For SLURM native mode, we don't need to set DIST_URL
if [ "$SLURM_NATIVE" = true ] && [ -n "$SLURM_NODELIST" ]; then
  echo "Using SLURM native distributed training"
  DIST_URL="env://"
else
  if [ -n "$SLURM_NODELIST" ]; then
    MASTER_HOSTNAME=$(scontrol show hostname "$SLURM_NODELIST" | head -n 1)
    MASTER_ADDR=$(getent hosts "$MASTER_HOSTNAME" | awk '{ print $1 }')
    MASTER_PORT=$((10000 + 0x$(echo -n "${DATASET}/${EXP_NAME}" | md5sum | cut -c 1-4 | awk '{print $1}') % 20000))
    DIST_URL=tcp://$MASTER_ADDR:$MASTER_PORT
  fi
fi

echo "Dist URL: $DIST_URL"

EXP_DIR=exp/${DATASET}/${EXP_NAME}
MODEL_DIR=${EXP_DIR}/model
CODE_DIR=${EXP_DIR}/code
CONFIG_DIR=configs/${DATASET}/${CONFIG}.py

LINKED_MODEL_DIR=/sdf/data/neutrino/youngsam/Pointcept/${EXP_DIR}/model

echo " =========> CREATE EXP DIR <========="
echo "Experiment dir: $ROOT_DIR/$EXP_DIR"
if [ "${RESUME}" = true ] && [ -d "$EXP_DIR" ]
then
  CONFIG_DIR=${EXP_DIR}/config.py
  WEIGHT=$MODEL_DIR/model_last.pth
else
  RESUME=false
  mkdir -p "$CODE_DIR"
  cp -r scripts tools pointcept "$CODE_DIR"
  mkdir -p "$LINKED_MODEL_DIR"
  ln -sfn "$LINKED_MODEL_DIR" "$MODEL_DIR"
fi

echo "Loading config in:" $CONFIG_DIR
export PYTHONPATH=./$CODE_DIR
echo "Running code in: $CODE_DIR"

sleep 0.5

echo " =========> RUN TASK <========="
ulimit -n 65536

# Determine the arguments based on SLURM native mode
if [ "$SLURM_NATIVE" = true ]; then
  # SLURM native mode - each SLURM task handles one GPU
  COMMON_ARGS="--config-file $CONFIG_DIR --slurm-native --options save_path=$EXP_DIR"
else
  # Original mode - use launch mechanism
  COMMON_ARGS="--config-file $CONFIG_DIR --num-gpus $NUM_GPU --num-machines $NUM_MACHINE --machine-rank ${SLURM_NODEID:-0} --dist-url $DIST_URL --options save_path=$EXP_DIR"
fi

if [ "${WEIGHT}" = "None" ]
then
    $PYTHON "$CODE_DIR"/tools/$TRAIN_CODE $COMMON_ARGS
else
    $PYTHON "$CODE_DIR"/tools/$TRAIN_CODE $COMMON_ARGS resume="$RESUME" weight="$WEIGHT"
fi