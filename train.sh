#!/bin/bash

# ==============================
# GPU 设置
# ==============================
export CUDA_VISIBLE_DEVICES=0
export hucfg_attention_rope_use=1
export hucfg_t_sampling="logitnorm"
# ==============================
# 基础参数
# ==============================
SEQ_LEN=128
FEATURE_SIZE=1

N_LAYER_ENC=4
N_LAYER_DEC=4
D_MODEL=96
N_HEADS=4


BATCH_SIZE=256
LR=1e-4
EPOCHS=1400

CKPT_DIR="../ckpts_flowts_bs${BATCH_SIZE}_lr${LR}"

EMA_DECAY=0.995

# ==============================
# 运行
# ==============================
python train.py \
    --seq_len $SEQ_LEN \
    --feature_size $FEATURE_SIZE \
    --n_layer_enc $N_LAYER_ENC \
    --n_layer_dec $N_LAYER_DEC \
    --d_model $D_MODEL \
    --n_heads $N_HEADS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --epochs $EPOCHS \
    --ckpt_dir $CKPT_DIR \
    --ema_decay $EMA_DECAY
