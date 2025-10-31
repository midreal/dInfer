#!/bin/bash
# 不同配置的性能测试

echo "=== 配置1: threshold=0.8 ==="
python test_speed.py --gpu 0,1,2,3,4,5,6,7 --block_length 128 --num_iter 3 --threshold 0.8 --use_tp

echo ""
echo "=== 配置2: threshold=0.7 ==="
python test_speed.py --gpu 0,1,2,3,4,5,6,7 --block_length 128 --num_iter 3 --threshold 0.7 --use_tp

echo ""
echo "=== 配置3: threshold=0.85, hierarchy decoding ==="
python test_speed.py --gpu 0,1,2,3,4,5,6,7 --block_length 128 --num_iter 3 --threshold 0.85 --low_threshold 0.5 --use_tp
