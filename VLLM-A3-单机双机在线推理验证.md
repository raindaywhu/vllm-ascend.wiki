# 1 验证分支
```
vllm: v0.9.1 
vllm-ascend: v0.9.1-dev
```

# 2 单接口请求 & benchmark
## 2.1 单接口请求
```bash
curl -X POST -s http://141.61.39.181:8006/v1/completions -H "Content-Type: application/json" -d '{
"model": "dsv3",
"prompt": "San Francisco is a",
"max_tokens": 120,
"ignore_eos": true,
"temperature": 0
}'
``` 

## 2.2 benchmark 
```bash
cd vllm/benchmarks
python3 benchmark_serving.py --backend vllm --dataset-name random --random-input-len 128 --random-output-len 10 --num-prompts 16 --ignore-eos --model dsv3 --tokenizer /mnt/nfs/weight/dsv3_w8a8 --host 141.61.39.181 --port 8006 --endpoint /v1/completions --max-concurrency 16 --request-rate 64
```

# 3 单机启动
```bash
export HCCL_BUFFSIZE=500
export HCCL_IF_IP=141.61.39.181
export GLOO_SOCKET_IFNAME=enp48s3u1u1
export TP_SOCKET_IFNAME=enp48s3u1u1
export HCCL_SOCKET_IFNAME=enp48s3u1u1

export VLLM_USE_V1=1
# export VLLM_ENABLE_MC2=0
export ASCEND_LAUNCH_BLOCKING=0

rm -rf ./.torchair_cache/
rm -rf ./dynamo_*

vllm serve /mnt/nfs/weight/dsv3_w8a8 \
  --host 0.0.0.0 \
  --port 8006 \
  --data-parallel-size 4  \
  --data-parallel-size-local 4 \
  --data-parallel-address 141.61.39.181 \
  --no-enable-prefix-caching \
  --data-parallel-rpc-port 13389 \
  --max-num-seqs 8 \
  --quantization ascend \
  --tensor-parallel-size 4 \
  --served-model-name dsv3 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --enable_expert_parallel \
  --gpu-memory-utilization 0.9 \
  --additional-config '{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":true, "enable_multistream_moe":false, "use_cached_graph":false},"dynamic_eplb":true}'
```

# 4 双机启动 
## 4.1 master
```bash

export HCCL_BUFFSIZE=500
export VLLM_ENABLE_MC2=1
export VLLM_USE_V1=1
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME=enp48s3u1u1
export TP_SOCKET_IFNAME=enp48s3u1u1
export HCCL_SOCKET_IFNAME=enp48s3u1u1

export ASCEND_LAUNCH_BLOCKING=0
export VLLM_VERSION=0.9.0
export VLLM_EXPERT_DISTRIBUTION_RECORDER_DIR=/home/export_load
MODEL_PATH=/mnt/nfs/weight/dsv3_w8a8

rm -rf .torchair_cache
vllm serve --model=$MODEL_PATH \
    --load-format=dsv3\
    --quantization ascend \
    --served-model-name auto \
    --trust-remote-code \
    --port 8006 \
    -tp=1 \
    --data-parallel-size 32 \
    --data-parallel-size-local 16 \
    --data-parallel-address 141.61.39.181 \
    --data-parallel-rpc-port 8003 \
    --trust-remote-code \
    --enable-expert-parallel \
    --max-num-seqs 24 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --block-size 128 \
    --no-enable-prefix-caching \
    --additional-config '{"torchair_graph_config":{"enabled":true,"use_cached_graph":true,"graph_batch_sizes":[24]},"ascend_scheduler_config":{"enabled":true}}' \
    --gpu-memory-utilization 0.90
```

## 4.2 slave 
```bash
export HCCL_BUFFSIZE=500
export VLLM_ENABLE_MC2=1
export VLLM_USE_V1=1
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME=enp48s3u1u1
export TP_SOCKET_IFNAME=enp48s3u1u1
export HCCL_SOCKET_IFNAME=enp48s3u1u1

export ASCEND_LAUNCH_BLOCKING=0
export VLLM_VERSION=0.9.0
export VLLM_EXPERT_DISTRIBUTION_RECORDER_DIR=/home/export_load
MODEL_PATH=/mnt/nfs/weight/dsv3_w8a8

rm -rf .torchair_cache
vllm serve --model=$MODEL_PATH \
    --headless \
    --load-format=auto \
    --quantization ascend \
    --served-model-name dsv3\
    --trust-remote-code \
    --port 8006 \
    -tp=1 \
    --data-parallel-size 32 \
    --data-parallel-size-local 16 \
    --data-parallel-rpc-port 8003 \
    --data-parallel-start-rank 16 \
    --trust-remote-code \
    --data-parallel-address 141.61.39.181 \
    --enable-expert-parallel \
    --max-num-seqs 24 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --block-size 128 \
    --no-enable-prefix-caching \
    --additional-config '{"torchair_graph_config":{"enabled":true,"use_cached_graph":true,"graph_batch_sizes":[24]},"ascend_scheduler_config":{"enabled":true}}' \
    --gpu-memory-utilization 0.90
```


## 5 Dynamic EPLB 配置
```
--additional-config '{"dynamic_eplb":true}'
self.num_iterations = 100 触发EPLB的迭代次数
self.gate_eplb = True 只触发一次

```

## 6 专家热度查询接口
## 6.1 接口
```bash 
curl -i http://141.61.39.181:8006/get_expert_load -o aa.json
```

## 7 热度统计周期更新
```bash
curl -X POST \
  http://141.61.39.181:8006/update_expert_load_statistical_period \
  -H "Content-Type: application/json" \
  -d '{"num_expert_load_gather": "2", "num_iterations": "3"}'
```
