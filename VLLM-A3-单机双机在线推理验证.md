# 1 验证分支
```
vllm: v0.9.1 
vllm-ascend: v0.9.1-dev
```

# 2 单接口请求 & benchmark
## 2.1 单接口请求
```bash
curl -X POST -s http://141.61.39.185:20002/v1/completions -H "Content-Type: application/json" -d '{
"model": "auto",
"prompt": "San Francisco is a",
"max_tokens": 10,
"temperature": 0
}'
``` 

## 2.2 benchmark 
```bash
cd vllm/benchmarks
python3 benchmark_serving.py --backend vllm --dataset-name random --random-input-len 128 --random-output-len 10 --num-prompts 16 --ignore-eos --model auto --tokenizer /mnt/nfs/weight/dsv3_w8a8 --host 141.61.39.185 --port 20002 --endpoint /v1/completions --max-concurrency 16 --request-rate 64
```

# 3 单机启动
```bash
export HCCL_BUFFSIZE=500
export HCCL_IF_IP=141.61.39.185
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
  --port 20002 \
  --data-parallel-size 4  \
  --data-parallel-size-local 4 \
  --data-parallel-address 141.61.39.185 \
  --no-enable-prefix-caching \
  --data-parallel-rpc-port 13389 \
  --max-num-seqs 8 \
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
export HCCL_IF_IP=141.61.39.181
export GLOO_SOCKET_IFNAME="enp48s3u1u1"
export TP_SOCKET_IFNAME="enp48s3u1u1"
export HCCL_SOCKET_IFNAME="enp48s3u1u1"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=100
export VLLM_USE_V1=1

vllm serve /mnt/nfs/weight/dsv3_w8a8 \
  --host 0.0.0.0 \
  --port 20002 \
  --data-parallel-size 8 \
  --data-parallel-size-local 4 \
  --data-parallel-address 141.61.39.181 \
  --data-parallel-rpc-port 13389 \
  --tensor-parallel-size 4 \
  --seed 1024 \
  --served-model-name dsv3 \
  --max-model-len 4096 \
  --max-num-batched-tokens 4096 \
  --enable-expert-parallel \
  --trust-remote-code \
  --gpu-memory-utilization 0.8  \
  --additional-config '{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":true,"enable_multistream_shared_expert":false},"expert_tensor_parallel_size":1}'

```

## 4.2 slave 
```bash
export HCCL_IF_IP=141.61.39.185
export GLOO_SOCKET_IFNAME="enp48s3u1u1"
export TP_SOCKET_IFNAME="enp48s3u1u1"
export HCCL_SOCKET_IFNAME="enp48s3u1u1"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=100
export VLLM_USE_V1=1

vllm serve /mnt/nfs/weight/dsv3_w8a8 \
  --host 0.0.0.0 \
  --port 20002 \
  --headless \
  --data-parallel-size 8 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 4 \
  --data-parallel-address 141.61.39.181 \
  --data-parallel-rpc-port 13389 \
  --tensor-parallel-size 4 \
  --seed 1024 \
  --served-model-name dsv3 \
  --max-model-len 4096 \
  --max-num-batched-tokens 4096 \
  --enable-expert-parallel \
  --trust-remote-code \
  --gpu-memory-utilization 0.8  \
  --additional-config '{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":true,"enable_multistream_shared_expert":false},"expert_tensor_parallel_size":1}'

```


