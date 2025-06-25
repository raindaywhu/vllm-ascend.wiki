vllm_ascend代码中有如下配置需要修改，修改点在/vllm-ascend/vllm_ascend/eplb/eplb_updator.py，其中43、80行作如下修改 
```
self.num_iterations: torch.int64 = 1000
policy_type = 1
```

online启动脚本 脚本中，"dynamic_eplb":true 选项为true/false分别对应于动态eplb和基线（注：在有条件的情况下，基线应选一套不包含动态eplb合入的代码）
```
export HCCL_BUFFSIZE=500
export HCCL_IF_IP=xxxx
export GLOO_SOCKET_IFNAME=xx
export TP_SOCKET_IFNAME=xxx
export HCCL_SOCKET_IFNAME=xx

export VLLM_USE_V1=1
export VLLM_ENABLE_MC2=1
export ASCEND_LAUNCH_BLOCKING=0
export VLLM_EXPERT_DISTRIBUTION_RECORDER_DIR=/home/export_load
export VLLM_ALLOW_EXPERT_LOAD_COLLECTING=1
export VLLM_VERSION=0.9.1
rm -rf ./.torchair_cache/
rm -rf ./dynamo_*

vllm serve /mnt/nfs/weight/dsv3_w8a8 \
  --host 0.0.0.0 \
  --port 6006 \
  --data-parallel-size 4  \
  --data-parallel-size-local 4 \
  --data-parallel-address 141.61.39.177 \
  --no-enable-prefix-caching \
  --data-parallel-rpc-port 13366 \
  --max-num-seqs 64 \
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
benchmark命令：需要cd到vllm/benchmarks目录下
```
python3 benchmark_serving.py --backend vllm --dataset-name random --random-input-len 16 --random-output-len 2048 --num-prompts 100 --ignore-eos --model dsv3 --tokenizer /mnt/nfs/weight/dsv3_w8a8 --host xx.xx.xx.xx --port 8006 --endpoint /v1/completions --max-concurrency 500 --request-rate 500
```
跑benchmark前需要设置环境变量export VLLM_LOGGING_LEVEL=ERROR

基线性能

![图片3](https://github.com/user-attachments/assets/9a3b9438-9479-4b46-87ab-36269662c6dc)


动态eplb性能

![图片4](https://github.com/user-attachments/assets/b28cd392-22ef-410c-ad1d-93758e5a9609)


