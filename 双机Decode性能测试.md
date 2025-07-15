vllm_ascend代码中有如下配置需要修改，修改点在/vllm-ascend/vllm_ascend/eplb/eplb_updator.py，其中43、80行作如下修改 
```
self.num_iterations: torch.int64 = 1600
policy_type = 1
```

主节点online启动脚本 脚本中，"dynamic_eplb":true 选项为true/false分别对应于动态eplb和基线（注：在有条件的情况下，基线应选一套不包含动态eplb合入的代码）
注意：脚本中注释的地方需要根据实际执行环境去配置，网卡号可通过ifconfig命令查到
```
export HCCL_BUFFSIZE=500
export HCCL_IF_IP= #主节点IP
export GLOO_SOCKET_IFNAME= #主节点网卡号
export TP_SOCKET_IFNAME= #主节点网卡号
export HCCL_SOCKET_IFNAME= #主节点网卡号

export VLLM_USE_V1=1
export VLLM_ENABLE_MC2=1
export ASCEND_LAUNCH_BLOCKING=0
export VLLM_VERSION=0.9.1
export VLLM_LOGGING_LEVEL=ERROR

pkill -9 python3
rm -rf /root/ascend/log/debug/plog/plog-*
rm -rf ./.torchair_cache/
rm -rf ./dynamo_*

vllm serve # 模型权重路径 \
  --host #主节点IP \
  --port 9106 \
  --data-parallel-size 8  \
  --data-parallel-size-local 4 \
  --data-parallel-address #主节点IP \
  --no-enable-prefix-caching \
  --data-parallel-rpc-port 13366 \
  --max-num-seqs 16 \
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

从节点online启动脚本 脚本中，"dynamic_eplb":true 选项为true/false分别对应于动态eplb和基线（注：在有条件的情况下，基线应选一套不包含动态eplb合入的代码）
注意：脚本中注释的地方需要根据实际执行环境去配置，网卡号可通过ifconfig命令查到
```
export HCCL_BUFFSIZE=500
export HCCL_IF_IP= #从节点IP
export GLOO_SOCKET_IFNAME= #从节点网卡号
export TP_SOCKET_IFNAME= #从节点网卡号
export HCCL_SOCKET_IFNAME= #从节点网卡号

export VLLM_USE_V1=1
export VLLM_ENABLE_MC2=1
export ASCEND_LAUNCH_BLOCKING=0
export VLLM_VERSION=0.9.1
export VLLM_LOGGING_LEVEL=ERROR

pkill -9 python3
rm -rf /root/ascend/log/debug/plog/plog-*
rm -rf ./.torchair_cache/
rm -rf ./dynamo_*

vllm serve # 模型权重路径 \
  --host #从节点IP \
  --headless \
  --port 9106 #端口号要和主节点设的一致\
  --data-parallel-size 8  \
  --data-parallel-size-local 4 \
  --data-parallel-address #主节点IP \
  --no-enable-prefix-caching \
  --data-parallel-rpc-port 13366 #端口号要和主节点设的一致\
  --max-num-seqs 16 \
  --quantization ascend \
  --tensor-parallel-size 4 \
  --data-parallel-start-rank 4 \
  --served-model-name dsv3 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --enable_expert_parallel \
  --gpu-memory-utilization 0.9 \
  --additional-config '{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":true, "enable_multistream_moe":false, "use_cached_graph":false},"dynamic_eplb":true}'

```


benchmark命令：
```
python3 /vllm路径/benchmarks/benchmark_serving.py --backend vllm --dataset-name random --random-input-len 128 --random-output-len 1024 --num-prompts 256 --ignore-eos --model dsv3 --tokenizer /mnt/nfs/weight/dsv3_w8a8 --host #主节点IP地址 --port 9106 --endpoint /v1/completions --max-concurrency 1024  --temperature 0 --seed 1000
```

基线性能

![图片3](https://github.com/user-attachments/assets/99b42b7d-e632-4c84-a055-8e32da910d24)


![图片4](https://github.com/user-attachments/assets/ffcb51e2-66ce-449b-a1f8-b346c3ad6b3c)


动态eplb性能

![图片3](https://github.com/user-attachments/assets/2a032fb0-6d4c-4d56-92cd-f7074f1efbb1)

![图片4](https://github.com/user-attachments/assets/47e7169b-8246-4657-af63-e41f2cd276d4)

叠加冗余专家： 

![image](https://github.com/user-attachments/assets/f7cebbeb-dd60-4aa3-9fe2-b9f95a09eab1)


