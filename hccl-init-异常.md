![image](https://github.com/user-attachments/assets/a720419d-0eeb-4c45-8a59-46c0fb1f1cd2)

![image](https://github.com/user-attachments/assets/ea64b1b4-89f9-4279-bbf8-87881785fc06)


#配置如下：


rm -rf /root/ascend/log/debug/*

pkill -9 python

export HCCL_IF_IP=33.213.203.231

export GLOO_SOCKET_IFNAME=bond0

export TP_SOCKET_IFNAME=bond0

export HCCL_SOCKET_IFNAME=bond0


ulimit -n

export TASK_QUEUE_ENABLE=1

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export VLLM_ENABLE_GRAPH_MODE=0

export VLLM_ENABLE_MC2=1

export VLLM_WORKER_MULTIPROC_METHOD=spawn

export HCCL_BUFFSIZE=800

export ASCEND_LAUNCH_BLOCKING=0

export VLLM_TORCH_PROFILER_DIR="/mnt/deepseek/cy/test/profiling"

export VLLM_USE_V1=1
export VLLM_VERSION=0.9.1
export PYTHONPATH=/mnt/deepseek/cy/v0.9.1/vllm:/mnt/deepseek/cy/v0.9.1/base/vllm-ascend:$PYTHONPATH

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=100


export VLLM_TORCH_PROFILER_DIR="/mnt/deepseek/cy/test/profiling"

vllm serve /mnt/deepseek/DeepSeek-R1-W8A8-VLLM/ \
        --host 0.0.0.0 \
        --port 8006 \
        --data-parallel-size 4  \
        --data-parallel-size-local 4 \
        --data-parallel-address 33.213.203.231 \
        --no-enable-prefix-caching \
        --data-parallel-rpc-port 13389 \
        --max-num-seqs 24 \
        --tensor-parallel-size 4 \
        --served-model-name dsv3 \
        --enable-expert-parallel \
        --max-model-len 2048 \
        --max-num-batched-tokens 2048 \
        --trust-remote-code \
        --quantization ascend \
        --gpu-memory-utilization 0.9 \
        --additional-config '{"ascend_scheduler_config":{"enabled":true},"enable_chunked_prefill":false,"torchair_graph_config":{"enabled":true, "enable_multistream_moe":false, "use_cached_graph":false},"expert_tensor_parallel_size":1}'
