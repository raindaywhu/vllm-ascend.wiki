EP 32

cat bench_custom.sh 

set -x
REQ_RATE=10000

总并发数 = max-num-seqs * dp
MAX_CONCURRENCY=768

总数据量
NUM_PROMPTS=500

MODEL=/mnt/deepseek/DeepSeek-R1-W8A8-VLLM
WORKDIR=/mnt/deepseek/pengyu.zwg/scripts/EPLB/
HOST_URL=http://0.0.0.0:8006
data_name=test
data_path=/mnt/deepseek/pengyu.zwg/scripts/EPLB/benchmarks/datas/gsm8k/${data_name}.jsonl

pushd $WORKDIR
python benchmarks/benchmark_serving.py \
        --backend vllm \
        --num-prompts $NUM_PROMPTS \
        --trust-remote-code \
        --model $MODEL \
        --dataset-name gsm8k \
        --served-model-name auto \
        --request-rate 20 \
        --dataset-path $data_path \
        --request-rate $REQ_RATE \
        --metric-percentiles 90  \
        --base-url $HOST_URL \
        --max-concurrency $MAX_CONCURRENCY
popd

#run master

export VLLM_ENABLE_MC2=1

export VLLM_USE_V1=1

export TASK_QUEUE_ENABLE=1

source /usr/local/Ascend/ascend-toolkit/set_env.sh

source /usr/local/Ascend/nnal/atb/set_env.sh


export VLLM_VERSION=0.9.0
MODEL_PATH=/mnt/deepseek/DeepSeek-R1-W8A8-VLLM


rm -rf .torchair_cache


 --max-num-seqs 24  每个DP的最大请求数
 --max-model-len 4096 每个请求的最大输入+输出长度
 --max-num-batched-tokens 每个dp域的最大batch size
 

vllm serve --model=$MODEL_PATH \
    --load-format=prefetch_auto \
    --quantization ascend \
    --served-model-name auto \
    --trust-remote-code \
    --port 8006 \
    -tp=8 \
    --data-parallel-size 4 \
    --data-parallel-size-local 2 \
    --data-parallel-address 33.213.203.231 \
    --data-parallel-rpc-port 8003 \
    --trust-remote-code \
    --enable-expert-parallel \
    --max-num-seqs 24 \
    --max-model-len 4096 \
    --max-num-batched-tokens 2048 \
    --block-size 128 \
    --no-enable-prefix-caching \
    --additional-config '{"torchair_graph_config":{"enabled":true,"use_cached_graph":true,"graph_batch_sizes":[24]},"ascend_scheduler_config":{"enabled":true}}' \
    --gpu-memory-utilization 0.90 &> master.log &
disown

#run slave

export VLLM_ENABLE_MC2=1
export VLLM_USE_V1=1
export TASK_QUEUE_ENABLE=1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export VLLM_VERSION=0.9.0
# MODEL_PATH=/mnt/deepseek/pengyu.zwg/models/DeepSeek-R1-W8A8-VLLM-5layer
MODEL_PATH=/mnt/deepseek/DeepSeek-R1-W8A8-VLLM

rm -rf .torchair_cache
vllm serve --model=$MODEL_PATH \
    --headless \
    --load-format=prefetch_auto \
    --quantization ascend \
    --served-model-name auto \
    --trust-remote-code \
    --port 8006 \
    -tp=8 \
    --data-parallel-size 4 \
    --data-parallel-size-local 2 \
    --data-parallel-rpc-port 8003 \
    --data-parallel-start-rank 2 \
    --trust-remote-code \
    --data-parallel-address 33.213.203.231 \
    --enable-expert-parallel \
    --max-num-seqs 24 \
    --max-model-len 4096 \
    --max-num-batched-tokens 2048 \
    --block-size 128 \
    --no-enable-prefix-caching \
    --additional-config '{"torchair_graph_config":{"enabled":true,"use_cached_graph":true,"graph_batch_sizes":[24]},"ascend_scheduler_config":{"enabled":true}}' \
    --gpu-memory-utilization 0.90 &> slave.log &
disown

#run single


cat /mnt/deepseek/gxy/2-script/run_single_0630.sh 
export VLLM_ENABLE_MC2=1
export VLLM_USE_V1=1
export TASK_QUEUE_ENABLE=1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_LAUNCH_BLOCKING=0
export VLLM_VERSION=0.9.0
MODEL_PATH=/mnt/deepseek/DeepSeek-R1-W8A8-VLLM

rm -rf .torchair_cache
nohup python -m vllm.entrypoints.openai.api_server --model=$MODEL_PATH \
    --load-format=prefetch_auto \
    --quantization ascend \
    --served-model-name auto \
    --trust-remote-code \
    --distributed-executor-backend=mp \
    --port 8006 \
    -tp=8 \
    -dp=2 \
    --enable-expert-parallel \
    --max-num-seqs 24 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --block-size 128 \
    --no-enable-prefix-caching \
    --additional-config '{"torchair_graph_config":{"enabled":true,"use_cached_graph":true,"graph_batch_sizes":[24]},"ascend_scheduler_config":{"enabled":true}, "expert_map_path": "/mnt/deepseek/pengyu.zwg/scripts/EPLB/expert_map_dir/GSM8K/expert_maps/delta_gsm8k_temp0.0_16_16.json"}' \
    --gpu-memory-utilization 0.90 &> single.log &
disown






不重新安装vllm/vllm-ascend 方法

export VLLM_VERSION=0.9.1

export PYTHONPATH=/mnt/deepseek/cy/v0.9.1/vllm:/mnt/deepseek/v0.9.1/vllm-ascend:$PYTHONPATH


#!/bin/bash

TEMPERATURE=${TEMPERATURE:-"0.0"}


cd /path/to/vllm/benchmarks
python benchmark_serving.py \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --dataset-name random \
    --trust-remote-code \
    --ignore-eos \
    --host ${OPENAI_API_SERVER_HOST} \
    --port ${1:-"8000"} \
    --model ${MODEL_PATH} \
    --served-model-name auto \
    --temperature ${TEMPERATURE} \
    --random-input-len 4096 \
    --random-output-len 12 \
    --num-prompts 1 \
    --metric-percentiles "50,90,99" \
    --profile


diff --git a/vllm_ascend/worker/model_runner_v1.py b/vllm_ascend/worker/model_runner_v1.py
index c000410..062edb4 100644
--- a/vllm_ascend/worker/model_runner_v1.py
+++ b/vllm_ascend/worker/model_runner_v1.py
@@ -36,6 +36,7 @@ from vllm.attention import AttentionType, get_attn_backend
 from vllm.attention.layer import Attention
 from vllm.config import CompilationLevel, VllmConfig
 from vllm.distributed import get_tensor_model_parallel_world_size
+from vllm.distributed.kv_transfer import has_kv_transfer_group
 from vllm.distributed.parallel_state import get_dp_group, get_pp_group
 from vllm.forward_context import set_forward_context
 from vllm.inputs import INPUT_REGISTRY
@@ -1197,8 +1198,13 @@ class NPUModelRunner(LoRAModelRunnerMixin):
         # maximum num_tokens.
         num_reqs = self.scheduler_config.max_num_seqs
         num_tokens = self.max_num_tokens
-        min_tokens_per_req = num_tokens // num_reqs
+        # TODO: Decoding doesn't need `max_num_tokens` for profiles; just set
+        # `max_num_seqs`.  However, for MTP, this might require adjustment.
+        if has_kv_transfer_group() and \
+            self.vllm_config.kv_transfer_config.is_kv_consumer:
+            num_tokens = num_reqs
 
+        min_tokens_per_req = num_tokens // num_reqs
         num_scheduled_tokens_list = [min_tokens_per_req] * num_reqs
         num_scheduled_tokens_list[-1] += num_tokens % num_reqs
         assert sum(num_scheduled_tokens_list) == num_tokens
@@ -1217,7 +1223,7 @@ class NPUModelRunner(LoRAModelRunnerMixin):
         ]
 
         # Trigger compilation for general shape.
-        hidden_states = self._dummy_run(self.max_num_tokens)
+        hidden_states = self._dummy_run(num_tokens)
 
         if get_pp_group().is_last_rank:
             hidden_states = hidden_states[logit_indices]


diff --git a/vllm/distributed/kv_transfer/kv_connector/v1/shared_storage_connector.py b/vllm/distributed/kv_transfer/kv_connector/v1/shared_storage_connector.py
index f86b92692..8d859f4f4 100644
--- a/vllm/distributed/kv_transfer/kv_connector/v1/shared_storage_connector.py
+++ b/vllm/distributed/kv_transfer/kv_connector/v1/shared_storage_connector.py
@@ -12,7 +12,7 @@ from vllm.config import VllmConfig
 from vllm.distributed.kv_transfer.kv_connector.v1.base import (
     KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
 from vllm.logger import init_logger
-from vllm.v1.attention.backends.mla.common import MLACommonMetadata
+# from vllm.v1.attention.backends.mla.common import MLACommonMetadata
 from vllm.v1.core.sched.output import SchedulerOutput
 
 if TYPE_CHECKING:
@@ -98,6 +98,7 @@ class SharedStorageConnector(KVConnectorBase_V1):
             The number of elements in kv_caches and layer_names should be 
             the same.
         """
+        return
         attn_metadata = forward_context.attn_metadata
 
         def inject_kv_into_layer(
@@ -247,6 +248,7 @@ class SharedStorageConnector(KVConnectorBase_V1):
         # NOTE: in current v1 scheduler, the num_computed_tokens is aligned
         # with the block granularity. And it expects the returned blocks and
         # num_computed_tokens to also be aligned with the block granularity.
+        return len(request.prompt_token_ids) - 1, False
         if not self._found_match_for_request(request):
             return 0, False

