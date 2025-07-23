1. 四机PD分离场景(2P1D)
1.1通用环境变量与设置（注意ranktable.json参考社区资料生成）

```python
export HCCL_IF_IP=141.61.39.177  # node ip
export GLOO_SOCKET_IFNAME=enp48s3u1u1 # ifname以实际为准
export TP_SOCKET_IFNAME=enp48s3u1u1
export HCCL_SOCKET_IFNAME=enp48s3u1u1
export DISAGGREGATED_PREFILL_RANK_TABLE_PATH=/home/yuanlinfeng/TX/ranktable.json
export OMP_PROC_BIND=false

export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V1=1
export HCCL_BUFFSIZE=1024
export VLLM_ASCEND_TRACE_RECOMPILES=1

rm -rf ./extra-info
rm -rf ~/ascend/log/debug/plog
export HCCL_DETERMINISTIC=True
```

1.2 Node 0 (P节点)

```python
vllm serve /mnt/nfs/levis/DeepSeek-R1_w8a8_vllm
--host 141.61.39.117
--port 20035
--data-parallel-size 2
--data-parallel-size-local 2
--data-parallel-address 141.61.39.117
--data-parallel-rpc-port 13348
--tensor-parallel-size 8
--no-enable-prefix-caching
--seed 1024
--served-model-name dsr1
--max-model-len 5200
--max-num-batched-tokens 16384
--max-num-seqs 4
--trust-remote-code
--gpu-memory-utilization 0.82
--enable-expert-parallel
--quantization ascend
--speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}'
--enforce-eager
--kv-transfer-config
'{"kv_connector": "LLMDataDistCMgrConnector",
"kv_buffer_device": "npu",
"kv_role": "kv_producer",
"kv_parallel_size": 1,
"kv_port": "20001",
"engine_id": "0",
"kv_connector_module_path": "vllm_ascend.distributed.llmdatadist_c_mgr_connector"
}'
--additional-config
'{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":false},"enable_weight_nz_layout":true,"expert_map_path":"/home/yuanlinfeng/TX/quantization/B100/expert_map_graph_eplb2.json"}'

​```

1.3 Node 1 (P节点)

```python
vllm serve /mnt/nfs/levis/DeepSeek-R1_w8a8_vllm
--host 141.61.39.145
--port 20035
--data-parallel-size 2
--data-parallel-size-local 2
--data-parallel-address 141.61.39.145
--data-parallel-rpc-port 13348
--tensor-parallel-size 8
--seed 1024
--served-model-name dsr1
--max-model-len 5200
--max-num-batched-tokens 16384
--max-num-seqs 4
--trust-remote-code
--gpu-memory-utilization 0.82
--enable-expert-parallel
--quantization ascend
--speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}'
--enforce-eager
--kv-transfer-config
'{"kv_connector": "LLMDataDistCMgrConnector",
"kv_buffer_device": "npu",
"kv_role": "kv_producer",
"kv_parallel_size": 1,
"kv_port": "20001",
"engine_id": "0",
"kv_connector_module_path": "vllm_ascend.distributed.llmdatadist_c_mgr_connector"
}'
--additional-config
'{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":false},"enable_weight_nz_layout":true,"expert_map_path":"/home/yuanlinfeng/TX/quantization/B100/expert_map_graph_eplb2.json"}'

```
​
1.4 Node2 （D节点）

```python

vllm serve /mnt/nfs/levis/DeepSeek-R1_w8a8_vllm
--host 141.61.39.173
--port 20035
--data-parallel-size 32
--data-parallel-size-local 16
--data-parallel-address 141.61.39.173
--data-parallel-rpc-port 13395
--tensor-parallel-size 1
--no-enable-prefix-caching
--seed 1024
--served-model-name dsr1
--max-model-len  5200
--max-num-batched-tokens 256
--max-num-seqs 28
--trust-remote-code
--gpu-memory-utilization 0.94
--enable-expert-parallel
--speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}'
--quantization ascend
--kv-transfer-config
'{"kv_connector": "LLMDataDistCMgrConnector",
"kv_buffer_device": "npu",
"kv_role": "kv_consumer",
"kv_parallel_size": 1,
"kv_port": "20001",
"engine_id": "0",
"kv_connector_module_path": "vllm_ascend.distributed.llmdatadist_c_mgr_connector"
}'
--additional-config
'{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":true,"enable_kv_nz":false,"enable_multistream_moe":false,"enable_multistream_mla":false,"graph_batch_sizes":[28]},"enable_weight_nz_layout":true,"expert_tensor_parallel_size":1,"expert_map_path":"/home/yuanlinfeng/TX/quantization/B100/expert_map_graph_eplb32.json"}'

```

1.5 Node3 (D节点)

```python

vllm serve /mnt/nfs/levis/DeepSeek-R1_w8a8_vllm
--host 0.0.0.0
--port 20035
--headless
--data-parallel-size 32
--data-parallel-size-local 16
--data-parallel-start-rank 16
--data-parallel-address 141.61.39.173
--data-parallel-rpc-port 13395
--tensor-parallel-size 1
--no-enable-prefix-caching
--seed 1024
--served-model-name dsr1
--max-model-len  5200
--max-num-batched-tokens 256
--max-num-seqs 28
--trust-remote-code
--gpu-memory-utilization 0.94
--enable-expert-parallel
--speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}'
--quantization ascend
--kv-transfer-config
'{"kv_connector": "LLMDataDistCMgrConnector",
"kv_buffer_device": "npu",
"kv_role": "kv_consumer",
"kv_parallel_size": 1,
"kv_port": "20001",
"engine_id": "0",
"kv_connector_module_path": "vllm_ascend.distributed.llmdatadist_c_mgr_connector"
}'
--additional-config
'{"ascend_scheduler_config":{"enabled":true},"torchair_graph_config":{"enabled":true,"enable_kv_nz":false,"enable_multistream_moe":false,"enable_multistream_mla":false,"graph_batch_sizes":[28]},"enable_weight_nz_layout":true,"expert_tensor_parallel_size":1,"expert_map_path":"/home/yuanlinfeng/TX/quantization/B100/expert_map_graph_eplb32.json"}'

```
​
1.6 toy_proxy_with_high_connections.py(091-dev分支已上库，即toy_proxy_server.py):

```python

# Adapted from https://github.com/vllm-project/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py

# SPDX-License-Identifier: Apache-2.0

import argparse
import itertools
import os
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from vllm.logger import init_logger
from httpx import Limits


logger = init_logger(__name__)

SERVICE_TYPE_PREFILL = "prefill"
SERVICE_TYPE_DECODE = "decode"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    limit = Limits(max_connections=100000, max_keepalive_connections=100000)

    # Create prefill clients
    for i, (host, port) in enumerate(global_args.prefiller_instances):
        prefiller_base_url = f'http://{host}:{port}'
        app.state.prefill_clients.append({
            'client':
            httpx.AsyncClient(timeout=None, base_url=prefiller_base_url, limits=limit),
            'host':
            host,
            'port':
            port,
            'id':
            i
        })

    # Create decode clients
    for i, (host, port) in enumerate(global_args.decoder_instances):
        decoder_base_url = f'http://{host}:{port}'
        app.state.decode_clients.append({
            'client':
            httpx.AsyncClient(timeout=None, base_url=decoder_base_url, limits=limit),
            'host':
            host,
            'port':
            port,
            'id':
            i
        })

    # Initialize round-robin iterators
    app.state.prefill_iterator = itertools.cycle(
        range(len(app.state.prefill_clients)))
    app.state.decode_iterator = itertools.cycle(
        range(len(app.state.decode_clients)))

    print(f"Initialized {len(app.state.prefill_clients)} prefill clients "
          f"and {len(app.state.decode_clients)} decode clients.")

    yield

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info['client'].aclose()

    for client_info in app.state.decode_clients:
        await client_info['client'].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")

    # For prefiller instances
    parser.add_argument("--prefiller-hosts",
                        "--prefiller-host",
                        type=str,
                        nargs="+",
                        default=["localhost"])
    parser.add_argument("--prefiller-ports",
                        "--prefiller-port",
                        type=int,
                        nargs="+",
                        default=[8100])

    # For decoder instances
    parser.add_argument("--decoder-hosts",
                        "--decoder-host",
                        type=str,
                        nargs="+",
                        default=["localhost"])
    parser.add_argument("--decoder-ports",
                        "--decoder-port",
                        type=int,
                        nargs="+",
                        default=[8200])

    args = parser.parse_args()

    # Validate and pair hosts with ports
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller hosts must match number of prefiller ports")

    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError(
            "Number of decoder hosts must match number of decoder ports")

    # Create tuples of (host, port) for each service type
    args.prefiller_instances = list(
        zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))

    return args


def get_next_client(app, service_type: str):
    """
    Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: Either 'prefill' or 'decode'

    Returns:
        The next client to use
    """
    if service_type == SERVICE_TYPE_PREFILL:
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    elif service_type == SERVICE_TYPE_DECODE:
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_service(client_info: dict, endpoint: str,
                                  req_data: dict, request_id: str):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    req_data['kv_transfer_params'] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id
    }

    response = await client_info['client'].post(endpoint,
                                                json=req_data,
                                                headers=headers)
    response.raise_for_status()

    return response


async def stream_service_response(client_info: dict, endpoint: str,
                                  req_data: dict, request_id: str):
    """
    Asynchronously stream response from a service using a client from the pool.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id
    }

    async with client_info['client'].stream("POST",
                                            endpoint,
                                            json=req_data,
                                            headers=headers) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


@app.post("/v1/completions")
async def handle_completions(request: Request):
    response = await handle_request(request, "/v1/completions")

    return response


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    response = await handle_request(request, "/v1/chat/completions")

    return response


async def handle_request(request: Request, endpoint: str):
    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())

        # Get the next prefill client in round-robin fashion
        prefill_client_info = get_next_client(request.app,
                                              SERVICE_TYPE_PREFILL)

        # Send request to prefill service
        response = await send_request_to_service(prefill_client_info, endpoint,
                                                 req_data, request_id)

        # Extract the needed fields
        response_json = response.json()
        kv_transfer_params = response_json.get('kv_transfer_params', {})
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params

        # Get the next decode client in round-robin fashion
        decode_client_info = get_next_client(request.app, SERVICE_TYPE_DECODE)

        logger.debug("Using %s %s", prefill_client_info, decode_client_info)
        # Stream response from decode service
        async def generate_stream():

            async for chunk in stream_service_response(decode_client_info,
                                                       endpoint,
                                                       req_data,
                                                       request_id=request_id):

                yield chunk
        return StreamingResponse(generate_stream(),
                                 media_type="application/json")

    except Exception as e:
        import sys
        import traceback
        exc_info = sys.exc_info()
        print(
            f"Error occurred in disagg prefill proxy server with {endpoint} endpoint"
        )
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.get("/healthcheck")
async def healthcheck():
    """Simple endpoint to check if the server is running."""
    return {
        "status": "ok",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients)
    }


@app.post("/start_profile")
async def start_profile():
    """Simple endpoint to start profiling."""
    for client_info in app.state.prefill_clients:
        async with client_info['client'].stream("POST",
                                                "/start_profile") as response:
            response.raise_for_status()

    for client_info in app.state.decode_clients:
        async with client_info['client'].stream("POST",
                                                "/start_profile") as response:
            response.raise_for_status()
    return {"status": "ok"}


@app.post("/stop_profile")
async def stop_profile():
    """Simple endpoint to stop profiling."""
    for client_info in app.state.prefill_clients:
        async with client_info['client'].stream("POST",
                                                "/stop_profile") as response:
            response.raise_for_status()

    for client_info in app.state.decode_clients:
        async with client_info['client'].stream("POST",
                                                "/stop_profile") as response:
            response.raise_for_status()
    return {"status": "ok"}


if __name__ == '__main__':
    global global_args
    global_args = parse_args()

    import uvicorn
    uvicorn.run(app, host=global_args.host, port=global_args.port)

​```

在每台节点上启动脚本拉起服务后，在选定的一台P节点上通过以下指令启动proxy （此处样例为2P1D 四机场景）：

```shell

python toy_proxy_with_high_connections.py \
    --prefiller-hosts 141.61.39.117 141.61.39.145 \
    --prefiller-ports 20035 20035 \
    --decoder-hosts 141.61.39.173 \
    --decoder-ports 20035 \
    --port 12347 \
```
```
或者
#prefiller-hosts表示P节点IP，localhost表示当前机器，prefiller-ports为脚本里面的端口号，decoder-hosts为D节点的端口号，port 可以任取，这个port在客户端里面要填写， 如果是从非本地来进行请求，需要使用 --host 141.61.57.129 同时在客户端口也要使用IP
python toy_proxy_server_chat.py --prefiller-hosts localhost 141.61.81.132 --prefiller-ports 20002 20002 --decoder-hosts 141.61.81.32 --decoder-ports 20002  --port 12347 
