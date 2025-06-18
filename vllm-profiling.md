    llm.start_profile()
    outputs = llm.generate(prompts, sampling_params)
    #if rank_id == 0:
    llm.stop_profile()

+++ b/vllm_ascend/worker/worker_v1.py
@@ -303,7 +303,7 @@ class NPUWorker(WorkerBase):
                     torch_npu.profiler.ProfilerActivity.CPU,
                     torch_npu.profiler.ProfilerActivity.NPU,
                 ],
-                with_stack=False,
+                with_stack=True,
                 profile_memory=False,
                 with_modules=False,
                 experimental_config=experimental_config,