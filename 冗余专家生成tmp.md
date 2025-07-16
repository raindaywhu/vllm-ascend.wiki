```
import json

def random_generation(n_layer=58, n_expert=256, start_layer_idx=0, device_count=128, n_redundant=128, output_name=""):
    expert_data = {}
    expert_data["moe_layer_count"] = n_layer
    layer_list = []
    for i in range(n_layer):
        layer = {"layer_id": start_layer_idx + i, "device_count": device_count}
        #irandom_placement = split_and_insert(n_expert, device_count, n_redundant)
        device_list = []
        #step = random_placement.shape[0] // device_count
        step = n_expert // device_count
        for j in range(device_count):
            device = {}
            device["device_id"] = j
            #device["device_expert"] = random_placement[j * step: (j + 1) * step].tolist()
            redundant_expert = 0 if j == device_count -1 else (j + 1) * step
            device["device_expert"] = [redundant_expert] + list(range(j * step, (j + 1) * step))
            device_list.append(device)
        layer["device_list"] = device_list
        layer_list.append(layer)

    expert_data["layer_list"] = layer_list
    json_file_path = output_name

    with open(json_file_path, "w") as f:
        json.dump(expert_data, f, indent=4)

    print(f"JSON file generated: {json_file_path}")


if __name__ == "__main__":
    n_layers = 58
    n_experts = 256
    card_num = 64
    n_redundant = 0
    output = "/mnt/nfs/w00595328/deployment64.json"

    random_generation(n_layers, n_experts, 0, card_num, n_redundant, output)

```
数据
<html>
<body>
<!--StartFragment--><div class="doc-table-edit-scorll" data-vt-id="bdn99xet" style="box-sizing: border-box; margin: 0px; padding: 0px; color: rgba(0, 0, 0, 0.65); font-family: -apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, &quot;Helvetica Neue&quot;, Arial, &quot;Noto Sans&quot;, sans-serif, &quot;Apple Color Emoji&quot;, &quot;Segoe UI Emoji&quot;, &quot;Segoe UI Symbol&quot;, &quot;Noto Color Emoji&quot;; font-size: 16px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; background-color: rgb(255, 255, 255); text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"><div class="slimScrollBar" style="box-sizing: border-box; margin: 0px; padding: 0px; clear: both; overflow: auto; color: rgb(73, 73, 73);">
4机 |   | TPOT-MEAN | TPOT-P90 | TPOT-P99 | TTFT-MEAN | num-prompts | max-concurrency | output-seq | rate
-- | -- | -- | -- | -- | -- | -- | -- | -- | --
custom2 | basic | 142.50 | 146.18 | 149.97 | 4430.22 | 256 | 128 | 1000 | 10k
eplb-0-64 | 140.83 | 141.40 | 146.91 | 7621.05 | 256 | 128 | 1000 | 10k
eplb-64-64 | 135.36 | 136.38 | 141.42 | 3489.66 | 256 | 128 | 1000 | 10k
137.55 | 142.76 | 145.23 | 4755.55
eplb-without-64-64 | 134.97 | 137.97 | 141.65 | 4159.96 | 256 | 128 | 1000 | 10k

</div></div><p data-vt-id="06g2guov" style="box-sizing: border-box; margin: 0px; padding-top: 0px; padding-right: 0px; padding-bottom: 0px !important; padding-left: 0px; line-height: 1.75; font-size: 16px; color: rgb(73, 73, 73); font-family: &quot;Huawei Sans&quot;; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; background-color: rgb(255, 255, 255); text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;">eplb-without指 禁用prefill热度采集</p><!--EndFragment-->
</body>
</html>