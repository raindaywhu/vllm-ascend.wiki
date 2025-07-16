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
