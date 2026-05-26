import json
import sys
from typing import Any, Dict


def _to_builtin(value: Any) -> Any:
    """把 numpy / torch 等库对象转换成 JSON 可序列化的 Python 基础类型。"""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def sklearn_kmeans_operator(params: Dict[str, Any]) -> Dict[str, Any]:
    """调用 scikit-learn 开源库中的 KMeans 算子。"""
    import numpy as np
    from sklearn.cluster import KMeans

    # MATLAB/C 传入普通数组，Python 侧转换成 sklearn 需要的 numpy 数组。
    data = np.asarray(params["data"], dtype="float64")
    n_clusters = int(params.get("n_clusters", 2))
    random_state = int(params.get("random_state", 0))

    # 这里真正执行的是开源库 sklearn.cluster.KMeans。
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(data)

    return {
        "operator": "sklearn.cluster.KMeans",
        "labels": _to_builtin(labels),
        "cluster_centers": _to_builtin(model.cluster_centers_),
        "inertia": float(model.inertia_),
    }


def torchvision_resnet18_operator(params: Dict[str, Any]) -> Dict[str, Any]:
    """调用 torchvision 开源库中的 ResNet-18 网络算子。"""
    import torch
    from torchvision.models import resnet18

    # 示例默认随机生成输入；实际项目也可以从 MATLAB 传数组或传 .npy 文件路径。
    input_shape = [int(x) for x in params.get("input_shape", [1, 3, 224, 224])]
    device = str(params.get("device", "cpu"))
    top_k = int(params.get("top_k", 5))

    # 这里真正执行的是 torchvision.models.resnet18 提供的开源 CNN 算子。
    model = resnet18(weights=None).to(device)
    model.eval()

    x = torch.randn(*input_shape, device=device)
    with torch.no_grad():
        output = model(x)

    probability = torch.softmax(output, dim=1)
    values, indices = torch.topk(probability, k=min(top_k, probability.shape[1]), dim=1)

    return {
        "operator": "torchvision.models.resnet18",
        "input_shape": input_shape,
        "output_shape": list(output.shape),
        "top_indices": _to_builtin(indices[0]),
        "top_probabilities": _to_builtin(values[0]),
    }


def torch_adam_step_operator(params: Dict[str, Any]) -> Dict[str, Any]:
    """调用 PyTorch 开源库中的 Adam 优化器算子，演示优化类算子的使用方式。"""
    import torch

    learning_rate = float(params.get("learning_rate", 0.01))
    initial_value = float(params.get("initial_value", 1.0))
    target_value = float(params.get("target_value", 0.0))
    steps = int(params.get("steps", 5))

    # 构造一个最小优化问题，重点展示 torch.optim.Adam 这个开源优化器算子的调用。
    weight = torch.tensor([initial_value], dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([weight], lr=learning_rate)
    target = torch.tensor([target_value], dtype=torch.float32)

    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (weight - target).pow(2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    return {
        "operator": "torch.optim.Adam",
        "final_value": float(weight.detach()[0]),
        "losses": losses,
    }


OPERATORS = {
    # 统一注册表：MATLAB/C 通过这些名称选择要调用的开源库算子。
    "sklearn.kmeans": sklearn_kmeans_operator,
    "torchvision.resnet18": torchvision_resnet18_operator,
    "torch.optim.adam_step": torch_adam_step_operator,
}


def run_operator(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """按名称执行已注册的开源库算子，作为 MATLAB/C 等外部语言调用的统一入口。"""
    if name not in OPERATORS:
        raise ValueError(f"Unknown operator: {name}")
    return OPERATORS[name](params)


def main() -> int:
    """命令行入口：读取算子名称和 JSON 参数，执行后向标准输出打印 JSON 结果。"""
    if len(sys.argv) != 3:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Usage: python operator_entry.py <operator_name> '<json_params>'",
                },
                ensure_ascii=False,
            )
        )
        return 2

    try:
        operator_name = sys.argv[1]
        params_arg = sys.argv[2]
        if params_arg.startswith("@"):
            with open(params_arg[1:], "r", encoding="utf-8") as params_file:
                params = json.load(params_file)
        else:
            params = json.loads(params_arg)
        result = run_operator(operator_name, params)
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
