# MATLAB / C 调用 Python 开源算子库的最小方案

让 MATLAB/C 通过 Python 去使用已有开源库里的算子，例如：

- scikit-learn：KMeans、SVM、GBDT
- PyTorch / torchvision：CNN、ResNet、优化器、学习率调度器
- PyTorch Geometric：GNN
- Stable-Baselines3：强化学习算法
- Hugging Face Diffusers：扩散模型算子

核心模式是：

```text
MATLAB/C
  -> Python 统一入口 run_operator
  -> import 开源库
  -> 调用库里的具体算子
  -> 返回 MATLAB/C 可读的结果
```

## 1. Python 统一入口

例如调用 scikit-learn 的 KMeans：

```python
from sklearn.cluster import KMeans

model = KMeans(n_clusters=2)
labels = model.fit_predict(data)
```

调用 torchvision 的 ResNet-18：

```python
from torchvision.models import resnet18

model = resnet18(weights=None)
output = model(x)
```

调用 PyTorch 的 Adam 优化器：

```python
import torch

optimizer = torch.optim.Adam([weight], lr=0.01)
optimizer.step()
```

这些调用都封装在 `python/operator_entry.py` 中，并注册为：

```python
OPERATORS = {
    "sklearn.kmeans": sklearn_kmeans_operator,
    "torchvision.resnet18": torchvision_resnet18_operator,
    "torch.optim.adam_step": torch_adam_step_operator,
}
```

## 2. MATLAB 如何调用

MATLAB 先加载 Python 入口：

```matlab
entry = py.importlib.import_module("operator_entry");
```

然后构造参数并按名称调用算子：

```matlab
params = py.dict(pyargs( ...
    "n_clusters", int32(2), ...
    "data", data ...
));

result = entry.run_operator("sklearn.kmeans", params);
```

也就是说，MATLAB 不直接实现 KMeans、ResNet 或 Adam，而是把参数交给 Python，由 Python 导入对应开源库并执行。

## 3. 两种调用方式

简单算子可以在 MATLAB 中直接调用 Python 库：

```matlab
sklearnCluster = py.importlib.import_module("sklearn.cluster");
model = sklearnCluster.KMeans(pyargs("n_clusters", int32(2)));
```

复杂算子推荐走 `operator_entry.py` 包装层，因为它可以统一处理：

- MATLAB 数据到 numpy / torch tensor 的转换
- Python 异常处理
- 算子注册和名称管理
- JSON 输出
- C 和 MATLAB 共用同一套接口

## 4. C 如何调用

C 示例通过 JSON 文件传参：

```text
C 程序 -> python operator_entry.py sklearn.kmeans @sklearn_kmeans_params.json -> JSON 结果
```

这种方式同样适合替换成：

```text
torchvision.resnet18
torch.optim.adam_step
pyg.gcn
stable_baselines3.ppo
diffusers.pipeline
```
