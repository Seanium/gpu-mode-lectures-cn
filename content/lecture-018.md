本讲由 **Kapil Sharma**（Meta 推荐系统软件工程师，长期基于 PyTorch 负责推荐模型预处理、训练、评估与推理全生命周期组件开发）主讲，主题为 **融合内核（Fused Kernels）与 `torch.compile`**。不同于常见的纯 LLM 视角，本讲从工业级 **深度推荐模型（DLRM, Deep Learning Recommendation Model）** 切入，系统演示如何从零搭建模型、借助 PyTorch Profiler / TensorBoard / Chrome Trace 定位真实瓶颈（`CUDA_LAUNCH_BLOCKING=1` 揭露同步开销、从朴素 `index_hash` 演进到向量化 `modulus_hash`）、利用 `torch.compile` 自动生成融合 Triton 内核并降低显存峰值，最后以 **LoRA + Simple MLP** 为完整案例，展示如何把 `torch.compile` 当作“Triton / CUDA 内核学习伴侣”，手写并验证定制化的 Triton 与 CUDA C++ 融合内核，并探讨跨层 GEMM 融合的分块依赖陷阱。

本页完整整理上游目录 `upstream/lecture_018/` 中的全部内容，包括 `README.md`、`FusedKernels.ipynb`、`criteo_dataset.py`、`model.py`、`model_train.py`、超参数配置、`output_triton_code/` 生成产物、`lora_on_simple_mlp.py`、`torch_compile_generated_triton.py`、`torch_compile_generated_cpu.py` 以及 `kernels/` 下全部 Triton 与 CUDA C++ 源码及 19 张架构与性能剖析截图。

---

## 一、课程概览、主讲人与上游资料索引

### 1.1 讲义摘要与演讲结构（`README.md` & `FusedKernels.ipynb`）

为了榨干底层硬件性能，**算子/内核融合（Kernel Fusion）** 一直是最核心的优化手段之一。过去研究者与系统工程师往往需要手工用原生 CUDA 或 CPU 内核重写关键路径，而 `torch.compile` 致力于让融合内核的生成变得自动化与低门槛。本讲围绕以下六个递进环节展开：

1. **深入 DLRM**：解析开源深度推荐系统架构与 Criteo 数据集特征；
2. **从零构建 DLRM**：用原生 PyTorch 实现 DenseArch、SparseArch、交互层与预测层；
3. **性能剖析（Profiler Traces）**：逐帧分析 TensorBoard 与 Chrome Trace，排查同步陷阱与哈希瓶颈；
4. **`torch.compile` 实战**：观测编译前后的显存占用、执行流图与 TorchInductor 生成代码；
5. **手写融合内核**：阅读 Inductor 生成的 Triton 代码，进而手写 Triton 与原生 CUDA 内核（含 LibTorch CMake 与 `load_inline` 两种集成方式）；
6. **实战案例：LoRA 融合内核**：结合 LoRA + MLP 对比 `torch.compile`（GPU Triton / CPU C++ SIMD）、手写 Triton/CUDA 融合内核及跨层全融合的数学约束。

### 1.2 课程配套代码与参考资料清单

- **讲义源码仓库**：`https://github.com/kapilsh/cuda-mode-lecture`（数据目录：`.../tree/main/data`）
- **Chrome Trace 查看方式**：浏览器访问 `chrome://tracing`（或 Perfetto UI）
- **DLRM 官方博客**：[DLRM: An advanced, open source deep learning recommendation model](https://ai.meta.com/blog/dlrm-an-advanced-open-source-deep-learning-recommendation-model/)
- **DLRM 原始论文**：[Deep Learning Recommendation Model for Personalization and Recommendation Systems (arXiv:1906.00091)](https://arxiv.org/pdf/1906.00091)
- **DLRM 官方仓库**：`https://github.com/facebookresearch/dlrm`
- **Criteo 1TB 点击日志数据集**：`https://ailab.criteo.com/download-criteo-1tb-click-logs-dataset/`（对应 Kaggle 竞赛：`https://www.kaggle.com/c/criteo-display-ad-challenge`）
- **PyTorch Profiler 与 TensorBoard 教程**：[PyTorch Profiler with TensorBoard](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html)
- **`TORCH_LOGS` 与 `torch.compile` 调试指南**：[TORCH_LOGS with torch.compile](https://pytorch.org/tutorials/recipes/torch_logs.html#beta-using-torch-logs-python-api-with-torch-compile)
- **LoRA 原始论文**：[LoRA: Low-Rank Adaptation of Large Language Models (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685)
- **从零实现 LoRA 教程**：[Code LoRA From Scratch (Lightning AI)](https://lightning.ai/lightning-ai/studios/code-lora-from-scratch)
- **模型计算图可视化工具**：[Netron](https://netron.app/)
- **GPU 性能建模必读文章**：Horace He — [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)

---

## 二、DLRM 架构与从零实现

### 2.1 模型架构与系统约束

**DLRM（Deep Learning Recommendation Model）** 同时处理稠密连续特征与稀疏类别特征，其前向拓扑分为四段：

1. **Bottom Dense MLP（稠密特征塔）**：接收全部稠密数值特征，经由全连接 MLP 映射至与嵌入向量对齐的隐空间；
2. **Sparse Embedding Tables（稀疏嵌入层）**：接收离散类别特征，通过查表（Embedding Lookup）将高维稀疏 ID 映射为低维稠密向量；
3. **Dense-Sparse Interaction Layer（特征交互层）**：对稠密塔输出与全部稀疏嵌入向量做两两内积/外积交互，捕捉高阶组合特征；
4. **Top Prediction MLP（预测层）**：将交互特征展平后输入顶层 MLP 与 Sigmoid，输出广告点击概率（Click / No-Click）。

![DLRM 模型整体架构图：底部左侧为稀疏特征对应的多个 Embedding 表，底部右侧为稠密特征对应的 Bottom MLP，中间通过两两交互层融合后送入顶层 Top MLP 输出点击率预测](/assets/images/l018_data_dlrm_model.png)

在系统资源约束方面（讲义原 Notebook 附有一张展示硬件带宽/容量瓶颈的动图），令：

- $D$ 表示稠密特征经 Bottom MLP 后的输出维度；
- $S$ 表示稀疏类别特征的数量；
- $E$ 表示每个稀疏特征的平均嵌入维度（Embedding Dimension）。

在本讲实现的简化外积交互版本中，拼接后的特征长度为 $D + S \cdot E$，交互输出经展平后的规模呈平方级增长（讲义标注交互复杂度量级为 $O((D \cdot S \cdot E)^2)$，在后文 `model.py` 中具体体现为 `concat_size * concat_size`）。当特征数或维度放大时，显存容量、HBM 带宽与顶层第一层 Linear 的矩阵规模会迅速成为系统瓶颈。

### 2.2 Criteo 数据集与加载器（`criteo_dataset.py`）

Criteo Display Advertising Challenge 数据集包含连续 **24 天** 的广告曝光与点击日志（正样本为点击 `1`，负样本为未点击 `0`），每条样本包含：

- **13 个整型稠密特征**（多为计数类特征，`DENSE_*`）；
- **26 个匿名哈希后的类别稀疏特征**（`SPARSE_*`）。

上游 `upstream/lecture_018/criteo_dataset.py` 从预处理好的 Parquet 文件直接构建 PyTorch `Dataset`：

```python
import torch
import pandas as pd
import click
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from loguru import logger


class CriteoParquetDataset(Dataset):
    def __init__(self, file_name: str):
        df = pd.read_parquet(file_name)
        self.total_rows = len(df)
        self.label_tensor = torch.from_numpy(df["labels"].values).to(torch.float32)
        dense_columns = [f for f in df.columns if f.startswith("DENSE")]
        sparse_columns = [f for f in df.columns if f.startswith("SPARSE")]
        self.dense_tensor = torch.from_numpy(df[dense_columns].values)
        self.sparse_tensor = torch.from_numpy(df[sparse_columns].values)

    def __len__(self):
        return self.total_rows

    def __getitem__(self, idx):
        return self.label_tensor[idx], self.dense_tensor[idx], \
        self.sparse_tensor[idx]


@click.command()
@click.option('--file_path', type=click.Path(exists=True),
              help='Path to the parquet file')
def process_file(file_path):
    """
    Process the file specified by --file_path.
    """
    logger.info("Reading the parquet file {}...".format(file_path))

    dataset = CriteoParquetDataset(file_path)
    data_loader = DataLoader(dataset, batch_size=32, shuffle=False)
    for labels, dense, sparse in data_loader:
        logger.info("Labels: {}".format(labels))
        logger.info("Dense: {}".format(dense))
        logger.info("Sparse: {}".format(sparse))

        logger.info("Labels size and dtype: {}, {}".format(labels.size(), labels.dtype))
        logger.info("Dense size and dtype: {}, {}".format(dense.size(), dense.dtype))
        logger.info("Sparse size and dtype: {}, {}".format(sparse.size(), sparse.dtype))
        break


if __name__ == "__main__":
    process_file()
```

### 2.3 完整 DLRM 模型实现（`model.py`）

以下为上游 `upstream/lecture_018/model.py` 的完整代码，涵盖 `MLP`、`DenseArch`、`SparseFeatureLayer`、`SparseArch`（内含 `index_hash` 与 `modulus_hash` 两代实现）、`DenseSparseInteractionLayer`、`PredictionLayer`、`DLRM` 及 `dry_run_with_data` 端到端验证与 ONNX 导出逻辑：

```python
import json
import time
from dataclasses import dataclass
from typing import Mapping, List, Dict, Union

import click
import torch
import torch._dynamo
from loguru import logger
from torch import nn, Tensor
from torch.utils.data import DataLoader

from criteo_dataset import CriteoParquetDataset

torch._dynamo.reset()


class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        super(MLP, self).__init__()
        fc_layers = []
        for i, hidden_size in enumerate(hidden_sizes):
            if i == 0:
                fc_layers.append(nn.Linear(input_size, hidden_size))
            else:
                fc_layers.append(nn.Linear(hidden_sizes[i - 1], hidden_size))
            fc_layers.append(nn.ReLU())
        fc_layers.append(nn.Linear(hidden_sizes[-1], output_size))
        self.fc_layers = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor):
        return self.fc_layers(x)


class DenseArch(nn.Module):
    def __init__(self,
                 dense_feature_count: int,
                 dense_hidden_layers_sizes: List[int],
                 output_size: int,
                 *args, **kwargs) -> None:
        super(DenseArch, self).__init__(*args, **kwargs)
        self.mlp = MLP(input_size=dense_feature_count,
                       hidden_sizes=dense_hidden_layers_sizes,
                       output_size=output_size)  # D X O

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Input : B X D # Output : B X O
        return self.mlp(inputs)


class SparseFeatureLayer(nn.Module):
    def __init__(self, cardinality: int, embedding_size: int):
        super(SparseFeatureLayer, self).__init__()
        self.embedding = nn.Embedding(cardinality, embedding_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Input : B X 1 # Output : B X E
        embeddings = self.embedding(inputs)
        return embeddings


class SparseArch(nn.Module):
    def __init__(self, metadata: Dict[str, Union[int, List[int], Dict[str, int]]],
                 embedding_sizes: Mapping[str, int],
                 device: str = "cpu",
                 *args, **kwargs) -> None:
        super(SparseArch, self).__init__(*args, **kwargs)
        self.num_sparse_features = len(metadata)
        self._modulus_hash_sizes = [m["cardinality"] for m in metadata.values()]
        self.sparse_layers = nn.ModuleList([
            SparseFeatureLayer(cardinality=self._modulus_hash_sizes[i],
                               embedding_size=embedding_sizes[feature_name]) for i, feature_name in
            enumerate(metadata.keys())
        ])

        # Create mapping for each sparse feature
        # Slide 1: use a regular python list
        # self.mapping = [torch.tensor(metadata[f"SPARSE_{i}"]["tokenizer_values"]) for i in
        #                 range(self.num_sparse_features)]
        # Slide 2: use tensor on device
        self.mapping = [torch.tensor(metadata[f"SPARSE_{i}"]["tokenizer_values"], device=device) for i in
                        range(self.num_sparse_features)]
        self.cardinality_tensor = torch.tensor(self._modulus_hash_sizes).to(device)

    @staticmethod
    def index_hash(tensor: torch.Tensor, tokenizer_values: Union[List[int], torch.Tensor]):
        # tensor = tensor.reshape(-1, 1)
        # tokenizers = torch.tensor(tokenizer_values).reshape(1, -1)
        tensor = tensor.view(-1, 1)
        tokenizers = tokenizer_values.view(1, -1)
        # if tensor.is_cuda:
        #     tokenizers = tokenizers.cuda()
        matches = tensor == tokenizers
        indices = torch.argmax(matches.to(torch.int64), dim=1)
        return indices

    @staticmethod
    def modulus_hash(tensor: torch.Tensor, cardinality: torch.Tensor):
        return (tensor + 1) % cardinality

    def _forward_index_hash(self, inputs: torch.Tensor) -> List[torch.Tensor]:
        output_values = []
        for i in range(self.num_sparse_features):
            indices = self.index_hash(inputs[:, i], self.mapping[i])
            sparse_out = self.sparse_layers[i](indices)
            output_values.append(sparse_out)
        return output_values

    def _forward_modulus_hash(self, inputs: torch.Tensor) -> List[torch.Tensor]:
        sparse_hashed = self.modulus_hash(inputs, self.cardinality_tensor)
        return [sparse_layer(sparse_hashed[:, i]) for i, sparse_layer in enumerate(self.sparse_layers)]

    def forward(self, inputs: torch.Tensor) -> List[torch.Tensor]:
        # slide 1:
        # return self._forward_index_hash(inputs)
        # # slide 2:
        return self._forward_modulus_hash(inputs)


class DenseSparseInteractionLayer(nn.Module):
    SUPPORTED_INTERACTION_TYPES = ["dot", "cat"]

    def __init__(self, interaction_type: str = "dot"):
        super(DenseSparseInteractionLayer, self).__init__()
        if interaction_type not in self.SUPPORTED_INTERACTION_TYPES:
            raise ValueError(f"Interaction type {interaction_type} not supported. "
                             f"Supported types are {self.SUPPORTED_INTERACTION_TYPES}")
        self.interaction_type = interaction_type

    def forward(self, dense_out: torch.Tensor,
                sparse_out: List[torch.Tensor]) -> Tensor:
        concat = torch.cat([dense_out] + sparse_out, dim=-1).unsqueeze(2)
        if self.interaction_type == "dot":
            out = torch.bmm(concat, torch.transpose(concat, 1, 2))
        else:
            out = concat
        flattened = torch.flatten(out, 1)
        return flattened


class PredictionLayer(nn.Module):
    def __init__(self,
                 dense_out_size: int,
                 sparse_out_sizes: List[int],
                 hidden_sizes: List[int], *wargs, **kwargs):
        super(PredictionLayer, self).__init__(*wargs, **kwargs)
        concat_size = sum(sparse_out_sizes) + dense_out_size
        self.mlp = MLP(input_size=concat_size * concat_size,
                       hidden_sizes=hidden_sizes, output_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        mlp_out = self.mlp(inputs)
        result = self.sigmoid(mlp_out)
        return result


@dataclass
class Parameters:
    dense_input_feature_size: int
    sparse_embedding_sizes: Mapping[str, int]
    dense_mlp: Dict[str, Union[List[int], int]]
    prediction_hidden_sizes: List[int]
    use_modulus_hash: bool = False


class DLRM(nn.Module):
    def __init__(self, metadata: Dict[str, Union[int, List[int]]],
                 parameters: Parameters,
                 device: str = "cpu"):
        super(DLRM, self).__init__()
        self.dense_layer = DenseArch(
            dense_feature_count=parameters.dense_input_feature_size,
            dense_hidden_layers_sizes=parameters.dense_mlp[
                "hidden_layer_sizes"],
            output_size=parameters.dense_mlp["output_size"])
        self.sparse_layer = SparseArch(
            metadata=metadata,
            embedding_sizes=parameters.sparse_embedding_sizes,
            device=device
        )
        self.interaction_layer = DenseSparseInteractionLayer()
        self.prediction_layer = PredictionLayer(
            dense_out_size=parameters.dense_mlp["output_size"],
            sparse_out_sizes=[parameters.sparse_embedding_sizes[f"SPARSE_{i}"] for i in
                              range(len(parameters.sparse_embedding_sizes))],
            hidden_sizes=parameters.prediction_hidden_sizes,
        )

    def forward(self, dense_features: torch.Tensor,
                sparse_features: torch.Tensor) -> float:
        dense_out = self.dense_layer(dense_features)
        sparse_out = self.sparse_layer(sparse_features)
        ds_out = self.interaction_layer(dense_out, sparse_out)
        return self.prediction_layer(ds_out).squeeze()


def read_metadata(metadata_path):
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    return metadata


@click.command()
@click.option('--file_path',
              type=click.Path(exists=True), help='Path to the parquet file', default="data/sample_criteo_data.parquet")
@click.option('--metadata_path',
              type=click.Path(exists=True), help='Path to the metadata file',
              default="data/sample_criteo_metadata.json")
def dry_run_with_data(file_path, metadata_path):
    """
    Process the file specified by --file_path and use metadata from --metadata_path.
    """
    logger.info("Reading the parquet file {}...".format(file_path))
    logger.info("Reading the metadata file {}...".format(metadata_path))

    dataset = CriteoParquetDataset(file_path)
    data_loader = DataLoader(dataset, batch_size=32, shuffle=False)
    labels, dense, sparse = next(iter(data_loader))
    logger.info("Labels size: {}".format(labels.size()))
    logger.info("Dense size: {}".format(dense.size()))
    logger.info("Sparse size: {}".format(sparse.size()))

    dense_mlp_out_size = 16
    num_dense_features = dense.size()[1]
    dense_arch = DenseArch(dense_feature_count=num_dense_features,
                           dense_hidden_layers_sizes=[32],
                           output_size=dense_mlp_out_size)
    # dense_arch_optim = torch.compile(dense_arch)
    dense_out = dense_arch(dense)
    logger.info("Dense out size: {}".format(dense_out.size()))

    metadata = read_metadata(metadata_path)
    embedding_size = 16
    embedding_sizes = {fn: embedding_size for fn in metadata.keys()}
    sparse_mlp_out_size = 16
    sparse_arch = SparseArch(metadata=metadata,
                             embedding_sizes=embedding_sizes)
    # compiled model hangs on running with inputs
    # sparse_arch_optim = torch.compile(sparse_arch)
    sparse_out = sparse_arch(sparse)
    for v in sparse_out:
        logger.info("Sparse out size: {}".format(v.size()))

    dense_sparse_interaction_layer = DenseSparseInteractionLayer()
    # dense_sparse_interaction_layer_optim = torch.compile(dense_sparse_interaction_layer)
    ds_out = dense_sparse_interaction_layer(dense_out, sparse_out)
    logger.info("Dense sparse interaction out size: {}".format(ds_out.size()))

    prediction_layer = PredictionLayer(dense_out_size=dense_mlp_out_size,
                                       sparse_out_sizes=[sparse_mlp_out_size] * len(metadata),
                                       hidden_sizes=[16])
    # prediction_layer_optim = torch.compile(prediction_layer)
    pred_out = prediction_layer(ds_out)
    logger.info("Prediction out size: {}".format(pred_out.size()))
    logger.info("Prediction out value: {}".format(pred_out))

    # TODO dry run the DLRM model
    parameters = Parameters(
        dense_input_feature_size=13,
        sparse_embedding_sizes={
            "SPARSE_{}".format(i): 16 for i in range(26)
        },
        dense_mlp={
            "hidden_layer_sizes": [16],
            "output_size": 16
        },
        prediction_hidden_sizes=[16],
        use_modulus_hash=True

    )
    import torch._dynamo
    torch._dynamo.reset()
    torch._dynamo.config.verbose = True
    dlrm = DLRM(metadata, parameters)
    _ = dlrm(dense, sparse)

    # dlrm_optim = torch.compile(dlrm, backend="aot_eager")
    dlrm_optim = torch.compile(dlrm, backend="inductor", fullgraph=True)
    # logger.info("Compiled DLRM model: {}".format(dlrm))
    start = time.time()
    prediction = dlrm_optim(dense, sparse)
    logger.info("DLRM prediction size: {}".format(prediction.size()))
    logger.info("[COMPILED] Time taken for prediction: {}".format(time.time() - start))

    torch.onnx.export(dlrm, (dense, sparse), './data/dlrm.onnx')


if __name__ == "__main__":
    dry_run_with_data()
```

在 `FusedKernels.ipynb` 中，主讲人首先以 `batch_size=2` 逐步执行 `DenseArch`、`SparseArch`、`DenseSparseInteractionLayer` 与 `PredictionLayer`，验证各层张量形状：

- `dense`：`(2, 13)` $\to$ `dense_out`：`(2, 16)`
- `sparse`：`(2, 26)` $\to$ `sparse_out`：含 26 个 `(2, 16)` 张量的列表
- `ds_out`：拼接长度为 $16 + 26 \times 16 = 432$，经 `bmm((2, 432, 1), (2, 1, 432))` 展平后为 `(2, 186624)`
- `pred_out`：`(2, 1)`（在 `DLRM.forward` 末尾经 `.squeeze()` 变为 `(2,)`）

同时导出 ONNX 并在 Netron 中查看完整计算图，直观呈现 26 路稀疏分支与稠密分支汇入交互层与顶层预测塔的拓扑结构：

![通过 ONNX 导出并在 Netron 中可视化的 DLRM 完整计算图，上方展示 26 路稀疏 Embedding 查找与稠密 MLP 分支，下方汇入 Concat、BMM 外积交互层及顶层预测 MLP](/assets/images/l018_data_model_graph.png)

### 2.4 训练脚本与超参数配置（`model_train.py`）

讲义使用两套 JSON 超参数配置进行对比实验：

| 配置项 | `model_hyperparameters_small.json`（小规模初始实验） | `model_hyperparameters_main.json`（对齐论文规模） |
| :--- | :--- | :--- |
| `dense_input_feature_size` | `13` | `13` |
| `sparse_embedding_sizes` | `SPARSE_0..25` 均为 `16` | `SPARSE_0..25` 均为 `16` |
| `dense_mlp.hidden_layer_sizes` | `[32]` | `[512, 256, 64]` |
| `dense_mlp.output_size` | `16` | `16` |
| `prediction_hidden_sizes` | `[32]` | `[512, 256]` |
| `batch_size` (train / valid) | `64` / `64` | `128` / `128` |
| `batches_per_epoch` / `num_epochs` | `10` / `1` | `10` / `1` |
| `learning_rate` / `device` | `0.1` / `"cuda"` | `0.1` / `"cuda"` |
| `use_modulus_hash` | `true` | `true` |

完整训练与 PyTorch Profiler 采集脚本 `upstream/lecture_018/model_train.py` 如下：

```python
import time
import uuid
from functools import partial

import torch
from torch import nn
from torch.utils.data import DataLoader
from loguru import logger
import json

from tqdm import tqdm

from criteo_dataset import CriteoParquetDataset
from model import DLRM, read_metadata, Parameters as ModelParameters
from torch.profiler import profile
from torch.utils.tensorboard import SummaryWriter


def trace_handler(prof: profile, results_dir: str):
    logger.info("\n" + prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=-1))
    prof.export_chrome_trace(f"/{results_dir}/test_trace_" + str(uuid.uuid4()) + ".json")


import click

@click.command()
@click.option('--config', default="model_hyperparameters_small.json", help='Model parameters filename')
@click.option('--use_torch_compile', is_flag=True, default=False, help='Use torch.compile if set')
def main(config: str, use_torch_compile: bool):
    # # The flag below controls whether to allow TF32 on matmul. This flag defaults to False
    # # in PyTorch 1.12 and later.
    # torch.backends.cuda.matmul.allow_tf32 = True
    #
    # # The flag below controls whether to allow TF32 on cuDNN. This flag defaults to True.
    # torch.backends.cudnn.allow_tf32 = True

    # Load hyperparameters
    with open(config, 'r') as f:
        hyperparameters = json.load(f)

    modifier = config.replace(".", "").replace("/", "").replace("json", "")

    timing_context = {}

    logger.info("Hyperparameters: {}".format(hyperparameters))

    metadata = read_metadata(hyperparameters['metadata_path'])
    logger.info("Loaded metadata")

    train_dataset = CriteoParquetDataset(hyperparameters['data_path']['train'])
    valid_dataset = CriteoParquetDataset(hyperparameters['data_path']['validation'])

    logger.info("Loaded datasets")

    model_parameters = ModelParameters(
        dense_input_feature_size=hyperparameters['dense_input_feature_size'],
        sparse_embedding_sizes=hyperparameters['sparse_embedding_sizes'],
        dense_mlp=hyperparameters['dense_mlp'],
        prediction_hidden_sizes=hyperparameters['prediction_hidden_sizes'],
        use_modulus_hash=hyperparameters['use_modulus_hash'],
    )

    dlrm = DLRM(metadata=metadata,
                parameters=model_parameters,
                device=hyperparameters['device']).to(hyperparameters['device'])

    if use_torch_compile:
        model = torch.compile(dlrm, fullgraph=True, mode="max-autotune")
    else:
        model = dlrm
    optimizer = torch.optim.Adam(model.parameters(), lr=hyperparameters['learning_rate'])

    # Binary Cross Entropy loss
    criterion = nn.BCELoss()

    batch_size_train = hyperparameters['batch_size']['train']
    batch_size_valid = hyperparameters['batch_size']['validation']

    # DataLoader for your dataset
    train_loader = iter(DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True))
    valid_loader = iter(
        DataLoader(valid_dataset, batch_size=batch_size_valid, shuffle=False))

    _, dense, sparse = next(train_loader)
    compile_start_time = time.time()
    _ = model(dense.to(hyperparameters['device']), sparse.to(hyperparameters['device']))
    logger.info("Compile Time taken: {:.2f}s".format(time.time() - compile_start_time))

    # Number of epochs
    num_epochs = hyperparameters['num_epochs']
    torch.cuda.empty_cache()

    # Initialize the best validation loss to a high value
    best_valid_loss = float('inf')

    start_time_all = time.time()

    writer = SummaryWriter(log_dir=hyperparameters["tensorboard_dir"],
                           flush_secs=30,
                           filename_suffix=modifier)

    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(
            wait=1,
            warmup=1,
            active=3,
            repeat=1),
        # on_trace_ready=partial(trace_handler,
        #                        results_dir="./profiler_logs"),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(hyperparameters["tensorboard_dir"],
                                                                worker_name=modifier),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    )
    prof.start()

    # Training Loop
    for epoch in range(num_epochs):
        logger.info("Epoch: {}".format(epoch + 1))
        start = time.time()
        # Training Phase
        train_loss = 0
        correct_predictions = 0
        total_predictions = 0
        model.train()
        for batch_idx in tqdm(range(hyperparameters['batches_per_epoch']), ncols=80):
            labels, dense, sparse = next(train_loader)
            labels = labels.to(hyperparameters['device'])
            dense = dense.to(hyperparameters['device'])
            sparse = sparse.to(hyperparameters['device'])

            # Backward pass and optimization
            optimizer.zero_grad()
            outputs = model(dense, sparse)
            loss = criterion(outputs, labels)
            # logger.info("Zeroed gradients")
            loss.backward()
            # logger.info("Backward pass done")
            optimizer.step()
            # logger.info("Optimizer step done")

            # logger.info("--- Backward pass and optimization done")
            train_loss = train_loss + (
                    (loss.item() - train_loss) / (batch_idx + 1))
            # Convert outputs probabilities to predicted class (0 or 1)
            predicted = torch.sigmoid(outputs).data > 0.5
            # Update total and correct predictions
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            index = (epoch * hyperparameters['batches_per_epoch'] + batch_idx) * batch_size_train
            writer.add_scalar("Loss/train", train_loss, index)
            writer.add_scalar("Accuracy/train", correct_predictions / total_predictions,
                              index)
            for name, t in timing_context.items():
                writer.add_scalar(f"TrainingTime/{name}", t, index)
            prof.step()

        logger.info("Train Time taken: {:.2f}s".format(time.time() - start))

        start = time.time()
        # Validation Phase
        model.eval()
        with torch.no_grad():
            total_predictions = 0
            correct_predictions = 0
            valid_loss = 0.0
            for batch_idx in tqdm(range(hyperparameters['batches_per_epoch']), ncols=80):
                labels, dense, sparse = next(valid_loader)
                # Move data to the appropriate device
                labels = labels.to(hyperparameters['device'])
                dense = dense.to(hyperparameters['device'])
                sparse = sparse.to(hyperparameters['device'])

                # Forward pass
                outputs = model(dense, sparse)
                loss = criterion(outputs, labels)
                valid_loss = valid_loss + (
                        (loss.item() - valid_loss) / (batch_idx + 1))

                # Convert outputs probabilities to predicted class (0 or 1)
                predicted = torch.sigmoid(outputs).data > 0.5
                # Update total and correct predictions
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
                valid_accuracy = correct_predictions / total_predictions
                index = (epoch * hyperparameters['batches_per_epoch'] + batch_idx) * batch_size_valid
                writer.add_scalar("Loss/valid",
                                  valid_loss,
                                  index)
                writer.add_scalar("Accuracy/valid",
                                  valid_accuracy,
                                  index)
                for name, t in timing_context.items():
                    writer.add_scalar(f"ValidationTime/{name}", t,
                                      index)
                prof.step()

        logger.info("Validation Time taken: {:.2f}s".format(time.time() - start))
        logger.info("----------------------------------------------")
        logger.info(f'Epoch [{epoch + 1}/{num_epochs}], '
                    f'Train Loss: {train_loss:.4f}, '
                    f'Valid Loss: {valid_loss:.4f}')
        logger.info("----------------------------------------------")

        # If the current validation loss is less than the best validation loss,
        # save the model and update the best validation loss
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), hyperparameters['model_path'])
            logger.info(f'Validation loss decreased. Saving model...')
    prof.stop()
    writer.flush()

    logger.info("Total Time taken: {:.2f}s".format(time.time() - start_time_all))


if __name__ == '__main__':
    main()
```

---

## 三、性能剖析实战：从朴素 `index_hash` 到向量化 `modulus_hash`

### 3.1 基线性能：朴素 `index_hash` 实现

在小规模模型（每个三角形模块为简单的 2 层 MLP）上运行基线训练命令：

```bash
python model_train.py --config ./model_hyperparameters_small.json
```

最初的 `SparseArch` 直接把元数据里的 `tokenizer_values` 以普通 Python 列表保存，每次 `forward` 都在循环内构造 CPU 张量并同步拷贝到 GPU：

```python
# mapping loaded as is from the metadata - so a python list
self.mapping = [metadata[f"SPARSE_{i}"]["tokenizer_values"] for i in range(self.num_sparse_features)]

# in forward
tokenizers = torch.tensor(tokenizer_values).reshape(1, -1)
if input_tensor.is_cuda:
    tokenizers = tokenizers.cuda()
```

打开 Chrome Trace 观察 3 个激活步（`active=3`）：总耗时 **220.758 ms**，其中 `DLRM_0.forward` 占 **132.222 ms**（均值 **44.074 ms/step**），而 `SparseArch_0` 独占 **130.003 ms**（均值 **43.334 ms/step**，超过前向总时间的 **98%**）。78 次 `index_hash` 调用（$26 \times 3$）耗时 **121.971 ms**，249 次 `aten::to` 耗时 **113.831 ms**；此外每步末尾还紧跟着一段显眼的 `aten::item` $\to$ `aten::_local_scalar_dense` $\to$ `cudaMemcpyAsync` 阻塞块。

![基线朴素 index_hash 的 PyTorch Profiler Chrome Trace：3 步总计 220.758 ms，SparseArch_0 耗时 130.003 ms，且每步末尾出现大块 aten::item / _local_scalar_dense 同步阻塞](/assets/images/l018_perf_screenshots_pytorch_profile_initial_index_hash.png)

使用 TensorBoard 启动高层算子分布视图：

```bash
tensorboard --logdir tb_logs --bind_all
```

在 Operator View 中可以看到：**Host Self Time** 被 `aten::copy_`（**59.1%**）与 `aten::_local_scalar_dense`（**34.4%**）完全占据，而真实的 GPU 计算算子几乎看不到踪影。

![TensorBoard 初始算子分布图（未开启 CUDA_LAUNCH_BLOCKING）：Host Self Time 中 aten::copy_ 占 59.1%、aten::_local_scalar_dense 占 34.4%](/assets/images/l018_perf_screenshots_summary_initial_index_hash.png)

### 3.2 排查 `Tensor.item()` 假性高耗时与 `CUDA_LAUNCH_BLOCKING=1`

为什么 `loss.item()`（底层调用 `aten::_local_scalar_dense`）会占用超过三分之一的 Host 时间？（讲义引用了两篇经典 PyTorch 讨论帖：`tensor-item-takes-a-lot-of-running-time/16683` 与 `calling-loss-item-is-very-slow/99774`）。

核心原因是 **CUDA 内核发射默认异步**：CPU 飞快地把前向和反向的所有内核推入 CUDA Stream 队列，直到遇到 `loss.item()` 需要把 GPU 上的标量值拷回 CPU 时，CPU 线程被迫阻塞等待队列中所有已发射的 GPU 内核全部执行完毕，导致前面所有算子的真实执行时间都被“记账”到了 `_local_scalar_dense` 头上。

为了定位真正耗时的算子，主讲人开启同步发射环境变量重新剖析：

```bash
CUDA_LAUNCH_BLOCKING=1 python model_train.py --config ./model_hyperparameters_small.json
```

重新查看 TensorBoard Operator View：`_local_scalar_dense` 彻底退出前十，真正的耗时大户浮出水面——`aten::copy_`（**33.3%**）、`aten::eq`（**16.2%**）、`aten::argmax`（**15.4%**），紧随其后的是 Adam 优化器的一系列 `aten::_foreach_*` 算子。

![开启 CUDA_LAUNCH_BLOCKING=1 后的 TensorBoard 算子分布图：_local_scalar_dense 消失，真实瓶颈 aten::copy_（33.3%）、aten::eq（16.2%）与 aten::argmax（15.4%）显露](/assets/images/l018_perf_screenshots_summary_initial_cuda_launch_blocking.png)

放大该 Trace（`model_hyperparameters_initial.1714869603606159866.pt.trace.json`）中的 `_forward_index_hash` 区域，可以清晰看到每个 `index_hash` 调用内部都反复触发 `aten::to` / `cudaMemcpyAsync`（从主机拷贝映射表到设备），随后执行 `aten::eq` 和 `aten::argmax`：

![初始 index_hash 实现的局部放大 Chrome Trace：每次调用均包含 aten::to 触发的 cudaMemcpyAsync 拷贝及随后的 eq / argmax 开销](/assets/images/l018_perf_screenshots_index_hash_profile_1.png)

### 3.3 优化一：预置设备端张量并用 `.view()` 替代 `.reshape()`

将 `tokenizer_values` 在构造函数中直接创建为目标设备（GPU）上的张量，并在前向中使用零拷贝的 `.view()` 替代可能触发拷贝的 `.reshape()`：

```python
# in ctor - Put metadata needed for model directly on the gpu
self.mapping = [torch.tensor(metadata[f"SPARSE_{i}"]["tokenizer_values"], device=device) for i in
                range(self.num_sparse_features)]

# in forward - dont use reshape if you can avoid
tokenizers = tokenizer_values.view(1, -1)
```

重新抓取 Trace（`model_hyperparameters_initial.1714870277384855181.pt.trace.json`）：`aten::to` / `cudaMemcpyAsync` 从 `index_hash` 中完全消失，但 `index_hash` 依然占据整个前向的绝大多数时间——因为将形状 `(B, 1)` 与 `(1, cardinality)` 做广播相等比较 `tensor == tokenizers`，再做 `argmax`，对百万级基数（如 `SPARSE_0` 基数达 1,234,907）的稀疏特征会实例化巨大的布尔与整型矩阵。

![将 mapping 预置到 GPU 并改用 view() 后的 Chrome Trace：Host-to-Device 拷贝已消除，但广播比较 eq 与 argmax 仍主导前向耗时](/assets/images/l018_perf_screenshots_improve_index_hash.png)

### 3.4 优化二：改用取模哈希（`modulus_hash`）与批量向量化

既然查表匹配过于昂贵，主讲人决定简化哈希函数，直接基于特征基数（Cardinality）计算取模哈希（若类别分布不均匀可能存在碰撞，但作为性能基线足够合理）：

```python
def modulus_hash(tensor: torch.Tensor, cardinality: torch.Tensor):
    return (tensor + 1) % cardinality
```

首先如果仍在 Python 循环中对 26 个稀疏特征逐列做取模哈希（`_forward_bad_modulus_hash`），Chrome Trace 中会呈现 26 组密集串行的小内核启动间隙：

![逐列循环执行的朴素取模哈希（_forward_bad_modulus_hash）Chrome Trace：26 个稀疏特征产生大量串行内核启动开销](/assets/images/l018_perf_screenshots_naive_modulus_hash.png)

进一步将所有 26 列的基数打包为单个张量 `self.cardinality_tensor`，在前向中一次性完成广播取模 `sparse_hashed = (inputs + 1) % self.cardinality_tensor`，再送入各嵌入层（`_forward_modulus_hash`）。从下方 Trace 的 Slices 统计表可以看到：

- `DLRM_0` 单步前向时间从初始的 **44.074 ms** 暴降至 **3.486 ms**（加速约 **12.6×**）；
- `SparseArch_0` 单步耗时从 **43.334 ms** 降至 **2.093 ms**（加速约 **20.7×**）。

![向量化优化后的取模哈希（_forward_modulus_hash）Chrome Trace 与 Slices 耗时表：DLRM_0 前向降至 3.486 ms，SparseArch_0 降至 2.093 ms](/assets/images/l018_perf_screenshots_optimized_modulus_hash.png)

---

## 四、`torch.compile` 编译 DLRM 与 Triton 代码生成剖析

### 4.1 启用 `torch.compile` 与诊断日志

在 `model_train.py` 中通过 `--use_torch_compile` 启用 `torch.compile(dlrm, fullgraph=True, mode="max-autotune")`，并使用环境变量查看编译重编译、图断（Graph Breaks）与守卫（Guards）详情：

```bash
TORCH_COMPILE_DEBUG_DIR=/home/ksharma/logs \
TORCH_LOGS=recompiles,+dynamo,inductor,guards,graph_breaks \
python model.py

CUDA_LAUNCH_BLOCKING=1 python model_train.py
```

启用 `torch.compile` 后立刻带来两大系统收益：

1. **GPU 利用率上升**（内核融合 + CUDA Graph Trees 消除 Python 调度间隙）；
2. **峰值显存占用下降**（融合消除了大量中间激活张量的物化与缓冲区复用）。

对比 TensorBoard Memory Profile 截图：编译前峰值已分配显存为 **1835.7 MB**（3 个迭代耗时约 108 ms），且内存曲线剧烈震荡；编译后峰值已分配显存降至 **1426.8 MB**（节省约 **408.9 MB / 22.3%**），3 个迭代缩短至约 92 ms，且内存曲线呈现规整的方波形态。

![开启 torch.compile 前的显存剖析曲线：Peak Memory Usage 为 1835.7 MB，迭代期间存在频繁的中间张量分配与释放抖动](/assets/images/l018_perf_screenshots_pre_torch_compile_initial.png)

![开启 torch.compile 后的显存剖析曲线：Peak Memory Usage 降至 1426.8 MB（下降 22.3%），且 3 个迭代总时长由 ~108 ms 缩短至 ~92 ms](/assets/images/l018_perf_screenshots_post_torch_compile_initial.png)

查看编译后的 Chrome Trace，可以看到整个前向调用栈被收纳进 `Torch-Compiled Region` $\to$ `torch/_dynamo/eval_frame.py` $\to$ `aot_autograd.py` $\to$ `torch/_inductor/codecache.py` $\to$ `cudagraph_trees.py: deferred_cudagraphify` $\to$ `cudaGraphLaunch`：

![启用 torch.compile 后的 PyTorch Profiler Chrome Trace：完整展示 TorchDynamo、AOTAutograd、TorchInductor 与 CUDA Graph Trees 的运行时调度栈](/assets/images/l018_perf_screenshots_pytorch_profile_torch_compile.png)

放大到底层 CUDA Stream（`stream 7`）视图，能够直接观察到由 TorchInductor 自动编译并调度的定制化 Triton 融合内核（如 `triton__0d1d2de`、`triton__0d1d2d3de`）：

![CUDA Stream 7 上调度的 TorchInductor 自动生成 Triton 内核（triton__0d1d2de 与 triton__0d1d2d3de）的 Chrome Trace 局部放大图](/assets/images/l018_perf_screenshots_torch_compile_triton_kernels.png)

### 4.2 扩展至标准 DLRM 复杂度（`model_hyperparameters_main.json`）

参照 Meta 官方 DLRM 博客的 Kaggle 基准命令：

```shell
python dlrm_s_pytorch.py \
  --arch-sparse-feature-size=16 \
  --arch-mlp-bot="13-512-256-64-16" \
  --arch-mlp-top="512-256-1" \
  --data-generation=dataset --data-set=kaggle \
  --processed-data-file=./input/kaggle_processed.npz \
  --loss-function=bce --round-targets=True \
  --learning-rate=0.1 --mini-batch-size=128 \
  --print-freq=1024 --print-time
```

切换至 `model_hyperparameters_main.json`（`dense_mlp=[512, 256, 64] -> 16`，`prediction_hidden_sizes=[512, 256] -> 1`，`batch_size=128`）后：

- **Eager 模式下**：瓶颈发生显著转移——`SparseArch_0` 不再是最大头，取而代之的是 **`PredictionLayer_0`**（内部的 `MLP_1` 独占 **6.555 ms**），其中第一层全连接 `Linear_4`（输入维度 $432^2 = 186,624$，输出维度 $512$，单层参数矩阵高达 $186,624 \times 512 \approx 95.5\text{M}$ FP32 参数、约 **382 MB**）通过 `aten::addmm` 主导了几乎整个前向时间。

![完整规模 DLRM 的 Eager 模式 Chrome Trace：瓶颈从 SparseArch_0 转移至 PredictionLayer_0（MLP_1 耗时 6.555 ms），由第一层 Linear_4 的 aten::addmm 主导](/assets/images/l018_perf_screenshots_full_model_eager_view.png)

- **`torch.compile` 模式下**：整个模型（包含 Bottom MLP、26 路融合 Embedding+Concat、BMM 交互层与 Top MLP）统一由 Inductor 编译为 CUDA Graph Tree，以单次 `cudaGraphLaunch` 驱动整张图的高效执行。

![完整规模 DLRM 的 torch.compile 模式 Chrome Trace：整张前向图由 TorchInductor 与 CUDA Graph Trees 编译重放](/assets/images/l018_perf_screenshots_full_model_torch_compiled.png)

### 4.3 导出并逐行审阅 Inductor 生成的 Triton 代码

使用 `TORCH_LOGS=output_code` 即可打印并定位 TorchInductor 生成的完整 Python/Triton 产物路径（日志中会出现 `torch._inductor.graph.__output_code: [INFO] Output code written to: ...`）：

```bash
TORCH_LOGS=output_code CUDA_LAUNCH_BLOCKING=1 \
python model_train.py --config ./model_hyperparameters_main.json --use_torch_compile
```

上游目录 `output_triton_code/cckis7cug7ngijticnexckn3x3ccj6iowkr2tfbm4icqvkk24uud.py`（全长 1654 行）完整保存了主讲人运行完整 DLRM 得到的生成代码。其中包含四大类融合内核与关键的 `reinterpret_tensor` 内存别名技巧（参考 PyTorch 源码 `torch/csrc/inductor/inductor_ops.cpp#L54`）：

1. **`fused_relu`（`triton_poi_fused_relu_0/1/2`）**：将 `nn.Linear` 拆分为 `extern_kernels.mm`（无偏置 GEMM）+ 原地（in-place）融合 `bias add + ReLU` 内核，且相同尺寸的层（如 Bottom MLP 与 Top MLP 中同为 `128x512` 和 `128x256` 的层）**复用了同一个 Triton 内核**；
2. **`fused_cat`（`triton_poi_fused_cat_3`）**：将稠密塔输出 `(128, 16)` 按步长 `432` 直接写入预分配的大缓冲区 `buf34`（形状 `(128, 432)`）的前 16 列；
3. **`fused_embedding`（`triton_poi_fused_embedding_4..29`）**：把取模哈希 `(tensor + 1) % cardinality`、Python 负数取模修正、越界检查 `tl.device_assert`、Embedding 查表以及最终 `torch.cat` 的跨步写回（`out_ptr0 + (x0 + 432*x1)`）**全部融合进单个内核**，完全消除了中间 `sparse_hashed` 张量与独立 `cat` 拷贝！
4. **`fused_sigmoid_squeeze`（`triton_poi_fused_sigmoid_squeeze_30`）**：原地融合最后一层偏置加、Sigmoid 与 Squeeze。

以下摘录该生成文件中最具代表性的内核定义与主调度函数 `call(args)` 的关键片段：

```python
# 1. 融合 Bias Add + ReLU 内核（原地复写 in_out_ptr0）
# Source Nodes: [l__self___dense_layer_mlp_fc_layers_1], Original ATen: [aten.relu]
@triton.jit
def triton_(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 512
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = triton_helpers.maximum(0, tmp2)
    tl.store(in_out_ptr0 + (x2), tmp3, None)

# 2. 融合 Modulus Hash + Embedding Lookup + Strided Cat Write 内核（以特征 0 为例，基数 1234907）
# Source Nodes: [embeddings], Original ATen: [aten.embedding]
@triton.jit
def triton_(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = (xindex // 16)
    x0 = xindex % 16
    tmp0 = tl.load(in_ptr0 + (26*x1), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (0))
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 + tmp1
    tmp5 = tmp2 % tmp4
    tmp6 = tmp5 + tmp4
    tmp7 = tl.where(((tmp5 != 0) & ((tmp5 < 0) != (tmp4 < 0))), tmp6, tmp5)
    tmp8 = tmp7 + 1234907
    tmp9 = tmp7 < 0
    tmp10 = tl.where(tmp9, tmp8, tmp7)
    tl.device_assert((0 <= tmp10) & (tmp10 < 1234907), "index out of bounds: 0 <= tmp10 < 1234907")
    tmp11 = tl.load(in_ptr2 + (x0 + (16*tmp10)), None)
    tl.store(out_ptr0 + (x0 + (432*x1)), tmp11, None)

# 3. 融合 Bias Add + Sigmoid + Squeeze 内核
# Source Nodes: [result], Original ATen: [aten.sigmoid, aten.squeeze]
@triton.jit
def triton_(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp3 = tmp0 + tmp2
    tmp4 = tl.sigmoid(tmp3)
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
```

在生成文件的 `call(args)` 中，Inductor 通过 `reinterpret_tensor` 对同一块连续显存 `buf34`（`(128, 432)`）切分出 27 个别名视图（偏移分别为 `0, 16, 32, ..., 416`，步长为 `(432, 1)`），并复用了先前已释放的 `buf1`（`(128, 512)`）与 `buf3`（`(128, 256)`）供顶层预测 MLP 使用：

```python
# 零拷贝内存规划与别名切片（摘自 output_triton_code/...py L1430-L1599）
buf34 = empty((128, 432), device='cuda', dtype=torch.float32)
buf7 = reinterpret_tensor(buf34, (128, 16), (432, 1), 0)   # alias for dense_out
triton_poi_fused_cat_3.run(buf6, buf7, 2048, grid=grid(2048), stream=stream0)
buf8 = reinterpret_tensor(buf34, (128, 16), (432, 1), 16)  # alias for SPARSE_0
triton_poi_fused_embedding_4.run(arg42_1, arg40_1, arg8_1, buf8, 2048, grid=grid(2048), stream=stream0)
# ... buf9..buf33 依次写入偏移 32..416 ...
buf35 = empty((128, 432, 432), device='cuda', dtype=torch.float32)
extern_kernels.bmm(
    reinterpret_tensor(buf34, (128, 432, 1), (432, 1, 1), 0),
    reinterpret_tensor(buf34, (128, 1, 432), (432, 1, 1), 0),
    out=buf35
)
del buf34
buf36 = buf1; del buf1  # 复用 Bottom MLP 第一层的 (128, 512) 缓冲区！
extern_kernels.mm(
    reinterpret_tensor(buf35, (128, 186624), (186624, 1), 0),
    reinterpret_tensor(arg34_1, (186624, 512), (1, 186624), 0),
    out=buf36
)
del arg34_1; del buf35
buf37 = buf36; del buf36  # 原地复用
triton_poi_fused_relu_0.run(buf37, arg35_1, 65536, grid=grid(65536), stream=stream0)
```

---

## 五、手写融合内核：从 Triton 迁移到原生 CUDA

主讲人的核心观点是：**`torch.compile` 是你学习编写 Triton（乃至 CUDA）内核的最佳伴侣**。通过直接读懂 Inductor 生成的 `triton_poi_fused_relu_0`，即可快速写出并测试自己的独立融合内核。

### 5.1 手写独立 Triton 融合内核（`kernels/triton_pointwise_add_relu_fused.py`）

将 Inductor 生成的 `triton_poi_fused_relu_0` 加上详细注释并独立封装测试（`X` 为 `128 × 512` 的 `dense @ weights` 中间结果，`Y` 为长度为 `512` 的一维偏置张量）：

```python
import triton
import torch
import triton.language as tl
from torch._inductor import triton_helpers
from torch._inductor.triton_heuristics import grid

@triton.jit
def pointwise_add_relu_fusion_512(in_out_ptr0, in_ptr0, XBLOCK : tl.constexpr):
    # Number of elements in in_out_ptr0 (B X N)
    xnumel = 65536
    # This program will process inputs that are offset from the initial data.
    # For instance, if you had a strided tensor of 65536 i.e. 128 X 512 and XBLOCK = 512
    # the programs will each access the elements [0:512, 512:1024, ...].
    xoffset = tl.program_id(0) * XBLOCK
    # block threads
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    # masks to guard against overflow
    xmask = xindex < xnumel
    # dense @ weights
    x2 = xindex
    # bias i.e. 1D tensor with only N elements
    x0 = xindex % 512
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    # bias + dense @ weights
    tmp2 = tmp0 + tmp1
    # relu: can also use tl.maximum
    tmp3 = triton_helpers.maximum(0, tmp2)
    tl.store(in_out_ptr0 + (x2), tmp3, None)


if __name__ == '__main__':
    torch.cuda.set_device(0)  # no-op to ensure context
    X = torch.ones(size=(128, 512), device='cuda')
    print(X[:3, :3])
    Y = torch.ones(size=(512,), device='cuda')
    print(Y[:3])
    eager_result = torch.maximum(X + Y, torch.tensor(0., device='cuda'))
    print(eager_result[:3, :3])
    pointwise_add_relu_fusion_512[grid(65536)](X, Y, 512)
    print(X)
    torch.testing.assert_close(X, eager_result, rtol=1e-4, atol=1e-4)
```

### 5.2 从 Triton 到原生 CUDA C++（辅助生成与工程化构建）

主讲人演示了将带清晰维度与掩码注释的 Triton 内核直接交给 ChatGPT 翻译为 CUDA 内核的流程：

![向 ChatGPT 输入提示词，要求根据带有维度与掩码注释的 Triton 内核生成对应的原生 CUDA 内核](/assets/images/l018_data_chatgpt_input.png)

ChatGPT 原样生成的 CUDA 内核代码如下：

```cpp
#include <cuda_fp16.h>

__global__ void pointwise_add_relu_fusion_512(float* in_out_ptr0, const float* in_ptr0, const int XBLOCK) {
    const int xnumel = 65536;
    const int N = 512; // Value of N from the Triton kernel
    const int tid = threadIdx.x;
    const int xoffset = blockIdx.x * XBLOCK;
    const int xindex = xoffset + tid;
    const bool xmask = xindex < xnumel;
    
    if (xmask) {
        int x2 = xindex;
        int x0 = xindex % N;
        
        float tmp0 = in_out_ptr0[x2];
        float tmp1 = in_ptr0[x0];
        float tmp2 = tmp0 + tmp1;
        float tmp3 = max(0.0f, tmp2); // ReLU operation
        
        in_out_ptr0[x2] = tmp3;
    }
}
```

接着，将其泛化为支持任意 `xnumel` 与 `XBLOCK` 的 LibTorch 扩展，并提供两种运行路径。

#### 路径 A：使用 CMake + LibTorch 独立编译运行

上游 `kernels/src/pointwise_add_relu_fused.cuh`：

```cpp
#include <torch/types.h>

torch::Tensor add_relu_fusion(torch::Tensor in_out, const torch::Tensor& in);
```

上游 `kernels/src/pointwise_add_relu_fused.cu`：

```cpp
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include "pointwise_add_relu_fused.cuh"


__global__ void add_relu_fusion_kernel(float* in_out_ptr0, const float* in_ptr0, const int xnumel ,const int XBLOCK) {
    const int tid = threadIdx.x;
    const int xoffset = blockIdx.x * XBLOCK;
    const int xindex = xoffset + tid;
    const bool xmask = xindex < xnumel;

    if (xmask) {
        int x2 = xindex;
        int x0 = xindex % XBLOCK;
        float tmp0 = in_out_ptr0[x2];
        float tmp1 = in_ptr0[x0];
        float tmp2 = tmp0 + tmp1;
        float tmp3 = max(0.0f, tmp2); // ReLU operation

        in_out_ptr0[x2] = tmp3;
    }
}

torch::Tensor add_relu_fusion(torch::Tensor in_out, const torch::Tensor& in) {
    auto sizes = in_out.sizes();
    auto XBLOCK = sizes[1];
    auto numel = in_out.numel();
    dim3 threadsPerBlock(XBLOCK);
    dim3 numBlocks((numel + XBLOCK - 1) / XBLOCK);
    add_relu_fusion_kernel<<<numBlocks, threadsPerBlock>>>(in_out.data_ptr<float>(), in.data_ptr<float>(), numel, XBLOCK);
    cudaDeviceSynchronize();
    return std::move(in_out);
}
```

上游 `kernels/src/dlrm_kernels_main.cc`：

```cpp
#include <iostream>
#include "pointwise_add_relu_fused.cuh"
#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>


int main()
{
    torch::manual_seed(0);
    std::vector<int64_t> sizes = {8, 10};
    auto x = torch::randn(sizes, torch::kCUDA);
    auto bias = torch::randn(sizes[1], torch::kCUDA);
    std::cout << "Tensor x:\n" << x << '\n';
    std::cout << "Tensor y:\n" << bias << '\n';
    auto expected_result = torch::clamp_min(x + bias, 0.0);
    std::cout << "Expected:\n" << expected_result << '\n';
    auto result = add_relu_fusion(x, bias);
    std::cout << "Result:\n" << result << '\n';
    std::cout << "All Match: " << (torch::allclose(expected_result, result) ? "true" : "false") << '\n';
    return 0;
}
```

上游 `kernels/CMakeLists.txt`（支持自动下载 LibTorch 2.2.1+cu121 或检测当前 Conda 环境）：

```cmake
cmake_minimum_required(VERSION 3.20)
cmake_policy(SET CMP0146 NEW)  # Suppress the FindCUDA policy warning

project(dlrm_fused_kernels LANGUAGES CXX CUDA)  # Include CUDA in the project

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

file(GLOB cpu_source_files "${CMAKE_SOURCE_DIR}/src/*.cc")
file(GLOB gpu_source_files "${CMAKE_SOURCE_DIR}/src/*.cu")
file(GLOB header_files "${CMAKE_SOURCE_DIR}/src/*.cuh")

# Set the URL for the PyTorch library
set(LIBTORCH_URL "https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.2.1%2Bcu121.zip")

# Set the download directory and target directory for libtorch
set(LIBTORCH_ZIP "${CMAKE_SOURCE_DIR}/third-party/libtorch.zip")
set(LIBTORCH_DIR "${CMAKE_SOURCE_DIR}/third-party/libtorch")

# Download the PyTorch library if not already downloaded
if(NOT EXISTS ${LIBTORCH_ZIP})
    file(DOWNLOAD ${LIBTORCH_URL} ${LIBTORCH_ZIP} SHOW_PROGRESS)
endif()

# Unzip the library if not already unzipped
if(NOT EXISTS ${LIBTORCH_DIR})
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xvf ${LIBTORCH_ZIP} --strip-components=1 -C ${LIBTORCH_DIR})
endif()

# Add the extracted libtorch to the CMake prefix path
list(APPEND CMAKE_PREFIX_PATH ${LIBTORCH_DIR})

# Try to automatically detect an active Conda environment
if(DEFINED ENV{CONDA_PREFIX})
    message(STATUS "Detected active Conda environment: $ENV{CONDA_PREFIX}")
    list(APPEND CMAKE_PREFIX_PATH $ENV{CONDA_PREFIX})
else()
    message(WARNING "No active Conda environment detected. Please set CONDA_PREFIX_PATH manually.")
endif()

find_package(Torch REQUIRED)

# Set compilation flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(dlrm_kernels_test "${CMAKE_SOURCE_DIR}/src/dlrm_kernels_main.cc" ${gpu_source_files})
target_link_libraries(dlrm_kernels_test "${TORCH_LIBRARIES}")

add_executable(fused_kernels_lora_test "${CMAKE_SOURCE_DIR}/src/fused_kernels_lora_main.cc" ${gpu_source_files})
target_link_libraries(fused_kernels_lora_test "${TORCH_LIBRARIES}")
```

构建与运行命令：

```bash
mkdir -p kernels/cmake-build-debug && cd kernels/cmake-build-debug && cmake .. -G Ninja && ninja
./kernels/cmake-build-debug/dlrm_kernels_test
```

#### 路径 B：直接在 Python 中通过 `torch.utils.cpp_extension.load_inline` 即时编译

```python
import torch
from torch.utils.cpp_extension import load_inline

cuda_code_file = "./kernels/src/pointwise_add_relu_fused.cu"
header_code_file = "./kernels/src/pointwise_add_relu_fused.cuh"

with open(cuda_code_file) as f:
    cuda_code = "".join([line for line in f.readlines() if not line.startswith("#include")])

with open(header_code_file) as f:
    header_code = "".join([line for line in f.readlines() if not line.startswith("#include")])

cuda_extension = load_inline(
    name='kernel_extension',
    cpp_sources=header_code,
    cuda_sources=cuda_code,
    functions=["add_relu_fusion"],
    with_cuda=True,
    verbose=True,
    extra_cuda_cflags=["-O2"],
    build_directory='./build',
)

torch.cuda.set_device(0)
X = torch.ones(size=(128, 512), device='cuda')
Y = torch.ones(size=(512,), device='cuda')
eager_result = torch.maximum(X + Y, torch.tensor(0., device='cuda'))
cuda_extension.add_relu_fusion(X, Y)
torch.testing.assert_close(X, eager_result, rtol=1e-4, atol=1e-4)
```

---

## 六、实战案例：LoRA + Simple MLP 融合内核开发

### 6.1 LoRA 原理与模型定义（`lora_on_simple_mlp.py`）

**LoRA（Low-Rank Adaptation）** 通过在冻结的预训练权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 旁并联低秩分解支路 $\Delta W = A B$（其中 $A \in \mathbb{R}^{d_{\text{in}} \times r}$ 高斯初始化，$B \in \mathbb{R}^{r \times d_{\text{out}}}$ 零初始化，$r \ll \min(d_{\text{in}}, d_{\text{out}})$），以极少量可训练参数实现高效微调：

$$h = Wx + \alpha \cdot (x A B) + b$$

![LoRA 低秩自适应结构示意图（引自 Hu et al., 2021）：左侧冻结预训练权重矩阵 W，右侧并联降维矩阵 A（高斯初始化）与升维矩阵 B（零初始化），两路输出逐元素相加](/assets/images/l018_data_lora.png)

上游 `upstream/lecture_018/lora_on_simple_mlp.py` 构建了一个两层 MLP（`16 -> 8 -> ReLU -> 4 -> Sigmoid`），并将每一层 `nn.Linear` 替换为冻结主权重并挂载 `rank=5, alpha=0.5` 的 `LinearWithLoRA` 模块，随后用 `torch.compile(model, fullgraph=True, mode="max-autotune")` 编译：

```python
from functools import partial

import torch
import torch.nn as nn
from loguru import logger
from torch.nn.utils import parametrize


class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float, device: str):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = torch.nn.Parameter(torch.randn(in_dim, rank) * std_dev).to(device)
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim)).to(device)
        self.alpha = alpha

    def forward(self, x):
        return self.alpha * (x @ self.A @ self.B)


class MLP(nn.Module):
    def __init__(self, input_size):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, input_size // 2),
            nn.ReLU(),
            nn.Linear(input_size // 2, input_size // 4),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.layers(x)


class LinearWithLoRA(torch.nn.Module):
    def __init__(self, linear, rank, alpha, device):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha, device=device
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)

device = "cuda" if torch.cuda.is_available() else "cpu"
assign_lora = partial(LinearWithLoRA, rank=5, alpha=0.5, device=device)

if __name__ == "__main__":
    model = MLP(16).to(device)
    logger.info(model.layers[0])
    for num_layers in range(len(model.layers)):
        if isinstance(model.layers[num_layers], nn.Linear):
            model.layers[num_layers] = assign_lora(model.layers[num_layers])
            model.layers[num_layers].linear.requires_grad = False
    logger.info(model.layers[0])
    logger.info(model)

    logger.info(model(torch.randn(7, 16).to(device)))
    torch.compile(model, fullgraph=True, mode="max-autotune")(torch.randn(7, 16).to(device))
```

### 6.2 `torch.compile` 生成的 GPU Triton 与 CPU C++ SIMD 代码

运行以下命令捕获编译产物：

```bash
TORCH_LOGS=output_code CUDA_LAUNCH_BLOCKING=1 python lora_on_simple_mlp.py
```

#### GPU 生成代码（`torch_compile_generated_triton.py`）

TorchInductor 自动把每层的 **偏置加法 + LoRA 缩放乘法（`0.5 * xa2`）+ 主支路与 LoRA 支路求和 + 激活函数（ReLU / Sigmoid）** 全部融合成单个 Triton 内核（`triton_poi_fused_add_mul_relu_0` 与 `triton_poi_fused_add_mul_sigmoid_1`），并采用原地复用（`buf3 = buf0; del buf0` 与 `buf7 = buf4; del buf4`）：

```python
# Source Nodes: [add, l__self___layers_1, x], Original ATen: [aten.add, aten.mul, aten.relu]
triton_poi_fused_add_mul_relu_0 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from torch._inductor.ir import ReductionHint
from torch._inductor.ir import TileHint
from torch._inductor.triton_heuristics import AutotuneHint, pointwise
from torch._inductor.utils import instance_descriptor
from torch._inductor import triton_helpers

@pointwise(
    size_hints=[64], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32'}, 'device': 0, 'device_type': 'cuda', 'constants': {}, 'configs': [instance_descriptor(divisible_by_16=(0, 1, 2), equal_to_1=(), ids_of_folded_args=(), divisible_by_8=(3,))]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_relu_0', 'mutated_arg_names': ['in_out_ptr0']},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 56
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 8
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = 0.5
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp7 = triton_helpers.maximum(0, tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''')

# Source Nodes: [add_1, l__self___layers_3, x_1], Original ATen: [aten.add, aten.mul, aten.sigmoid]
triton_poi_fused_add_mul_sigmoid_1 = async_compile.triton('triton_', '''
import triton
import triton.language as tl
from torch._inductor.ir import ReductionHint
from torch._inductor.ir import TileHint
from torch._inductor.triton_heuristics import AutotuneHint, pointwise
from torch._inductor.utils import instance_descriptor
from torch._inductor import triton_helpers

@pointwise(
    size_hints=[32], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32'}, 'device': 0, 'device_type': 'cuda', 'constants': {}, 'configs': [instance_descriptor(divisible_by_16=(0, 1, 2), equal_to_1=(), ids_of_folded_args=(), divisible_by_8=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_1', 'mutated_arg_names': ['in_out_ptr0']},
    min_elem_per_thread=0
)
@triton.jit
def triton_(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 28
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 4
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = 0.5
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp7 = tl.sigmoid(tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''')

def call(args):
    primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9 = args
    args.clear()
    # primals_1:(8,16), primals_2:(8,), primals_3:(4,8), primals_4:(4,)
    # primals_5:(16,5), primals_6:(5,8), primals_7:(8,5), primals_8:(5,4), primals_9:(7,16)
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0) # no-op to ensure context
        buf0 = empty((7, 8), device='cuda', dtype=torch.float32)
        # X1 <- X @ W1 [7 X 8]
        extern_kernels.mm(primals_9, reinterpret_tensor(primals_1, (16, 8), (1, 16), 0), out=buf0)
        del primals_1
        buf1 = empty((7, 5), device='cuda', dtype=torch.float32)
        # xa1 <- X @ A1 [7 X 5]
        extern_kernels.mm(primals_9, primals_5, out=buf1)
        del primals_5
        buf2 = empty((7, 8), device='cuda', dtype=torch.float32)
        # xa2 <- xa1 @ B1 [7 X 8] <- 7 X 5 @ 5 X 8
        extern_kernels.mm(buf1, primals_6, out=buf2)
        buf3 = buf0; del buf0  # reuse
        stream0 = get_cuda_stream(0)
        # out1 = relu(X1 + b1 + 0.5 * xa2) [7 X 8]
        triton_poi_fused_add_mul_relu_0.run(buf3, primals_2, buf2, 56, grid=grid(56), stream=stream0)
        del buf2
        del primals_2
        buf4 = empty((7, 4), device='cuda', dtype=torch.float32)
        extern_kernels.mm(buf3, reinterpret_tensor(primals_3, (8, 4), (1, 8), 0), out=buf4)
        buf5 = empty((7, 5), device='cuda', dtype=torch.float32)
        extern_kernels.mm(buf3, primals_7, out=buf5)
        buf6 = empty((7, 4), device='cuda', dtype=torch.float32)
        extern_kernels.mm(buf5, primals_8, out=buf6)
        buf7 = buf4; del buf4  # reuse
        triton_poi_fused_add_mul_sigmoid_1.run(buf7, primals_4, buf6, 28, grid=grid(28), stream=stream0)
        del buf6
        del primals_4
        return (buf7, primals_9, buf3, buf7, reinterpret_tensor(buf5, (5, 7), (1, 5), 0),
                reinterpret_tensor(primals_8, (4, 5), (1, 4), 0), reinterpret_tensor(primals_7, (5, 8), (1, 5), 0),
                reinterpret_tensor(primals_3, (4, 8), (8, 1), 0), reinterpret_tensor(buf1, (5, 7), (1, 5), 0),
                reinterpret_tensor(primals_6, (8, 5), (1, 8), 0), )
```

#### CPU 生成代码（`torch_compile_generated_cpu.py`）

若在 CPU 后端编译，TorchInductor 则生成基于 `at::vec::Vectorized<float>`（AVX2 8-wide 向量化）与 `#pragma omp simd` 尾部循环的 C++ 融合内核（且 CPU 侧主线性层保持 `extern_kernels.addmm` 把偏置加融进 GEMM）：

```cpp
// cpp_fused_add_mul_relu_0 (xnumel = 56 = 7 * 8)
extern "C" void kernel(float* in_out_ptr0, const float* in_ptr0)
{
    for(long x0=static_cast<long>(0L); x0<static_cast<long>(56L); x0+=static_cast<long>(8L))
    {
        auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<long>(x0));
        auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<long>(x0));
        auto tmp2 = static_cast<float>(0.5);
        auto tmp3 = at::vec::Vectorized<float>(tmp2);
        auto tmp4 = tmp1 * tmp3;
        auto tmp5 = tmp0 + tmp4;
        auto tmp6 = at::vec::clamp_min(tmp5, decltype(tmp5)(0));
        tmp6.store(in_out_ptr0 + static_cast<long>(x0));
    }
}

// cpp_fused_add_mul_sigmoid_1 (xnumel = 28 = 24 向量化主循环 + 4 尾部 SIMD)
extern "C" void kernel(float* in_out_ptr0, const float* in_ptr0)
{
    for(long x0=static_cast<long>(0L); x0<static_cast<long>(24L); x0+=static_cast<long>(8L))
    {
        auto tmp0 = at::vec::Vectorized<float>::loadu(in_out_ptr0 + static_cast<long>(x0));
        auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<long>(x0));
        auto tmp2 = static_cast<float>(0.5);
        auto tmp3 = at::vec::Vectorized<float>(tmp2);
        auto tmp4 = tmp1 * tmp3;
        auto tmp5 = tmp0 + tmp4;
        auto tmp6 = decltype(tmp5)(1)/(decltype(tmp5)(1) + tmp5.neg().exp());
        tmp6.store(in_out_ptr0 + static_cast<long>(x0));
    }
    #pragma omp simd simdlen(4)
    for(long x0=static_cast<long>(24L); x0<static_cast<long>(28L); x0+=static_cast<long>(1L))
    {
        auto tmp0 = in_out_ptr0[static_cast<long>(x0)];
        auto tmp1 = in_ptr0[static_cast<long>(x0)];
        auto tmp2 = static_cast<float>(0.5);
        auto tmp3 = decltype(tmp1)(tmp1 * tmp2);
        auto tmp4 = decltype(tmp0)(tmp0 + tmp3);
        auto tmp5 = decltype(tmp4)(1) / (decltype(tmp4)(1) + std::exp(-tmp4));
        in_out_ptr0[static_cast<long>(x0)] = tmp5;
    }
}
```

### 6.3 手写并泛化 Triton 融合内核

#### 阶段一：重构 `fused_add_mul_relu` 与 `tl.math.fma`（`kernels/triton_fused_add_mul_relu.py`）

先复刻 Inductor 生成的硬编码版本 `fused_add_mul_relu`，再将其参数化为通用版本 `fused_add_mul_relu_cleaner`（参数化 `num_weights` 与 `multiplier`，并注明可使用 `tl.math.fma` 融合乘加指令），配合 `triton.testing.perf_report` 测试有效显存带宽（按每元素读 2 写 1 约 $12\text{ B}$ 计算）：

```python
from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_mul_relu(in_out_ptr0, in_ptr0, in_ptr1, xnumel, BLOCK_SIZE: tl.constexpr):
    xoffset = tl.program_id(0) * BLOCK_SIZE
    xindex = xoffset + tl.arange(0, BLOCK_SIZE)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 8
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = 0.5
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp7 = tl.maximum(0, tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)


@triton.jit
def fused_add_mul_relu_cleaner(dense_in_out_ptr, scalar_ptr, dense_ptr, num_weights, xnumel, multiplier,
                               BLOCK_SIZE: tl.constexpr):
    xoffset = tl.program_id(0) * BLOCK_SIZE
    index = xoffset + tl.arange(0, BLOCK_SIZE)[:]
    mask = index < xnumel
    scalar_index = index % num_weights
    tmp0 = tl.load(dense_in_out_ptr + index, mask)
    tmp1 = tl.load(scalar_ptr + scalar_index, mask, eviction_policy='evict_last')
    tmp3 = tl.load(dense_ptr + index, mask)
    # later found that there is a tl.fma function that can be used to do the fused multiply add
    # https://triton-lang.org/main/python-api/generated/triton.language.fma.html#triton.language.fma
    # Option 1
    ma_result = tl.maximum(0, multiplier * tmp3 + tmp0 + tmp1)
    # Option 2
    # ma_result = tl.maximum(0, tl.math.fma(multiplier, tmp3, tmp0) + tmp1)
    tl.store(dense_in_out_ptr + index, ma_result, mask)


def fused_add_mul_relu_torch(in_out_tensor: torch.Tensor, bias: torch.Tensor, in_tensor: torch.Tensor) -> torch.Tensor:
    grid = lambda meta: (triton.cdiv(in_out_tensor.numel(), meta['BLOCK_SIZE']),)
    BLOCK_SIZE = min(1024, in_out_tensor.numel())
    fused_add_mul_relu[grid](in_out_tensor, bias, in_tensor, in_out_tensor.numel(), BLOCK_SIZE=BLOCK_SIZE)
    return in_out_tensor


def fused_add_mul_relu_cleaner_torch(in_out_tensor: torch.Tensor, bias: torch.Tensor,
                                     in_tensor: torch.Tensor) -> torch.Tensor:
    grid = lambda meta: (triton.cdiv(in_out_tensor.numel(), meta['BLOCK_SIZE']),)
    BLOCK_SIZE = min(1024, in_out_tensor.numel())
    num_weights = bias.numel()
    fused_add_mul_relu_cleaner[grid](
        in_out_tensor, bias, in_tensor, num_weights, in_out_tensor.numel(), multiplier=0.5, BLOCK_SIZE=BLOCK_SIZE)
    return in_out_tensor


def get_inputs(batch_size: int = 8, weight_size: int = 8, add_manual_seed: bool = False):
    if add_manual_seed:
        torch.manual_seed(0)
    dense_size = (batch_size, weight_size)
    in_out_tensor = torch.randn(dense_size, device='cuda', dtype=torch.float32)
    in_tensor = torch.randn(dense_size, device='cuda', dtype=torch.float32)
    bias = torch.randn((1, weight_size), device='cuda', dtype=torch.float32)
    return in_out_tensor, in_tensor, bias


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['batch_size', 'weight_size'],
        x_vals=[(2 ** i, 2 ** j) for i, j in zip(range(2, 20, 2), range(2, 11, 1))],
        x_log=True,
        line_arg='provider',
        line_vals=['torch.compile.generated', 'cleaner'],
        line_names=['torch.compile.generated', 'cleaner'],
        styles=[('blue', '-'), ('green', '-')],
        ylabel='GB/s',
        plot_name='performance',
        args={},
    ))
def benchmark(batch_size, weight_size, provider):
    in_out_tensor, in_tensor, bias = get_inputs(batch_size=batch_size, weight_size=weight_size, add_manual_seed=True)
    quantiles = [0.5, 0.2, 0.8]
    if provider == "torch.compile.generated":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: fused_add_mul_relu_torch(in_out_tensor, bias, in_tensor),
                                                     quantiles=quantiles)
    if provider == "cleaner":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: fused_add_mul_relu_cleaner_torch(in_out_tensor, bias, in_tensor), quantiles=quantiles)
    gbps = lambda ms: 12 * (batch_size * weight_size) / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)
```

#### 阶段二：通过 `tl.constexpr` 合并不同激活函数（`kernels/triton_fused_add_mul_activation.py`）

注意到 `triton_poi_fused_add_mul_relu_0` 与 `triton_poi_fused_add_mul_sigmoid_1` 仅在末尾激活函数处不同，利用 Triton 编译期常量 `activation: tl.constexpr` 可将两套内核合二为一，并在基准脚本中同时对比 **手写 Triton**、**Eager PyTorch** 与 **TorchScript（`torch.jit.script`）** 三者的带宽表现：

```python
import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_mul_activation_kernel(x_ptr, bias_ptr, in_ptr,
                                    num_weights: tl.constexpr,
                                    xnumel: tl.constexpr,
                                    multiplier: tl.constexpr,
                                    activation: tl.constexpr,
                                    BLOCK_SIZE: tl.constexpr):
    xoffset = tl.program_id(0) * BLOCK_SIZE
    index = xoffset + tl.arange(0, BLOCK_SIZE)[:]
    mask = index < xnumel
    bias_index = index % num_weights
    tmp0 = tl.load(x_ptr + index, mask)
    tmp1 = tl.load(bias_ptr + bias_index, mask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr + index, mask)
    activ_input = multiplier * tmp3 + tmp0 + tmp1
    if activation == "sigmoid":
        ma_result = tl.sigmoid(activ_input)
        # option 2 - calculate sigmoid using exp
        # ma_result = 1.0 / (1.0 + tl.exp(-sigmoid_input))
        # option 3: fast sigmoid - inaccurate but faster
        # ma_result = 1.0 / (1.0 + tl.abs(sigmoid_input))
    elif activation == "relu":
        ma_result = tl.maximum(0, activ_input)

    tl.store(x_ptr + index, ma_result, mask)


def fused_add_mul_activation_torch(in_out_tensor: torch.Tensor, bias: torch.Tensor,
                                   in_tensor: torch.Tensor) -> torch.Tensor:
    grid = lambda meta: (triton.cdiv(in_out_tensor.numel(), meta['BLOCK_SIZE']),)
    BLOCK_SIZE = min(2048, in_out_tensor.numel())
    fused_add_mul_activation_kernel[grid](in_out_tensor, bias, in_tensor,
                                          bias.numel(),
                                          in_out_tensor.numel(),
                                          multiplier=0.5,
                                          activation="sigmoid",
                                          BLOCK_SIZE=BLOCK_SIZE)
    return in_out_tensor


def add_mul_activation_torch(in_out_tensor: torch.Tensor, bias: torch.Tensor, in_tensor: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(in_out_tensor + 0.5 * in_tensor + bias)


def get_inputs(batch_size: int = 8, weight_size: int = 8, add_manual_seed: bool = False):
    if add_manual_seed:
        torch.manual_seed(0)
    dense_size = (batch_size, weight_size)
    in_out_tensor = torch.randn(dense_size, device='cuda', dtype=torch.float32)
    in_tensor = torch.randn(dense_size, device='cuda', dtype=torch.float32)
    bias = torch.randn((1, weight_size), device='cuda', dtype=torch.float32)
    return in_out_tensor, in_tensor, bias


add_mul_activation_torch_scripted = torch.jit.script(add_mul_activation_torch, example_inputs=[get_inputs()])


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['batch_size', 'weight_size'],
        x_vals=[(2 ** i, 2 ** j) for i, j in zip(range(2, 18, 2), range(2, 10, 1))],
        x_log=True,
        line_arg='provider',
        line_vals=['triton', 'torch', 'torch_scripted'],
        line_names=['triton', 'torch', 'torch_scripted'],
        styles=[('blue', '-'), ('green', ':'), ("red", '-.')],
        ylabel='GB/s',
        plot_name='performance',
        args={},
    ))
def benchmark(batch_size, weight_size, provider):
    in_out_tensor, in_tensor, bias = get_inputs(batch_size=batch_size, weight_size=weight_size, add_manual_seed=True)
    quantiles = [0.5, 0.2, 0.8]
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: fused_add_mul_activation_torch(in_out_tensor, bias, in_tensor),
            quantiles=quantiles)
    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add_mul_activation_torch(in_out_tensor, bias, in_tensor),
                                                     quantiles=quantiles)

    if provider == "torch_scripted":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: add_mul_activation_torch_scripted(in_out_tensor, bias, in_tensor),
            quantiles=quantiles)
    gbps = lambda ms: 12 * (batch_size * weight_size) / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    benchmark.run(print_data=True, show_plots=True)
```

配套的 Profiler 对比脚本 `kernels/profile_fused_kernel_add_mul_activation.py` 如下（在 `batch_size=65336, weight_size=512` 规模下抓取 TensorBoard Trace 对比 Triton 与 TorchScript）：

```python
import torch
import triton

from triton_fused_add_mul_activation import get_inputs, fused_add_mul_activation_torch, \
    add_mul_activation_torch_scripted

if __name__ == '__main__':
    sample_inputs = [get_inputs(batch_size=65336, weight_size=512, add_manual_seed=False) for _ in range(10)]
    BLOCK_SIZE = 1024
    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(
            wait=1,
            warmup=1,
            active=3,
            repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler("kernel_benchmarks",
                                                                worker_name="triton_vs_torchscript"),
        profile_memory=True,
        with_stack=True
    )
    prof.start()
    for sample_input in sample_inputs:
        in_out_tensor, in_tensor, bias = sample_input
        fused_add_mul_activation_torch(in_out_tensor, bias, in_tensor)
        # add_mul_activation_torch_scripted(in_out_tensor, bias, in_tensor)
        prof.step()
    prof.stop()
```

### 6.4 手写 CUDA C++ LoRA 融合内核（`kernels/src/fused_kernels_lora_on_mlp.*`）

上游 `kernels/src/fused_kernels_lora_on_mlp.cuh`：

```cpp
#include <torch/types.h>

torch::Tensor fused_add_mul_relu(torch::Tensor in_out,
                                 const torch::Tensor &bias,
                                 const torch::Tensor &in,
                                 const double multiplier);
```

上游 `kernels/src/fused_kernels_lora_on_mlp.cu`：

```cpp
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include "fused_kernels_lora_on_mlp.cuh"


__global__ void fused_add_mul_relu_kernel(float *dense_in_out_ptr,
                                          const float *scalar_ptr,
                                          const float *dense_ptr,
                                          const int num_weights,
                                          const int xnumel,
                                          const double multiplier) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < xnumel) {
        int scalar_index = index % num_weights;
        float tmp0 = dense_in_out_ptr[index];
        float tmp1 = scalar_ptr[scalar_index];
        float tmp3 = dense_ptr[index];
        float ma_result = max(0.0f, multiplier * tmp3 + tmp0 + tmp1);
        dense_in_out_ptr[index] = ma_result;
    }
}

torch::Tensor fused_add_mul_relu(torch::Tensor in_out,
                                 const torch::Tensor &bias,
                                 const torch::Tensor &in,
                                 const double multiplier) {
    auto numel = in_out.numel();
    auto sizes = in_out.sizes();
    const int XBLOCK = sizes[0];
    dim3 threadsPerBlock(sizes[1]);
    dim3 numBlocks((numel + XBLOCK - 1) / XBLOCK);
    fused_add_mul_relu_kernel<<<numBlocks, threadsPerBlock>>>(
            in_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            in.data_ptr<float>(),
            sizes[1],
            numel,
            multiplier);
    cudaDeviceSynchronize();
    return std::move(in_out);
}
```

上游 `kernels/src/fused_kernels_lora_main.cc`：

```cpp
#include <iostream>
#include "fused_kernels_lora_on_mlp.cuh"
#include <torch/torch.h>
#include <cuda.h>
#include <cuda_runtime.h>


int main()
{
    torch::manual_seed(0);
    std::vector<int64_t> sizes = {8, 10};
    auto x = torch::randn(sizes, torch::kCUDA);
    auto bias = torch::randn(sizes[1], torch::kCUDA);
    auto y = torch::randn(sizes, torch::kCUDA);
    const float mult = 2.3;
    std::cout << "Tensor x:\n" << x << '\n';
    std::cout << "Tensor bias:\n" << bias << '\n';
    std::cout << "Tensor y:\n" << y << '\n';
    auto expected_result = torch::clamp_min(x + bias + y * mult, 0.0);
    std::cout << "Expected:\n" << expected_result << '\n';
    auto result = fused_add_mul_relu(x, bias, y, mult);
    std::cout << "Result:\n" << result << '\n';
    std::cout << "All Match: " << (torch::allclose(expected_result, result) ? "true" : "false") << '\n';
    return 0;
}
```

在 `FusedKernels.ipynb` 中既可通过 `./kernels/cmake-build-debug/fused_kernels_lora_test` 运行，也可通过 `load_inline` 直接加载并在 Python 中验证：

```python
cuda_extension = load_inline(
    name='kernel_extension',
    cpp_sources=header_code,
    cuda_sources=cuda_code,
    functions=["fused_add_mul_relu"],
    with_cuda=True,
    verbose=True,
    extra_cuda_cflags=["-O2"],
    build_directory='./build',
)

in_out_tensor, in_tensor, bias = get_inputs(add_manual_seed=True)
result = cuda_extension.fused_add_mul_relu(in_out_tensor, bias, in_tensor, 0.5)
torch.testing.assert_close(result, expected_output, rtol=1e-4, atol=1e-4)
```

---

## 七、进阶思考：能否将整个两层 MLP 融合成单个内核？

在讲义结尾，主讲人提出了一个直击算子融合本质的系统问题：既然 `torch.compile` 把所有逐元素（Pointwise）操作融合了，却仍把矩阵乘法保留为独立的 `extern_kernels.mm`（cuBLAS），我们能否把**不含 LoRA 的完整两层 MLP**（`Linear1 -> ReLU -> Linear2 -> Sigmoid`）整个融合成单个 Triton / CUDA 内核？

### 7.1 错误的分块直觉（INCORRECT VERSION）

设想直接切分 2D Block：
- `block_bn`（从 $B \times N$ 切出子块）
- `block_nw1`（从 $N \times W_1$ 切出子块）
- `block_1w1`（从 $1 \times W_1$ 切出偏置子块）
- `block_w1w2`（从 $W_1 \times W_2$ 切出子块）
- `block_1w2`（从 $1 \times W_2$ 切出偏置子块）

![错误的两层 MLP 全融合分块示意图：仅截取输入矩阵局部 2D 块与第一层权重局部块做点积，直接施加 ReLU 后送入第二层矩阵乘法，忽略了完整的 K 维归约依赖](/assets/images/l018_data_fused_lora_on_mlp.png)

对应的错误伪代码流程为：

- Step 1：`step1 = tl.dot(block_bn, block_nw1)`
- Step 2：`block_1w1 = index_bn % W1.size()[1]`
- Step 3：`step3 = step1 + block_1w1`
- Step 4：`step4 = Relu(step3)`
- Step 5：`block_w1w2 = ...`
- Step 6：`step6 = tl.dot(step4, block_w1w2)`
- Step 7：`block_1w2 = index_w1w2 % W2.size()[1]`
- Step 8：`step8 = step6 + block_1w2`
- Step 9：`result = sigmoid(step8)`

**这个方案错在哪里？**

1. **第一层 $K$ 维（即 $N$ 维）归约未完成就施加了非线性激活**：矩阵乘法 $(X W_1)_{i,j} = \sum_{k=0}^{N-1} X_{i,k} W_{1,k,j}$ 必须对**整条 $N$ 维**累加完毕后，才能加上偏置并施加非线性的 $\text{ReLU}(\cdot)$，因为 $\text{ReLU}(a + b) \neq \text{ReLU}(a) + \text{ReLU}(b)$；
2. **第二层 $K$ 维（即 $W_1$ 维）同样需要完整累加**：即使第一层对完整 $N$ 维做了归约并得到隐层向量的局部切片 `step4`（只覆盖 $W_1$ 的一部分列），第二层输出元素 $(H W_2)_{i,m} = \sum_{j=0}^{W_1-1} H_{i,j} W_{2,j,m}$ 仍需累加所有 $W_1$ 分块的贡献后，才能加上偏置 $b_2$ 并施加非线性的 $\text{Sigmoid}(\cdot)$。

### 7.2 正确的跨层数据依赖（Partial / Tiled MLP Fusion）

为了保证数学等价，单个线程块若要在片上完成第一层局部计算并流式喂给第二层，至少必须：
- 沿第一层的完整内维 $N$ 扫完（取整行输入 $1 \times N$ 与权重列块 $N \times B_{W_1}$），才能得到合法的隐层激活块 `H_tile = ReLU(X_row @ W1_tile + b1_tile)`；
- 然后将该隐层块 `H_tile` 与第二层对应的行块 `W2_tile`（形状 $B_{W_1} \times B_{W_2}$）做部分乘加并**累加到输出累加器**中；
- 只有循环扫完所有 $W_1 / B_{W_1}$ 个分块后，才能对最终累加器施加 `+ b2` 和 `Sigmoid`！

![修正后的跨层 MLP 分块数据依赖示意图：第一层必须沿完整 N 维归约才能产生合法的 ReLU 隐层切片，随后再沿 W1 维分块累加第二层乘积，待全部 W1 归约完成后才能施加 Sigmoid](/assets/images/l018_data_fused_partial_mlp.png)

这一数据依赖分析也解释了为什么通用编译器（如 TorchInductor）对逐元素链（Pointwise）和规约链（Reduction）融合得游刃有余，而跨多层 GEMM 的融合（如 FlashAttention 或 Fused MLP）往往需要针对具体维度的 SRAM 容量、寄存器压力与硬件张量核心调度做定制化分块设计。
