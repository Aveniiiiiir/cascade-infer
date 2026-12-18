"""Checkpoint loader: safetensors → DeepseekV2ForCausalLM。

模块命名与 HF 一致（零映射加载）**除专家权重外**：MoE 层以堆叠张量持有
专家权重（kernel 按专家索引的要求），HF 的逐专家键
``mlp.experts.E.gate_proj.weight`` 重映射到 ``mlp.w1[E]`` 切片。
V2-Lite bf16 直读；V3 原生 FP8 checkpoint 的 blockwise 反量化在 Phase 6
（quantization_config 存在时报 NotImplementedError）。
"""

from __future__ import annotations

import gc
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from cascade.common.logger import get_logger
from cascade.config import ModelConfig
from cascade.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM

_log = get_logger("model_loader")

_EXPERT_KEY_RE = re.compile(r"^(.*?mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
_EXPERT_TARGET = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


@dataclass
class LoadReport:
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    num_tensors: int = 0
    num_bytes: int = 0


def _shard_files(model_dir: Path) -> list[Path]:
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        idx = json.loads(index.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid safetensors index (empty weight_map): {index}")
        files = sorted({v for v in weight_map.values()})
        return [model_dir / f for f in files]
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    raise FileNotFoundError(f"no safetensors found under {model_dir}")


def _construct_model(cfg: ModelConfig, dtype: torch.dtype) -> DeepseekV2ForCausalLM:
    """构造 CPU 模型骨架（测试/离线工具用；生产加载走 meta 路径）。

    不再替换进程全局 ``torch.nn.init.normal_``：先 meta 构造，再按目标
    dtype 物化，最后重建 CPU rope，避免其他线程继承空初始化。
    """
    model = _materialize_model(_construct_model_meta(cfg, dtype), dtype)
    rope = getattr(getattr(model, "model", None), "rope", None)
    if rope is not None:
        model.model.rope = type(rope)(
            cfg.qk_rope_head_dim, cfg.rope_theta,
            device="cpu", rope_scaling=cfg.rope_scaling,
        )
    return model


def _materialize_model(
    model: DeepseekV2ForCausalLM, dtype: torch.dtype
) -> DeepseekV2ForCausalLM:
    """把 meta 骨架物化为 CPU 张量，按目标 dtype 分配，不碰全局默认 dtype。"""
    model = model._apply(
        lambda t: torch.empty_like(t, device="cpu", dtype=dtype), recurse=True
    )
    # e_score_correction_bias 必须保持 fp32；构造路径也要遵守。
    for _name, _param in model.named_parameters():
        if _name.endswith("e_score_correction_bias"):
            _param.data = _param.data.to(torch.float32)
    return model


def _construct_model_meta(cfg: ModelConfig, dtype: torch.dtype) -> DeepseekV2ForCausalLM:
    """用 meta 设备构造模型骨架（不分配真实内存）。

    meta 构造不修改进程全局 ``default_dtype``/``normal_``；参数在 meta 上
    保持默认 dtype，随后由 ``_materialize_model`` 按目标 dtype 一次性分配。
    """
    _ = dtype  # dtype 在物化阶段应用，构造期不改全局状态
    with torch.device("meta"):
        return DeepseekV2ForCausalLM(cfg, device="cpu")


def load_deepseek_v2(
    model_dir: str | Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[DeepseekV2ForCausalLM, ModelConfig]:
    """加载 checkpoint（按 dtype 构造 → 逐分片赋值 → 搬运到 device）。

    内存峰值 ≈ 模型骨架（dtype 大小）+ 单个 shard，而非
    骨架 + 全量 state dict —— V2-Lite（~29GB bf16 / 4 个 shard）峰值
    ~37GB，62GB 主机内存可容纳。
    """
    import safetensors.torch  # 局部导入：集群/CI 才有

    model_dir = Path(model_dir)
    hf_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig.from_hf_dict(hf_dict)
    fp8_mode = "quantization_config" in hf_dict  # V3 原生 FP8：加载期反量化到 bf16

    model = _construct_model_meta(cfg, dtype)
    # 先物化到 CPU（bf16），再逐 shard 赋值；meta 参数不能直接 copy_。
    # 按目标 dtype 物化 meta 骨架，不修改全局默认 dtype。
    model = _materialize_model(model, dtype)
    # RotaryEmbedding 不是 nn.Module，to_empty 不会处理它的 inv_freq；
    # 重新构造一个 CPU rope，避免后续 model.to()/rope.to() 拷贝 meta 张量。
    rope = getattr(getattr(model, "model", None), "rope", None)
    if rope is not None:
        model.model.rope = type(rope)(
            cfg.qk_rope_head_dim, cfg.rope_theta, device="cpu",
            rope_scaling=cfg.rope_scaling,
        )
    files = _shard_files(model_dir)
    report = LoadReport()
    covered: set[str] = set()
    expert_seen: dict[str, set[int]] = {}
    fp32_preserve: dict[str, torch.Tensor] = {}
    scale_files: dict[str, str] = {}
    if fp8_mode:
        # V3 的 weight 与 weight_scale_inv 可能分属不同 shard：只记录
        # scale 所在文件，按需加载单个 scale，避免预载全量尺度占内存。
        from safetensors import safe_open

        for f in files:
            with safe_open(str(f), framework="pt", device="cpu") as h:
                for key in h.keys():  # noqa: SIM118 - safe_open 句柄不保证 __iter__
                    if key.endswith("weight_scale_inv"):
                        scale_files[key] = str(f)
    own = model.state_dict()
    for f in files:
        if fp8_mode:
            # 逐 key 读取/反量化/赋值：避免整个 shard 的 FP8 原值与 BF16
            # 结果同时驻留；scale 跨 shard 时按需从 scale_files 读取。
            from safetensors import safe_open

            with safe_open(str(f), framework="pt", device="cpu") as h:
                for key in h.keys():  # noqa: SIM118
                    if key.endswith("weight_scale_inv"):
                        continue
                    tensor = h.get_tensor(key)
                    one = _dequant_fp8_state({key: tensor}, scale_files)
                    _assign_shard(
                        model, one, dtype, report, covered, expert_seen,
                        fp32_preserve=fp32_preserve, own=own,
                    )
                    del one, tensor
        else:
            shard = safetensors.torch.load_file(str(f))
            _assign_shard(
                model, shard, dtype, report, covered, expert_seen,
                fp32_preserve=fp32_preserve, own=own,
            )
            del shard
        gc.collect()  # 压住分片副本，峰值只留骨架 + 当前 shard
    _finish_missing(model, report, covered, expert_seen, cfg.tie_word_embeddings)
    if cfg.tie_word_embeddings:
        model.tie_weights()
    # 先校验再搬卡：缺权重时不应先占满 GPU 显存再抛错（supervisord 自动
    # 重启会放大无谓的加载循环）。多出来的张量（旧版 rotary 缓冲、训练
    # 辅助状态等）不影响本模型权重完整性，只告警——否则兼容 checkpoint
    # 会被误判为损坏并陷入重启循环。
    for name in report.unexpected[:10]:
        _log.warning("unexpected checkpoint tensor (ignored): %s", name)
    if report.missing:
        for name in report.missing[:10]:
            _log.warning("missing: %s", name)
        raise ValueError(
            f"incomplete checkpoint {model_dir}: "
            f"missing={report.missing[:10]} unexpected={report.unexpected[:10]}"
        )
    # meta 设备构造的模型已经物化到 CPU，这里只搬设备。
    model.to(device=device, dtype=dtype, non_blocking=True)
    # e_score_correction_bias 必须保持 checkpoint 原 fp32 数值；model.to()
    # 已经把它降成 bf16，不能用 .float() 恢复，必须回填加载时保存的副本。
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    for _name, _value in fp32_preserve.items():
        _target = params.get(_name)
        if _target is None:
            _target = buffers.get(_name)
        if _target is not None:
            _target.data = _value.to(device)
    # RotaryEmbedding 不是 nn.Module——cos/sin 缓冲不随 model.to 迁移，
    # 必须显式迁移（真实模型路径：CPU 构造后上卡）
    rope = getattr(getattr(model, "model", None), "rope", None)
    if rope is not None and hasattr(rope, "to"):
        rope.to(device, dtype)
    _log.info(
        "loaded %s: %d tensors, %.2f GiB, missing=%d unexpected=%d",
        model_dir.name,
        report.num_tensors,
        report.num_bytes / 2**30,
        len(report.missing),
        len(report.unexpected),
    )
    return model, cfg


def _dequant_fp8_state(
    state: dict[str, torch.Tensor],
    scale_files: dict[str, str] | None = None,
) -> dict[str, torch.Tensor]:
    """V3 原生 FP8 checkpoint 的加载期反量化（Phase 6 先行路径）。

    DeepSeek-V3 格式：权重 float8_e4m3fn + ``<name>_scale_inv``
    [N/128, H/128]（128×128 blockwise）。反量化到 bf16（内存 2×，
    正确性优先；``torch._scaled_mm`` 的在线 fp8 路径后置替换）。
    fp16/bf16 权重原样通过（mixed checkpoint 的 norm 等）。
    """
    out = state  # 原地替换，避免 fp8 原值与 bf16 全量副本同时驻留
    for key in list(state):
        if key.endswith("weight_scale_inv"):
            continue
        tensor = state[key]
        if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            scale_key = f"{key}_scale_inv"
            scale = state.get(scale_key)
            if scale is None and scale_files is not None:
                scale_file = scale_files.get(scale_key)
                if scale_file is not None:
                    from safetensors import safe_open

                    with safe_open(scale_file, framework="pt", device="cpu") as h:
                        scale = h.get_tensor(scale_key)
            if scale is None:
                # 缺 scale 不能按 1 静默反量化：权重会“完整加载”但数值错误。
                raise ValueError(f"FP8 weight {key} is missing {scale_key}")
            out[key] = _dequant_blockwise(tensor, scale)
            state.pop(scale_key, None)
    # 清理未被消费的孤立 scale，避免混入 _assign_shard。
    for key in list(state):
        if key.endswith("weight_scale_inv"):
            del state[key]
    return out


def _dequant_blockwise(w: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    """[N, H] fp8 × [ceil(N/128), ceil(H/128)] 尺度 → bf16。

    尺度经 repeat_interleave 扩展到 block 网格后**裁剪**到 [N, H]——
    兼容非 128 对齐的权重（如 rank=32 的 q_a_proj），不再硬断言对齐。
    """
    N, H = w.shape
    expected = ((N + block - 1) // block, (H + block - 1) // block)
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"FP8 scale shape {tuple(scale.shape)} != expected {expected} for weight {tuple(w.shape)}"
        )
    s = scale.to(torch.float32)
    # 按 128×128 block 逐块反量化：避免同时分配 [N,H] fp32 权重/尺度副本。
    out = torch.empty((N, H), dtype=torch.bfloat16, device=w.device)
    for i in range(0, N, block):
        for j in range(0, H, block):
            block_s = s[i // block, j // block]
            out[i:i + block, j:j + block] = (
                w[i:i + block, j:j + block].to(torch.float32) * block_s
            ).to(torch.bfloat16)
    return out


def _assign_shard(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    dtype: torch.dtype,
    report: LoadReport,
    covered: set[str],
    expert_seen: dict[str, set[int]],
    fp32_preserve: dict[str, torch.Tensor] | None = None,
    own: dict[str, torch.Tensor] | None = None,
) -> None:
    """把一个 shard 的键值赋进模型参数（流式加载的单片入口）。

    covered / expert_seen 跨片累积；missing 由 _finish_missing 收尾计算。
    ``own`` 可复用调用方缓存的 model.state_dict()，避免每个 shard 重建引用表。
    """
    own = own if own is not None else model.state_dict()
    for key, tensor in state.items():
        report.num_tensors += 1
        report.num_bytes += tensor.numel() * tensor.element_size()
        m = _EXPERT_KEY_RE.match(key)
        if m:
            # 逐专家键 → 堆叠切片
            prefix, expert_idx, which = m.group(1), int(m.group(2)), m.group(3)
            target_name = f"{prefix}.{_EXPERT_TARGET[which]}"
            if target_name not in own:
                report.unexpected.append(key)
                continue
            target = own[target_name]
            if not (0 <= expert_idx < target.shape[0]):
                report.unexpected.append(key)
                continue
            if tuple(tensor.shape) != tuple(target[expert_idx].shape):
                raise ValueError(
                    f"shape mismatch for {key}: checkpoint {tuple(tensor.shape)} "
                    f"!= model {tuple(target[expert_idx].shape)}"
                )
            target[expert_idx].copy_(tensor.to(dtype))
            expert_seen.setdefault(target_name, set()).add(expert_idx)
            continue
        if key not in own:
            report.unexpected.append(key)
            continue
        target = own[key]
        if tuple(tensor.shape) != tuple(target.shape):
            raise ValueError(
                f"shape mismatch for {key}: checkpoint {tuple(tensor.shape)} "
                f"!= model {tuple(target.shape)}"
            )
        # e_score_correction_bias 保持 checkpoint 原精度（HF 语义 fp32）；其余 cast
        if "e_score_correction_bias" in key:
            if fp32_preserve is not None:
                fp32_preserve[key] = tensor.to(torch.float32).clone()
            target.copy_(tensor.to(target.dtype))
        else:
            target.copy_(tensor.to(dtype))
        covered.add(key)


def _finish_missing(
    model: torch.nn.Module,
    report: LoadReport,
    covered: set[str],
    expert_seen: dict[str, set[int]],
    tie_word_embeddings: bool,
) -> None:
    """审查 #12：missing 报告保真——
    - lm_head.weight 仅在 tie_word_embeddings 时从 missing 排除（此前无条件
      排除：非 tie checkpoint 缺 lm_head → 随机初始化 → 静默垃圾输出）；
    - 专家堆叠参数按 (name, expert_idx) 粒度记录（此前任一专家键加载就把
      整个 w1/w3/w2 标记 covered：部分专家缺失被掩盖 → 零权重专家）。
    """
    own = model.state_dict()
    report.missing = [
        k
        for k in own
        if k not in covered
        and k not in expert_seen
        and not (tie_word_embeddings and k == "lm_head.weight")
    ]
    for name, seen in expert_seen.items():
        num_experts = own[name].shape[0]
        report.missing.extend(f"{name}[{e}]" for e in range(num_experts) if e not in seen)


def _assign(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    dtype: torch.dtype,
    tie_word_embeddings: bool = False,
) -> LoadReport:
    """整 state dict 的便利入口（测试/小 checkpoint 用；生产走流式）。"""
    report = LoadReport()
    covered: set[str] = set()
    expert_seen: dict[str, set[int]] = {}
    _assign_shard(model, state, dtype, report, covered, expert_seen)
    _finish_missing(model, report, covered, expert_seen, tie_word_embeddings)
    return report


__all__ = ["load_deepseek_v2", "LoadReport"]
