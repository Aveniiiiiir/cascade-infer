"""Model runner: SchedulerOutput → GPU forward → sampled tokens。

同步序引擎（LLMEngine.step）：schedule → prepare_batch → forward →
launch_sample → wait → commit（ZOS 一步滞后的 GPU 侧喂数属后续 Phase，
见 llm_engine.py 的路线说明）。prepare_batch 的张量构建对应 DeepInfer
`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp` 的 Python 参考版。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cascade.common.logger import get_logger
from cascade.config import CacheConfig, EngineConfig, ModelConfig
from cascade.core.scheduler import ScheduledSeq, SchedulerOutput
from cascade.model_executor.model_loader import load_deepseek_v2
from cascade.sampling.confidence import ConfidenceCalibrator
from cascade.sampling.sampler import Sampler, build_sampling_rows
from cascade.structured_output.matcher import SOMatcher  # noqa: F401  (类型引用)
from cascade.worker.cache_engine import CacheEngine
from cascade.worker.kv_layout import derive_num_blocks

_log = get_logger("worker.model_runner")


@dataclass(slots=True)
class ForwardBatch:
    """展平 varlen 批的张量化形态（段 = 一个 scheduled seq 的本步 token）。"""

    input_ids: torch.Tensor  # [T]
    positions: torch.Tensor  # [T] 绝对位置
    seq_ids: torch.Tensor  # [T] → block_tables 行
    segment_lens: list[int]  # 每段 token 数（与 scheduled 顺序一致）
    block_tables: torch.Tensor  # [n_seqs, max_blocks]
    #: 每 scheduled seq 是否在本步产出采样 token（decode 或 prefill 收尾）
    sample_flags: list[bool]
    #: 每段在展平批中的起始偏移（供采样行定位）
    segment_offsets: list[int]


@dataclass(slots=True)
class DraftInfo:
    """上一轮草案（step N 的 sample 阶段发射，step N+1 消费）。

    两种草案分布：
    - 全量（MTP nextn）：``logprobs`` [K, V] fp32，token_probs=None
    - 稀疏（n-gram）：``logprobs=None``，``token_probs`` [K]（one-hot 概率，
      1.0=命中 / 0.0=哨兵）
    """

    tokens: list[int]  # [K] CPU（forward 输入组装 + 验证；-1 = fresh 哨兵）
    logprobs: torch.Tensor | None  # [K, V] fp32 GPU（稀疏草案为 None）
    p_top1: list[float]  # [K]（置信度校准输入）
    token_probs: list[float] | None = None  # [K]（稀疏草案的单点概率）


@dataclass(slots=True)
class SampleLaunch:
    """一步采样的在途状态（launch → 异步 D2H → wait_tokens 提交；同步序
    下同一步内消费，D2H 事件仍是本步唯一的 CPU-GPU 同步点）。"""

    request_ids: list[str]
    pinned: torch.Tensor  # [R] int32 CPU（pinned；CUDA 事件守卫）
    event: object | None  # torch.cuda.Event（无 CUDA 时 None）
    sched_out: SchedulerOutput  # 持有以简化引擎侧簿记（调试/未来 ZOS）
    #: MTP 验证行的结果（同步验证模式：sample 阶段已得到 CPU 列表；
    #: 多 token/seq）
    tokens_dict: dict[str, list[int]] | None = None

    def wait_tokens(self) -> dict[str, list[int]]:
        """唯一 CPU-GPU 同步点：等待采样 + D2H 完成 → request_id → tokens。"""
        out: dict[str, list[int]] = {}
        if self.tokens_dict:
            out.update(self.tokens_dict)
        if self.request_ids:
            if self.event is not None:
                self.event.synchronize()
            for rid, t in zip(self.request_ids, self.pinned.tolist(), strict=True):
                out[rid] = [int(t)]
        return out


class ModelRunner:
    # 审查 #1：__slots__ 必须覆盖 __init__ 赋值的全部属性（slots 类无
    # __dict__，漏声明 = 构造即 AttributeError）。曾有 draft/_mtp_drafts/
    # calibrator/_so_* 漏写导致引擎从未成功构造。
    __slots__ = (
        "engine_cfg", "model", "cfg", "cache", "device", "dtype", "use_absorbed",
        "sampler", "draft_model", "calibrator",
        "_mtp_drafts", "_mtp_accept_feed", "_so_matchers", "_so_failed",
    )

    def __init__(
        self,
        engine_cfg: EngineConfig,
        model_dir: str | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        num_blocks: int | None = None,
        use_absorbed: bool = True,
        model: torch.nn.Module | None = None,
        model_cfg: ModelConfig | None = None,
        draft_model: object | None = None,
    ) -> None:
        from cascade.common.env import envs

        self.engine_cfg = engine_cfg
        self.device = device
        self.dtype = dtype
        # CASCADE_ABSORBED=0：走显式路径（kv_b_proj 材料化 k/v，与 HF
        # 数值路径完全一致）——用于 e2e 逐 token 对拍；生产默认吸收路径
        self.use_absorbed = use_absorbed and bool(envs.ABSORBED)
        self.sampler = Sampler()
        #: MTP：草案模型（DraftModel 协议）与上一轮草案状态
        self.draft_model = draft_model
        self._mtp_drafts: dict[str, DraftInfo] = {}
        #: 2026-11-18 审计 #6(a)：MTP 接受率回灌缓冲（引擎 step 消费 →
        #: scheduler.update_mtp_accept → varlen 逐 seq 验证长度的数据源）
        self._mtp_accept_feed: dict[str, list[float]] = {}
        self.calibrator = ConfidenceCalibrator()
        #: SO：matcher 句柄 + 本步失败集合（失败隔离）
        self._so_matchers: dict[str, SOMatcher] = {}
        self._so_failed: set[str] = set()
        if model is not None:
            assert model_cfg is not None
            self.model, self.cfg = model, model_cfg
        else:
            assert model_dir is not None
            self.model, self.cfg = load_deepseek_v2(model_dir, device=device, dtype=dtype)
        if num_blocks is None:
            num_blocks = self._profile_num_blocks(engine_cfg.cache)
        self.cache = CacheEngine(self.cfg, engine_cfg.cache, num_blocks, device=device, dtype=dtype)
        _log.info("ModelRunner ready: %d KV blocks (bs=%d)", num_blocks, engine_cfg.cache.block_size)

    def _profile_num_blocks(self, cache_cfg: CacheConfig) -> int:
        """显存预算推 block 数。真实 profile run（峰值测量）Phase 2 集群验收时替换。

        cap 到「max_num_seqs × runtime_max_model_len / block_size」的最大实际
        需求——tiny 模型的 per_block 极小，按显存比例推导会得出数百万块
        （20GB+ 无意义分配），远超任何调度场景的上限。
        """
        if self.device.startswith("cuda"):
            free, _total = torch.cuda.mem_get_info()
            budget = int(free * cache_cfg.gpu_memory_utilization)
        else:
            budget = 256 * 2**20  # CPU 测试默认 256 MiB
        # 2026-11-19 验证包 A 暴露：rope 预热（_prewarm_rope → _ensure 到
        # 2×runtime 位置）在 KV 池分配之后执行——默认 max_model_len=163840
        # 时预算吃光全部剩余显存，cos/sin 构造（≈3×84MB 峰值）直接 OOM。
        # 此前真实模型测试全部显式传 max_model_len（4096/2048），默认路径
        # 零覆盖。预留（仅 CUDA——CPU 测试预算仅 256 MiB，扣 512 MiB headroom
        # 会归零 → BlockManager(0) ValueError，acceptance 暴露）：
        #   rope 构造峰值 ≈ 2×runtime×rope_dim×20B（pos/freqs/emb/cos/sin
        #   fp32 峰值 + bf16 输出；163840 长度 ≈ 420MB）
        #   激活 headroom 512MB（2000-token chunk 的 absorbed 前向 fp32
        #   中间张量实测 ~150-300MB + CUDA 碎片；第二轮验证暴露）
        runtime = self.engine_cfg.runtime_max_model_len
        rope_reserve = 2 * runtime * self.cfg.qk_rope_head_dim * 20
        if self.device.startswith("cuda"):
            # 2026-11-24 压测暴露：CUDA graph 开启时图私有池（11 档共享
            # pool + 各档位捕获期激活 ≈ 数百 MB）未计入预算——600 块 KV +
            # 图池在 32GB 卡上把显存吃满，高并发 eager prefill 分配 20MB
            # 即 OOM → fail_all_inflight 全批判死（实测 384 aborts）。
            # 图模式 headroom 加倍到 1GB。
            from cascade.common.env import envs

            activation_headroom = (1024 if envs.CUDAGRAPH else 512) * 2**20
        else:
            activation_headroom = 0  # CPU 测试无 GPU 激活竞争
        budget = max(0, budget - rope_reserve - activation_headroom)
        n = derive_num_blocks(budget, self.cfg, cache_cfg.block_size, dtype=cache_cfg.kv_dtype)
        # 实际需求上界：所有并发 seq 的 KV 足迹（含投机余量）
        max_useful = (
            self.engine_cfg.scheduler.max_num_seqs
            * self.engine_cfg.runtime_max_model_len
            + cache_cfg.block_size - 1
        ) // cache_cfg.block_size + 1
        n = min(n, max_useful)
        _log.info("KV budget %.2f GiB → %d blocks (cap %d)", budget / 2**30, n, max_useful)
        return n

    # ------------------------------------------------------------------ batch prep

    def prepare_batch(self, sched_out: SchedulerOutput) -> ForwardBatch:
        """SchedulerOutput → ForwardBatch。

        注意乐观推进：schedule() 已把 num_tokens_computed 前移 num_new_tokens，
        本步要喂的 token 范围是 [computed - num_new, computed)。
        """
        dev = self.device
        input_ids: list[torch.Tensor] = []
        positions: list[torch.Tensor] = []
        seq_ids: list[torch.Tensor] = []
        segment_lens: list[int] = []
        sample_flags: list[bool] = []
        max_blocks = 1
        for row, s in enumerate(sched_out.scheduled):
            seq = s.seq
            start = seq.num_tokens_computed - s.num_new_tokens
            if s.is_prefill:
                toks = [seq.token_at(p) for p in range(start, start + s.num_new_tokens)]
            else:
                # decode 行：首 token = 已提交末 token；后续 = 草案 token
                # （无草案 → 0 哨兵：验证走 fresh 拒绝，垃圾 KV 随回滚释放）
                first = seq.token_at(start)
                if s.num_new_tokens > 1:
                    draft = self._mtp_drafts.get(seq.request_id)
                    if draft is not None:
                        # 2026-11-18 审计 #6(c)：varlen 的验证长度 v ∈ (1, 1+K]
                        # ——草案按 K 发射，必须截断到 num_new_tokens−1，
                        # 否则 input_ids 与 positions/seq_ids 形状失配
                        # （吸收路径 assert 崩 / 显式路径广播错位）。
                        # 负值（n-gram 未命中哨兵）在输入侧映射为 0 ——
                        # 其 KV 是垃圾，验证在哨兵处强拒后随回滚释放。
                        rest = [
                            (t if t >= 0 else 0)
                            for t in list(draft.tokens)[: s.num_new_tokens - 1]
                        ]
                        rest += [0] * (s.num_new_tokens - 1 - len(rest))
                    else:
                        rest = [0] * (s.num_new_tokens - 1)
                else:
                    rest = []
                toks = [first, *rest]
            input_ids.append(torch.tensor(toks, dtype=torch.int64, device=dev))
            positions.append(
                torch.arange(start, start + s.num_new_tokens, dtype=torch.int64, device=dev)
            )
            seq_ids.append(torch.full((s.num_new_tokens,), row, dtype=torch.int64, device=dev))
            segment_lens.append(s.num_new_tokens)
            sample_flags.append((not s.is_prefill) or s.completes_prefill)
            max_blocks = max(max_blocks, len(seq.block_table))
        n_seqs = len(sched_out.scheduled)
        block_tables = torch.zeros(n_seqs, max_blocks, dtype=torch.int64, device=dev)
        for row, s in enumerate(sched_out.scheduled):
            bt = s.seq.block_table
            if bt:
                block_tables[row, : len(bt)] = torch.tensor(bt, dtype=torch.int64, device=dev)
        offsets = []
        acc = 0
        for n in segment_lens:
            offsets.append(acc)
            acc += n
        return ForwardBatch(
            input_ids=torch.cat(input_ids) if input_ids else torch.zeros(0, dtype=torch.int64, device=dev),
            positions=torch.cat(positions) if positions else torch.zeros(0, dtype=torch.int64, device=dev),
            seq_ids=torch.cat(seq_ids) if seq_ids else torch.zeros(0, dtype=torch.int64, device=dev),
            segment_lens=segment_lens,
            block_tables=block_tables,
            sample_flags=sample_flags,
            segment_offsets=offsets,
        )

    # ------------------------------------------------------------------ forward + sample

    def forward(self, batch: ForwardBatch, rope_ensure: bool = True) -> torch.Tensor:
        """rope_ensure=False：引擎已预热 rope 缓冲（LLMEngine.__init__ 调
        _ensure(runtime_max_model_len)）→ 每层免 .item() 同步（审查 #20）。"""
        return self.model(
            batch.input_ids,
            batch.positions,
            batch.seq_ids,
            batch.segment_lens,
            batch.block_tables,
            self.cache,
            use_absorbed=self.use_absorbed,
            rope_ensure=rope_ensure,
        )

    # ------------------------------------------------------------------ SO

    def attach_so_matcher(self, request_id: str, matcher: SOMatcher) -> None:
        self._so_matchers[request_id] = matcher

    def detach_so_matcher(self, request_id: str) -> None:
        self._so_matchers.pop(request_id, None)
        self._so_failed.discard(request_id)

    @property
    def so_failed_requests(self) -> list[str]:
        return list(self._so_failed)

    def _fill_mask_row(self, matcher: SOMatcher, words: list[int]) -> None:
        """terminated → 全开（DeepInfer EOS 后全开语义）。"""
        if matcher.terminated:
            matcher.fill_ones(words)
        else:
            matcher.fill_mask_into(words)

    def _build_plain_so_masks(self, plain_sel: list) -> tuple[object, object] | None:
        """普通采样行的位掩码：行 0 = 全 1（无约束）；SO 行 1..。
        Returns: (so_bitmask GPU int32 [rows, words], row_map int32) 或 None。"""
        import torch as _torch

        so_idx: dict[str, int] = {}
        rows: list[list[int]] = [[-1] * self._so_words]  # 行 0：全 1
        for rid, _scalars, _pos, _golden in plain_sel:
            m = self._so_matchers.get(rid)
            if m is None or m.status == -1:
                continue
            row = [0] * self._so_words
            try:
                self._fill_mask_row(m, row)
            except Exception:  # 失败隔离
                self._so_failed.add(rid)
                m.status = -1
                continue
            so_idx[rid] = len(rows)
            rows.append(row)
        if not so_idx:
            return None
        row_map = _torch.tensor(
            [so_idx.get(rid, 0) for rid, _, _, _ in plain_sel],
            dtype=_torch.int32,
            device=self.device,
        )
        bitmask = _torch.tensor(rows, dtype=_torch.int32, device=self.device)
        return bitmask, row_map

    @property
    def _so_words(self) -> int:
        return (self.cfg.vocab_size + 31) // 32

    def accept_so_committed(self, request_id: str, tokens: list[int]) -> None:
        """post_process 时推进 matcher 真实状态（MTP/普通行统一入口）。

        2026-11-18 审计 B2：检查 accept_token 返回值——False = 已提交
        token 语法非法且状态未推进（掩码门控采样下不应发生，但截断/停机
        边界可能引入）。显式判 failed 而非静默 desync（旧代码会卡住后续
        所有掩码在错误位置）。
        """
        m = self._so_matchers.get(request_id)
        if m is None or m.status == -1:
            return
        try:
            for t in tokens:
                if not m.accept_token(int(t)):
                    _log.warning(
                        "SO %s: committed token %d rejected by grammar → so_failed",
                        request_id, int(t),
                    )
                    self._so_failed.add(request_id)
                    m.status = -1
                    return
            m.status = 2
        except Exception:
            self._so_failed.add(request_id)
            m.status = -1

    @staticmethod
    def decode_batch_meta(n: int, seg_len: int = 1) -> ForwardBatch:
        """纯 decode 批的采样元数据（launch_sample 只读 sample_flags /
        segment_offsets / segment_lens 三个字段；CUDA graph 路径使用）。

        ``seg_len`` = 每 seq 的验证行数（1 = 普通 decode；1+K = 投机验证）。
        """
        return ForwardBatch(
            input_ids=None,  # type: ignore[arg-type]
            positions=None,  # type: ignore[arg-type]
            seq_ids=None,  # type: ignore[arg-type]
            segment_lens=[seg_len] * n,
            block_tables=None,  # type: ignore[arg-type]
            sample_flags=[True] * n,
            segment_offsets=list(range(0, n * seg_len, seg_len)),
        )

    def graph_inputs(
        self, sched_out: SchedulerOutput, seg_len: int
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
        """多 token 图回放的逐行输入（与 prepare_batch 同语义）。

        调用方保证：全部为 decode 行且 ``num_new_tokens == seg_len``。
        与 prepare_batch 的唯一差别是每行被显式展开成 Python 列表
        （图 runner 需要整体写入持久缓冲，而不是拼一个扁平张量）。
        """
        all_tokens: list[list[int]] = []
        all_positions: list[list[int]] = []
        all_blocks: list[list[int]] = []
        for s in sched_out.scheduled:
            assert not s.is_prefill and s.num_new_tokens == seg_len
            seq = s.seq
            start = seq.num_tokens_computed - seg_len
            first = seq.token_at(start)
            rest: list[int] = []
            if seg_len > 1:
                draft = self._mtp_drafts.get(seq.request_id)
                if draft is not None:
                    rest = [
                        (t if t >= 0 else 0) for t in list(draft.tokens)[: seg_len - 1]
                    ]
                rest += [0] * (seg_len - 1 - len(rest))
            all_tokens.append([first, *rest])
            all_positions.append(list(range(start, start + seg_len)))
            all_blocks.append(seq.block_table)
        return all_tokens, all_positions, all_blocks

    def launch_sample(
        self,
        logits: torch.Tensor,
        sched_out: SchedulerOutput,
        batch: ForwardBatch,
    ) -> SampleLaunch | None:
        """采样段：确定性采样 + 异步 D2H（引擎同步序下同一步内 wait 提交）。

        token 的绝对位置 = seq.num_tokens（update 追加前），
        golden 索引 = seq.num_output_tokens（追加前）。
        """
        sel: list[tuple[str, object, int, int]] = []
        rows_idx: list[int] = []
        sel_sched = []  # 与 sel 对齐的 ScheduledSeq（MTP 分流需要）
        for s, flag, off, n in zip(
            sched_out.scheduled,
            batch.sample_flags,
            batch.segment_offsets,
            batch.segment_lens,
            strict=True,
        ):
            if not flag:
                continue
            seq = s.seq
            rows_idx.append(off + n - 1)
            sel.append(
                (
                    seq.request_id,
                    seq.sampling,
                    seq.num_tokens,
                    seq.sampling.golden_at(seq.num_output_tokens),
                )
            )
            sel_sched.append(s)
        if not sel:
            return None
        # ---- MTP 验证行（decode 行且 K>0）：同步验证（正确性优先路径；
        # fused Triton kernel 后置以恢复全异步）----
        mtp_tokens: dict[str, list[int]] = {}
        plain_sel = []
        plain_rows: list[int] = []
        K = self.engine_cfg.scheduler.nextn_draft_tokens
        for (rid, scalars, pos, golden), row_idx, s in zip(sel, rows_idx, sel_sched, strict=True):
            if (not s.is_prefill) and K > 0:
                # 段首的【批内】偏移 = 段末行偏移 + 1 - 段长（审查 #3：此前用
                # 绝对 token 位置切片 logits，批内多行时读错行/越界）
                seg_off = row_idx + 1 - s.num_new_tokens
                committed = self._verify_mtp_seq(logits, s, scalars.seq_seed, seg_off)
                mtp_tokens[rid] = committed
            else:
                plain_sel.append((rid, scalars, pos, golden))
                plain_rows.append(row_idx)
        # ---- 草案发射（下一步 forward 输入）----
        if self.draft_model is not None:
            self._launch_drafts(sched_out, mtp_tokens)
        # ---- 普通行：确定性采样 kernel + 异步 D2H ----
        if plain_sel:
            rows = build_sampling_rows(plain_sel, self.device)
            logits_rows = logits[plain_rows].to(torch.float32).contiguous()
            so = self._build_plain_so_masks(plain_sel)
            if so is not None:
                tokens = self.sampler.sample_tensors(logits_rows, rows, so_bitmask=so[0], so_row_map=so[1])
            else:
                tokens = self.sampler.sample_tensors(logits_rows, rows)
            is_cuda = str(self.device).startswith("cuda")
            pinned = torch.empty(
                tokens.shape, dtype=torch.int32, device="cpu", pin_memory=is_cuda
            )
            pinned.copy_(tokens, non_blocking=is_cuda)
            event = None
            if is_cuda:
                event = torch.cuda.Event()
                event.record()
            return SampleLaunch(
                request_ids=[rid for rid, _, _, _ in plain_sel],
                pinned=pinned,
                event=event,
                sched_out=sched_out,
                tokens_dict=mtp_tokens or None,
            )
        # 全部为 MTP 行：结果已在 CPU
        return SampleLaunch(
            request_ids=[],
            pinned=torch.empty(0, dtype=torch.int32),
            event=None,
            sched_out=sched_out,
            tokens_dict=mtp_tokens or None,
        )

    # ------------------------------------------------------------------ MTP

    def _verify_mtp_seq(
        self, logits: torch.Tensor, s: ScheduledSeq, seq_seed: int, seg_off: int
    ) -> list[int]:
        """单 seq 的 MTP 验证：logits 段 [1+K, V] + 上轮草案 → 提交 token。

        `seg_off` = 该段在**展平批内**的起始偏移（由 launch_sample 传入；
        graph 路径 = decode_batch_meta 的 segment_offsets）。绝对位置 P 由
        seq 状态推导（随机流用），两者职责不同，不可混用（审查 #3 修复）。

        SO 集成（DeepInfer matcher.py:366-376 语义）：行 j 的掩码 = 试探性
        接受 d_0..d_{j-1} 后的状态；bonus 行 = 全接受态；填完回滚全部试探
        （真实状态由 post_process 的 committed 统一推进——见
        accept_so_committed）。掩码在 log_softmax 之前施加于 logits。
        """
        from cascade.model_executor.triton_ops.apply_so_bitmask import apply_token_bitmask
        from cascade.model_executor.triton_ops.common import CASE_SAMPLE, CASE_VERIFY
        from cascade.sampling.mtp_verify import mtp_verify
        from cascade.sampling.rng import derive_uniform

        seq = s.seq
        rows = logits[seg_off : seg_off + s.num_new_tokens].to(torch.float32)
        K_actual = s.num_new_tokens - 1
        draft = self._mtp_drafts.pop(seq.request_id, None)
        P = seq.num_tokens - 1  # 输入首行（已提交末 token）的绝对位置
        dev = logits.device
        sparse_probs: torch.Tensor | None = None
        d_lp: torch.Tensor | None = None
        if draft is not None and K_actual > 0 and len(draft.tokens) >= K_actual:
            # 2026-11-18 审计 #6(d)：varlen 的 v ∈ (1, 1+K] 时草案按前缀
            # 截断到 K_actual——旧代码要求 len == K_actual 精确相等，
            # varlen 接通后前缀草案被整体丢弃（fresh 强拒 → 每步只提交
            # 1 token，MTP 零收益）
            d_list = list(draft.tokens[:K_actual])
            d_tokens = torch.tensor(d_list, dtype=torch.int64, device=dev)
            if draft.logprobs is not None:
                d_lp = draft.logprobs[:K_actual]
            else:
                # 稀疏草案（n-gram）：one-hot 单点分布，不分配 [K, V]
                assert draft.token_probs is not None
                sparse_probs = torch.tensor(
                    draft.token_probs[:K_actual], dtype=torch.float32, device=dev
                )
        else:
            d_tokens = torch.full((K_actual,), -1, dtype=torch.int64, device=dev)
            d_lp = torch.zeros(K_actual, logits.shape[-1], dtype=torch.float32, device=dev)
            d_list = None
        # ---- SO 多步试探掩码 ----
        matcher = self._so_matchers.get(seq.request_id)
        if matcher is not None and matcher.status != -1:
            try:
                words = self._so_words
                masks = [[0] * words for _ in range(s.num_new_tokens)]
                # 2026-11-18 审计 B1/B2 修复：
                # - 行 0（当前语法状态）任何情况都必须填充——K_actual==0
                #   （varlen v=1）时它是唯一行；全零掩码 → 全 -inf →
                #   softmax NaN → _inv_cdf「全零概率行」ValueError →
                #   引擎级 fail_all_inflight（varlen+SO 必触发）。
                # - accept_token 返回 False = 非法且状态未推进：停止试探
                #   （后续草案行在 j 处必然被目标分布拒绝——掩码沿用行 j），
                #   rollback 只按实际推进数回滚——回滚超过实际接受步数
                #   xgrammar 会抛 RuntimeError（旧代码按固定 K 回滚：
                #   fresh 行/首个草案非法时 SO+MTP 第一个 decode 步必炸）。
                # - fresh 行（无草案）不试探推进状态；行 1.. 不会被
                #   mtp_verify 读取（哨兵在 j=0 强制拒绝即返回）。
                self._fill_mask_row(matcher, masks[0])
                if K_actual > 0 and d_list is not None:
                    accepted_probe = 0
                    for j in range(K_actual):
                        if d_list[j] < 0:
                            # n-gram 未命中：哨兵只是前向占位，不是词表 token。
                            # 不得交给 xgrammar（负索引/非法 token 会判死请求）；
                            # 验证必然在首个哨兵处停止，后续试探状态无意义。
                            break
                        if not matcher.accept_token(d_list[j]):
                            for jj in range(j + 1, s.num_new_tokens):
                                masks[jj] = list(masks[j])
                            break
                        accepted_probe += 1
                        if j + 1 < K_actual:
                            self._fill_mask_row(matcher, masks[j + 1])
                    else:
                        self._fill_mask_row(matcher, masks[K_actual])  # bonus 行（全接受态）
                    matcher.rollback(accepted_probe)
                bitmask = torch.tensor(masks, dtype=torch.int32, device=dev)
                row_map = torch.arange(s.num_new_tokens, dtype=torch.int32, device=dev)
                apply_token_bitmask(rows, bitmask, row_map)  # log_softmax 之前
            except Exception:
                self._so_failed.add(seq.request_id)
                matcher.status = -1
        # 与普通采样一致的变换（温度/top-k/top-p）——此前直接 log_softmax
        # 原始 logits，贪心时（eps 温度）普通采样是 one-hot argmax，MTP 的
        # 逆 CDF 在非 one-hot 分布上不等价（MTP ≡ 非 MTP 贪心因此失败）。
        # 用 Sampler._transform 的同一套变换后再取 log。
        from cascade.sampling.sampler import SamplingRows

        n_rows = rows.shape[0]
        scalars = seq.sampling
        temps = torch.full((n_rows,), scalars.temperature, dtype=torch.float32, device=dev)
        top_ps = torch.full((n_rows,), scalars.top_p, dtype=torch.float32, device=dev)
        top_ks = torch.full((n_rows,), scalars.top_k, dtype=torch.int32, device=dev)
        sr = SamplingRows(
            temperatures=temps, top_ps=top_ps, top_ks=top_ks,
            seq_seeds=torch.zeros(n_rows, dtype=torch.int64, device=dev),
            positions=torch.zeros(n_rows, dtype=torch.int64, device=dev),
            goldens=torch.full((n_rows,), -1, dtype=torch.int32, device=dev),
            request_ids=[seq.request_id] * n_rows,
        )
        probs = self.sampler._transform(rows.clone(), sr)  # [n_rows, V] 概率
        # 2026-11-18 审计 B5：top-p/top-k 截断后行和 Z<1——接受比与残差按
        # 未归一 q 计算会系统性偏离目标分布（同 seed 下 MTP 开/关产出
        # 不同分布，违反投机解码的分布保持）。归一化后再取 log；
        # log(0)=-inf 契约保留（零概率列永不命中）。
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-38)
        # log(0) = -inf（合法：exp(-inf)=0，零概率列永不命中——与普通采样
        # 的逆 CDF 契约一致；clamp 会把零概率列变成非零，破坏该契约）
        lp = probs.log()
        accept_u = torch.tensor(
            [derive_uniform(seq_seed, P + j + 1, CASE_VERIFY) for j in range(K_actual)],
            dtype=torch.float32,
        )
        sample_u = torch.tensor(
            [derive_uniform(seq_seed, P + j + 1, CASE_SAMPLE) for j in range(K_actual + 1)],
            dtype=torch.float32,
        )
        res = mtp_verify(lp, d_lp, d_tokens, accept_u, sample_u, draft_token_probs=sparse_probs)
        # 置信度校准 + varlen 接受率回灌（2026-11-18 审计 #6(a)/(e)）：
        # 仅真实草案行——fresh/哨兵行的 accept_probs 恒 [1.0]，回灌会把
        # rates 抬到虚高（varlen 计划系统性乐观）、污染校准器 EMA。
        # 稀疏草案（n-gram）不喂校准器（p_top1 恒 1.0，无信息量）；
        # 全哨兵（本轮无命中）也不回灌，避免把 varlen 率抬回 1.0。
        if d_list is not None and any(t >= 0 for t in d_list):
            self._mtp_accept_feed[seq.request_id] = list(res.accept_probs)
            if d_lp is not None and draft is not None:
                self.calibrator.update_batch(
                    draft.p_top1[: len(res.accept_probs)], res.accept_probs
                )
        return res.committed

    def drain_mtp_accept_feed(self) -> list[tuple[str, list[float]]]:
        """引擎 step 消费的接受率回灌（→ scheduler.update_mtp_accept）。"""
        items = list(self._mtp_accept_feed.items())
        self._mtp_accept_feed.clear()
        return items

    def has_usable_draft(self, request_id: str) -> bool:
        """该序列下一步是否有真实草案 token（供调度器决定 decode 行长度）。

        无草案（尚未发射/被抢占）或稀疏 n-gram 全哨兵 ⇒ False，调度 1 token；
        全量 MTP 分布（logprobs 非 None）草案恒为真实 token ⇒ True。
        """
        draft = self._mtp_drafts.get(request_id)
        if draft is None:
            return False
        if draft.logprobs is not None:
            return True
        return any(t >= 0 for t in draft.tokens)

    def _launch_drafts(self, sched_out: SchedulerOutput, mtp_tokens: dict[str, list[int]]) -> None:
        """为下一步发射草案：输入 = 本步提交的末 token（同步验证模式下
        已在 CPU）。prefill 收尾的 seq 首个 decode 步无草案（fresh 行）。

        草案模型两类：
        - 全量分布（MTP nextn）→ DraftInfo.logprobs [K, V]
        - 稀疏分布（n-gram）→ DraftInfo.token_probs [K]（需要序列上下文：
          prompt‖已生成‖本步已提交——无状态实现，抢占/重算后无需清理）
        """
        new_drafts: dict[str, DraftInfo] = {}
        K = self.engine_cfg.scheduler.nextn_draft_tokens
        dev = self.device
        targets: list[tuple[str, object, list[int], int]] = []
        for s in sched_out.scheduled:
            if s.is_prefill:
                continue
            committed = mtp_tokens.get(s.seq.request_id)
            if not committed:
                continue  # 验证未产出（不应发生）或本轮无该 seq 结果
            targets.append((s.seq.request_id, s.seq, committed, s.num_new_tokens))
        if not targets:
            self._mtp_drafts = {}  # 旧条目整体淘汰（含已结束/被抢占 seq）
            return
        last_tokens = [c[-1] for _, _, c, _ in targets]
        start_positions = [seq.num_tokens - 1 + len(c) for _, seq, c, _ in targets]
        # 时序契约：本函数在 update_from_output 之前调用（launch_sample 内），
        # seq.output_token_ids 尚未包含 committed；一旦把草案发射移到 commit
        # 之后，committed 会被重复计入，n-gram 后缀匹配整体偏移一位。
        # 步前不变式：computed == num_tokens - 1（末 token 尚未算 KV）；
        # schedule 已乐观推进 num_new，故当前应为 num_tokens - 1 + num_new。
        for rid, seq, _committed, num_new in targets:
            assert seq.num_tokens_computed == seq.num_tokens - 1 + num_new, (
                f"{rid}: 草案发射时序异常（computed={seq.num_tokens_computed} "
                f"!= num_tokens={seq.num_tokens} - 1 + num_new={num_new}）"
            )
        contexts = [
            list(seq.prompt_token_ids) + list(seq.output_token_ids) + list(c)
            for _, seq, c, _ in targets
        ]
        tokens, logprobs, p_top1 = self.draft_model.draft_tokens(
            last_hidden=None,
            last_token=torch.tensor(last_tokens, dtype=torch.int64, device=dev),
            start_positions=torch.tensor(start_positions, dtype=torch.int64, device=dev),
            k=K,
            context_tokens=contexts,
            request_ids=[rid for rid, _, _, _ in targets],
        )
        for i, (rid, _seq, _committed, _num_new) in enumerate(targets):
            if logprobs is None:
                # 稀疏草案：tokens/probs 为 Python 列表（-1 哨兵 = 未命中）
                probs = [float(x) for x in p_top1[i]]
                new_drafts[rid] = DraftInfo(
                    tokens=[int(t) for t in tokens[i]],
                    logprobs=None,
                    p_top1=probs,
                    token_probs=probs,
                )
            else:
                new_drafts[rid] = DraftInfo(
                    tokens=[int(t) for t in tokens[i].tolist()],
                    logprobs=logprobs[i],
                    p_top1=[float(x) for x in p_top1[i].tolist()],
                )
        self._mtp_drafts = new_drafts  # 旧条目整体淘汰（含已结束/被抢占 seq）


__all__ = ["ModelRunner", "ForwardBatch", "SampleLaunch"]
