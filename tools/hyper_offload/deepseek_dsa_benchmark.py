"""Standalone DeepSeek-DSA-style sparse MoE HyperOffload benchmark.

This is a deliberately small, executable crop of the public DeepSeek-V3.2
shape: routed MoE blocks and DeepSeek Sparse Attention's fixed ``index_topk``
are retained while depth and width are reduced for an A2 validation run.  The
attention top-k is a model invariant and is intentionally not a CLI option.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # noqa: F401  # registers the Ascend backend
from hyper_offload import (
    OffloadConfig,
    OffloadSession,
    SavedTensorSession,
    calibrate_bandwidth,
    skip_offload,
)
from hyper_offload.ir.schedule import ResidencyActionType
from torch import nn
from torch.utils.checkpoint import checkpoint

INDEX_TOPK = 2048


class SparseAttention(nn.Module):
    """Causal sparse attention with the fixed DeepSeek index top-k."""

    def __init__(self, hidden: int, heads: int):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)

    @skip_offload
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, hidden = x.shape
        q, k, v = self.qkv(x).view(batch, seq, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = (item.permute(0, 2, 1, 3).contiguous() for item in (q, k, v))
        # DSA keeps a fixed index top-k.  The benchmark enforces seq >= 2048,
        # so this is never silently reduced for a shorter test sequence.
        if seq < INDEX_TOPK:
            raise ValueError(f"sequence length must be >= fixed index_topk={INDEX_TOPK}")
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
        indices = scores.topk(INDEX_TOPK, dim=-1, largest=True, sorted=False).indices
        selected_scores = torch.gather(scores, -1, indices)
        weights = F.softmax(selected_scores, dim=-1)
        # Accumulate fixed top-k values in blocks.  This keeps the benchmark's
        # sparse attention semantics while avoiding a materialized
        # [batch, heads, query, topk, head_dim] temporary at once.
        query_block = 256
        key_block = 256
        output_blocks = []
        values = v.unsqueeze(2)
        for query_start in range(0, seq, query_block):
            query_end = query_start + query_block
            block_size = query_end - query_start
            block_output = torch.zeros(
                batch, self.heads, block_size, self.head_dim,
                dtype=v.dtype, device=v.device,
            )
            value_view = values.expand(-1, -1, block_size, -1, -1)
            for key_start in range(0, INDEX_TOPK, key_block):
                key_end = key_start + key_block
                block_indices = indices[:, :, query_start:query_end, key_start:key_end]
                gathered = torch.gather(
                    value_view, 3,
                    block_indices.unsqueeze(-1).expand(-1, -1, -1, -1, self.head_dim),
                )
                block_output = block_output + (
                    weights[:, :, query_start:query_end, key_start:key_end].unsqueeze(-1)
                    * gathered
                ).sum(dim=3)
            output_blocks.append(block_output)
        output = torch.cat(output_blocks, dim=2)
        return self.proj(output.transpose(1, 2).reshape(batch, seq, hidden))


class Expert(nn.Module):
    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.up = nn.Linear(hidden, ffn, bias=False)
        self.down = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.up(x)))


class SparseMoE(nn.Module):
    def __init__(self, hidden: int, ffn: int, experts: int, router_topk: int):
        super().__init__()
        self.router = nn.Linear(hidden, experts, bias=False)
        self.experts = nn.ModuleList(Expert(hidden, ffn) for _ in range(experts))
        self.router_topk = router_topk

    @skip_offload
    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        scores = self.router(flat)
        weights, routes = scores.softmax(-1).topk(self.router_topk, dim=-1)
        # Keep routing sparse while retaining fixed tensor shapes.  Dynamic
        # ``nonzero`` token compaction makes the operator output structure
        # depend on updated router weights and cannot be replayed safely.
        route_weights = torch.zeros_like(scores).scatter(1, routes, weights)
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            output = output + expert(flat) * route_weights[:, expert_id].unsqueeze(-1)
        return output.reshape(shape)


class DecoderLayer(nn.Module):
    def __init__(self, hidden: int, heads: int, ffn: int, experts: int, router_topk: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = SparseAttention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden)
        self.moe = SparseMoE(hidden, ffn, experts, router_topk)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.moe(self.norm2(x))


class DeepSeekDSACrop(nn.Module):
    def __init__(self, vocab: int, hidden: int, heads: int, ffn: int, layers: int,
                 experts: int, router_topk: int, checkpoint_layers: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            DecoderLayer(hidden, heads, ffn, experts, router_topk) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.checkpoint_layers = checkpoint_layers

    def forward(self, tokens):
        x = self.embedding(tokens)
        for index, layer in enumerate(self.layers):
            if index < self.checkpoint_layers:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.lm_head(self.norm(x))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--router-topk", type=int, default=2)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--checkpoint-layers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=1)
    offload = parser.add_mutually_exclusive_group()
    offload.add_argument("--hyper-offload", action="store_true")
    offload.add_argument("--saved-tensors", action="store_true")
    parser.add_argument("--min-packet-mb", type=int, default=32)
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--device-mb", type=int, default=0)
    parser.add_argument("--host-mb", type=int, default=32768)
    parser.add_argument("--reserve-mb", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("require 0 <= warmup-steps < steps")
    if not 0 <= args.checkpoint_layers <= args.layers:
        parser.error("require 0 <= checkpoint-layers <= layers")
    return args


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    device = torch.device("npu", local_rank)
    # Create the communicator before training fills HBM. Preallocate the
    # reporting buffers so an OOM can be reported without another allocation.
    status = torch.ones(2, device=device, dtype=torch.int32)
    local_peak = torch.zeros(1, device=device, dtype=torch.float32)
    max_elapsed = torch.zeros(args.steps - args.warmup_steps, device=device, dtype=torch.float32)
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_elapsed, op=dist.ReduceOp.MAX)
    torch.npu.synchronize()
    torch.manual_seed(1234)
    model = DeepSeekDSACrop(
        args.vocab, args.hidden, args.heads, args.ffn, args.layers,
        args.experts, args.router_topk, args.checkpoint_layers,
    ).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tokens = torch.randint(args.vocab, (args.batch, args.seq), device=device)
    targets = torch.roll(tokens, shifts=-1, dims=-1)
    reserve = torch.empty(args.reserve_mb * 1024**2 // 2, dtype=torch.bfloat16, device=device)
    if reserve.numel():
        reserve.fill_(0)
    session = None
    profile = calibrate_bandwidth() if args.calibrate or args.saved_tensors else None
    if args.hyper_offload or args.saved_tensors:
        config = OffloadConfig(
            max_resident_activation_mb=args.device_mb,
            max_offload_activation_mb=args.host_mb,
            fast_replay=not args.saved_tensors,
            transfer_profile=profile,
        )
        if args.saved_tensors:
            session = SavedTensorSession(config, min_bytes=args.min_packet_mb * 1024**2)
            session.prefetch_enabled = not args.no_prefetch
        else:
            session = OffloadSession(config)
    elapsed = []
    losses = []
    transfers = None
    oom = None
    try:
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            torch.npu.synchronize()
            start = time.perf_counter()
            if session is None:
                logits = model(tokens)
                loss = F.cross_entropy(logits.reshape(-1, args.vocab).float(), targets.reshape(-1))
                loss.backward()
            else:
                with session:
                    logits = model(tokens)
                    loss = F.cross_entropy(logits.reshape(-1, args.vocab).float(), targets.reshape(-1))
                    loss.backward()
            optimizer.step()
            torch.npu.synchronize()
            if step >= args.warmup_steps:
                elapsed.append(time.perf_counter() - start)
                losses.append(float(loss.detach()))
            if dist.get_rank() == 0:
                print(f"step={step + 1} time_s={time.perf_counter() - start:.4f}", flush=True)
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            oom = str(error).splitlines()[0]
        else:
            raise
    finally:
        del reserve
        if session is not None:
            if isinstance(session, SavedTensorSession):
                transfers = dict(session.stats, host_pool_bytes=session.pool.total_allocated)
            elif session.mode == "replay":
                schedule = session.executor._schedule
                transfers = {
                    "scheduled_d2h_per_replay": sum(
                        action.kind == ResidencyActionType.COPY_D2H
                        for actions in schedule.post.values() for action in actions
                    ),
                    "scheduled_h2d_per_replay": sum(
                        action.kind == ResidencyActionType.COPY_H2D
                        for actions in schedule.pre.values() for action in actions
                    ),
                    "host_pool_bytes": session.residency_manager._host_pool.total_allocated,
                }
            session.close()
    local_peak.fill_(torch.npu.max_memory_allocated())
    dist.all_reduce(local_peak, op=dist.ReduceOp.MAX)
    # Keep rank-zero samples for comparison with the old script; report the
    # slowest rank per step separately. Never reduce unequal-length samples.
    status.copy_(torch.tensor([len(elapsed), int(oom is None)], dtype=torch.int32))
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    common, successful = status.tolist()
    if not successful and oom is None:
        oom = "out of memory on another rank"
    if common:
        max_elapsed[:common].copy_(torch.tensor(elapsed[:common], dtype=torch.float32))
        dist.all_reduce(max_elapsed, op=dist.ReduceOp.MAX)
    max_elapsed = max_elapsed[:common]
    result = {
        "config": vars(args), "losses": losses, "rank_zero_transfers": transfers,
        "transfer_samples": profile.samples if profile else None,
        "max_rank_elapsed_s": max_elapsed.tolist(),
        "max_rank_mean_s": max_elapsed.mean().item() if common and successful else None,
        "rank": dist.get_rank(), "world_size": dist.get_world_size(), "index_topk": INDEX_TOPK,
        "hyper_offload": args.hyper_offload, "checkpoint_layers": args.checkpoint_layers,
        "elapsed_s": elapsed, "mean_s": sum(elapsed) / len(elapsed) if elapsed else None,
        "peak_allocated_mib": float(local_peak.item() / 2**20), "oom": oom,
    }
    if dist.get_rank() == 0:
        print(json.dumps(result, sort_keys=True), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
