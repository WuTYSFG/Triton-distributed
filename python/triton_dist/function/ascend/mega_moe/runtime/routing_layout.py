# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side route permutations, expert-major maps and GEMM tile layouts."""

import os

import torch
import torch.distributed as dist

from triton_dist.function.ascend.mega_moe.runtime.device import (
    device_str,
    device_utils,
    saved_device_id,
)


def all_gather_list(tensor, group):
    """All-gather a one-dimensional tensor into per-rank copies."""
    output = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(output, tensor, group=group)
    return output


def _arrival_to_slot_permutation(receive_counts_by_source_expert, slot_starts,
                                 *, total=None):
    'Map the source-major arrival buffer onto ``(slot, source)`` row order.'
    counts = receive_counts_by_source_expert
    source_totals = counts.sum(dim=1)
    source_starts = source_totals.cumsum(dim=0) - source_totals
    within_source = counts.cumsum(dim=1) - counts
    within_slot = counts.cumsum(dim=0) - counts
    arrival_start = (source_starts.unsqueeze(1) + within_source).reshape(-1)
    sorted_start = (slot_starts.unsqueeze(0) + within_slot).reshape(-1)
    group_sizes = counts.reshape(-1)

    if total is None:
        total = int(group_sizes.sum().item())
    else:
        total = int(total)
    permutation = torch.empty(total, dtype=torch.int64, device=counts.device)
    if total:
        group_ids = torch.repeat_interleave(
            torch.arange(group_sizes.numel(), device=counts.device),
            group_sizes, output_size=total,
        )
        group_base = group_sizes.cumsum(dim=0) - group_sizes
        lane_offsets = (
            torch.arange(total, device=counts.device) - group_base[group_ids]
        )
        permutation[sorted_start[group_ids] + lane_offsets] = (
            arrival_start[group_ids] + lane_offsets
        )
    return permutation


def _dispatch_static_maps(saved):
    """Build and cache the gradient-independent dispatch maps."""
    cache = saved.get("_dispatch_cache")
    if cache is not None:
        return cache
    if saved.get("use_moonep"):
        return _dispatch_static_maps_moonep(saved)
    device = device_str(saved_device_id(saved))
    pe = saved["ep_rank"]
    world = saved["world_size"]
    hidden = saved["hidden_dim"]
    ep_group = saved["ep_group"]
    total_send = saved["total_send"]

    experts_per_rank = saved["experts_per_rank"]
    flat = saved["selected_experts"].to(torch.int64).to(device).reshape(-1)
    send_counts_re = torch.bincount(
        flat, minlength=world * experts_per_rank
    ).to(torch.int32).reshape(world, experts_per_rank)
    all_send_e = torch.stack(
        all_gather_list(send_counts_re.reshape(-1), ep_group)
    ).reshape(world, world, experts_per_rank)
    recv_counts_re = all_send_e[:, pe, :]
    recv_per_expert = recv_counts_re.sum(0).to(torch.int32)
    recv_expert_offs = torch.zeros(
        experts_per_rank + 1, dtype=torch.int32, device=device
    )
    recv_expert_offs[1:] = recv_per_expert.cumsum(0).to(torch.int32)
    fwd_send = saved.get("forward_send_route")
    if fwd_send is not None:
        bwd_expert_sort = fwd_send.to(device, torch.int32).contiguous()
    else:
        bwd_expert_sort = torch.argsort(
            flat.to(torch.float32), stable=True
        ).to(torch.int32)
    send_counts_flat = send_counts_re.reshape(-1)
    send_bucket_starts = torch.zeros(
        world * experts_per_rank + 1, dtype=torch.int32, device=device
    )
    send_bucket_starts[1:] = send_counts_flat.cumsum(0).to(torch.int32)
    dst_total = all_send_e.sum(0)
    expert_base = torch.zeros_like(dst_total)
    expert_base[:, 1:] = dst_total.cumsum(1)[:, :-1]
    source_prefix = (
        all_send_e[:pe].sum(0).to(torch.int32)
        if pe > 0
        else torch.zeros(world, experts_per_rank, dtype=torch.int32, device=device)
    )
    send_bucket_dst_starts = (
        expert_base.to(torch.int32) + source_prefix
    ).reshape(-1).contiguous()

    assert int(send_counts_re.sum().item()) == total_send, (
        f"send_counts_re sum {send_counts_re.sum().item()} != total_send {total_send}"
    )
    assert int(recv_per_expert.sum().item()) == saved["total_recv"], (
        f"recv_per_expert sum {recv_per_expert.sum().item()} != total_recv "
        f"{saved['total_recv']}"
    )

    local_max = torch.tensor(
        [int(send_counts_re.max().item())], dtype=torch.int64, device=device
    )
    dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=ep_group)
    global_max_bwd_tiles = max(1, (int(local_max.item()) + 63) // 64)
    cache = dict(
        M=saved["M"], N=saved["ffn_dim"], K=hidden, E=experts_per_rank,
        fc2=saved["fc2"],
        total_send=total_send, H=hidden, total_recv=saved["total_recv"],
        send_counts_re=send_counts_flat.contiguous(),
        send_bucket_starts=send_bucket_starts,
        send_bucket_dst_starts=send_bucket_dst_starts,
        recv_per_expert=recv_per_expert,
        recv_expert_offs=recv_expert_offs,
        bwd_expert_sort=bwd_expert_sort,
        recv_counts_re=recv_counts_re.contiguous(),
        max_bwd_tiles=global_max_bwd_tiles,
    )
    saved["_dispatch_cache"] = cache
    return cache


def _dispatch_static_maps_moonep(saved):
    """Build physical-slot dispatch maps from the saved MoonEP plan."""
    device = device_str(saved_device_id(saved))
    ep_group = saved["ep_group"]
    physical_experts = int(saved["physical_experts_per_rank"])
    send_counts = saved["plan_send_counts_by_rank_expert"].to(device)
    tiles_hint = saved.get("max_bwd_tiles_hint")
    if tiles_hint is not None and os.environ.get("MOE_MEGA_TILES_HINT", "1") == "1":
        global_max_tiles = max(1, int(tiles_hint))
    else:
        local_max = torch.tensor(
            [int(send_counts.max().item())], dtype=torch.int64, device=device
        )
        dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=ep_group)
        global_max_rows = int(local_max.item())
        global_max_tiles = max(1, (global_max_rows + 63) // 64)
    cache = dict(
        M=saved["M"], N=saved["ffn_dim"], K=saved["hidden_dim"], E=physical_experts,
        fc2=saved["fc2"].contiguous(),
        replica_fc2=saved["replica_down"].contiguous(),
        home_experts=int(saved["home_experts_per_rank"]),
        active_experts=int(saved["active_physical_experts_per_rank"]),
        use_moonep=True,
        total_send=saved["total_send"], H=saved["hidden_dim"],
        total_recv=saved["total_recv"],
        send_counts_re=send_counts.reshape(-1).contiguous(),
        send_bucket_starts=saved["plan_send_bucket_starts"].to(device).contiguous(),
        send_bucket_dst_starts=(
            saved["plan_send_bucket_dst_starts"].to(device).contiguous()
        ),
        recv_per_expert=saved["expert_counts"].to(device).contiguous(),
        recv_expert_offs=saved["plan_received_expert_offsets"].to(device).contiguous(),
        bwd_expert_sort=saved["sort_idxs"].to(device).contiguous(),
        recv_counts_re=saved["plan_recv_counts_by_source_expert"].to(device).contiguous(),
        max_bwd_tiles=global_max_tiles,
    )
    saved["_dispatch_cache"] = cache
    return cache


def _prepare_dispatch_fc2_bwd(saved, dy):
    """Attach unexpanded token gradients to the cached dispatch layout."""
    prepared = dict(_dispatch_static_maps(saved))
    prepared["gco"] = dy
    return prepared


def _dispatch_gemm_tile():
    """Return the configured FC2 input-gradient GEMM tile."""
    return (
        int(os.environ.get("MOE_DISPATCH_GEMM_BM", "128")),
        int(os.environ.get("MOE_DISPATCH_GEMM_BN", "256")),
        int(os.environ.get("MOE_DISPATCH_GEMM_BK", "128")),
    )


def resolve_combine_gemm_bm():
    """Return the combine GEMM row tile used by forward planning and backward."""
    try:
        l0c_128k = str(device_utils().get_arch()).startswith("Ascend910")
    except Exception:
        l0c_128k = False
    value = int(os.environ.get(
        "MOE_COMBINE_GEMM_BM", "128" if l0c_128k else "256"
    ))
    if value <= 0:
        raise ValueError("MOE_COMBINE_GEMM_BM must be a positive integer")
    return value


def _combine_gemm_tile():
    """Return the configured combine GEMM tile and pipeline depth."""
    return (
        int(os.environ.get("MOE_COMBINE_GEMM_BM", "128")),
        int(os.environ.get("MOE_COMBINE_GEMM_BN", "256")),
        int(os.environ.get("MOE_COMBINE_GEMM_BK", "128")),
        int(os.environ.get("MOE_COMBINE_GEMM_NS", "2")),
    )


def _gemm_tile_maps(saved, block_m):
    """Build expert, row-offset and row-count tables for combine GEMM tiles."""
    cache_key = f"_combine_gemm_tiles_{block_m}"
    cached = saved.get(cache_key)
    if cached is not None:
        return cached
    device = device_str(saved_device_id(saved))
    counts = saved["expert_counts"].to(device)
    experts_per_rank = counts.shape[0]
    home_experts = (
        int(saved["home_experts_per_rank"])
        if saved.get("use_moonep")
        else experts_per_rank
    )
    tiles_per_expert = (counts.to(torch.int64) + block_m - 1) // block_m
    cum_tiles = torch.zeros(
        experts_per_rank + 1, dtype=torch.int64, device=device
    )
    cum_tiles[1:] = tiles_per_expert.cumsum(0)
    hint = saved.get("tiles_pair_hint")
    pair = (
        (int(hint[1]), int(hint[2]))
        if hint is not None and int(hint[0]) == block_m
        else None
    )
    if pair is None:
        drained = torch.cat((
            tiles_per_expert.sum().reshape(1),
            cum_tiles[home_experts].reshape(1),
        )).tolist()
        pair = (int(drained[0]), int(drained[1]))
    tiles_total = pair[0]
    tile_expert = torch.repeat_interleave(
        torch.arange(experts_per_rank, dtype=torch.int64, device=device),
        tiles_per_expert,
        output_size=tiles_total,
    )
    chunk = (
        torch.arange(tiles_total, dtype=torch.int64, device=device)
        - cum_tiles[tile_expert]
    )
    row_cum = saved["split_size_cum_per_expert"].to(device).to(torch.int64)
    row0 = row_cum[tile_expert] + chunk * block_m
    rows = torch.clamp(
        counts.to(torch.int64)[tile_expert] - chunk * block_m,
        min=0,
        max=block_m,
    ).to(torch.int32)
    cached = dict(
        tile_expert=tile_expert.to(torch.int32).contiguous(),
        tile_row0=row0.to(torch.int32).contiguous(),
        tile_rows=rows.contiguous(),
        num_tiles_m=tiles_total,
        tile_home_bound=int(pair[1]),
    )
    saved[cache_key] = cached
    return cached


def _combine_snapshot_maps(saved):
    """Expose the current layer's saved route segments to fused backward."""
    weight = saved["fc1_combined"]
    replica = saved["replica_gate_up"].transpose(1, 2)
    hidden = saved["hidden_dim"]
    return dict(
        weight=weight, replica_weight=replica,
        home_experts=int(saved["home_experts_per_rank"]),
        expert_counts=saved["expert_counts"],
        split_size_cum_per_expert=saved["split_size_cum_per_expert"],
        inv_sort=saved["inv_sort"],
        write_rank_by_src=saved["bwd_recv_seg_starts"],
        write_off_by_src=saved["bwd_return_dst_starts"],
        recv_seg_starts=saved["bwd_recv_seg_starts"],
        return_dst_starts=saved["bwd_return_dst_starts"],
        M=saved["M"], N=hidden, K=weight.shape[1],
        E=int(saved["physical_experts_per_rank"]),
        H=hidden, B=saved["batch_size"], topk=saved["topk"],
        we=weight.stride(0), wk=weight.stride(1), wn=weight.stride(2),
        rwe=replica.stride(0), rwk=replica.stride(1), rwn=replica.stride(2),
        stride_om=hidden, stride_on=1,
    )


def _allocate_snapshot_gemm_tiles(saved, block_m):
    """Allocate tile arrays filled by the fused kernel before their consumers."""
    hint = saved.get("tiles_pair_hint")
    if hint is None or int(hint[0]) != block_m:
        return _gemm_tile_maps(saved, block_m)
    total, home = int(hint[1]), int(hint[2])
    storage = torch.empty(
        (3, max(1, total)),
        dtype=torch.int32,
        device=saved["expert_counts"].device,
    )
    return dict(
        tile_expert=storage[0], tile_row0=storage[1], tile_rows=storage[2],
        num_tiles_m=total, tile_home_bound=home, build_in_kernel=True,
    )


def _combine_static_maps(saved):
    """Build and cache gradient-independent combine push maps."""
    cache = saved.get("_combine_cache")
    if cache is not None:
        return cache
    device = device_str(saved_device_id(saved))
    pe = saved["ep_rank"]
    world = saved["world_size"]
    hidden = saved["hidden_dim"]
    ep_group = saved["ep_group"]
    rows = saved["M"]

    plan_all = saved.get("plan_all_send_counts")
    if plan_all is not None:
        all_send = plan_all.view(world, world, -1).sum(dim=-1)
    else:
        send_t = torch.tensor(
            saved["splits_send_list"], dtype=torch.int64, device=device
        )
        all_send = torch.stack(all_gather_list(send_t, ep_group))
    send_cum = torch.zeros_like(all_send)
    send_cum[:, 1:] = all_send[:, :-1].cumsum(dim=1)

    splits_recv = saved.get("splits_recv_dev")
    recv_t = (
        splits_recv.to(device).to(torch.int64)
        if splits_recv is not None
        else torch.tensor(saved["splits_recv_list"], dtype=torch.int64, device=device)
    )
    write_rank = torch.repeat_interleave(
        torch.arange(world, dtype=torch.int32, device=device),
        recv_t,
        output_size=rows,
    )
    seg_start = torch.zeros(world, dtype=torch.int64, device=device)
    seg_start[1:] = recv_t[:-1].cumsum(0)
    within = (
        torch.arange(rows, dtype=torch.int64, device=device)
        - torch.repeat_interleave(seg_start, recv_t, output_size=rows)
    )
    base_per_dest = send_cum[:, pe].to(torch.int64)
    write_off = base_per_dest[write_rank.to(torch.int64)] + within

    inv_local = saved["inv_local"].to(torch.int64).to(device).contiguous()
    inv_sort = saved["inv_sort"].to(torch.int64).to(device).contiguous()
    local_sort = saved.get("local_sort_idxs")
    local_sort_idxs = (
        local_sort.to(torch.int64).to(device).contiguous()
        if local_sort is not None else inv_local.argsort()
    )
    write_rank_by_src = write_rank[local_sort_idxs].contiguous()
    write_off_by_src = write_off[local_sort_idxs].contiguous()

    block_size_n = 128
    num_tn = (hidden + block_size_n - 1) // block_size_n
    fc1_combined = saved["fc1_combined"]
    if saved.get("use_moonep"):
        home_experts = int(saved["home_experts_per_rank"])
        experts_total = int(saved["physical_experts_per_rank"])
        replica_weight = saved["replica_gate_up"].transpose(1, 2)
    else:
        home_experts = saved["experts_per_rank"]
        experts_total = saved["experts_per_rank"]
        replica_weight = fc1_combined
    cache = dict(
        weight=fc1_combined, replica_weight=replica_weight,
        home_experts=home_experts,
        expert_counts=saved["expert_counts"].to(device),
        M=rows, N=hidden, K=fc1_combined.shape[1], E=experts_total,
        num_tn=num_tn,
        inv_sort=inv_sort,
        write_rank_by_src=write_rank_by_src,
        write_off_by_src=write_off_by_src,
        split_size_cum_per_expert=saved["split_size_cum_per_expert"].to(device),
        H=hidden, B=saved["batch_size"], topk=saved["topk"],
        we=fc1_combined.stride(0), wk=fc1_combined.stride(1),
        wn=fc1_combined.stride(2),
        rwe=replica_weight.stride(0), rwk=replica_weight.stride(1),
        rwn=replica_weight.stride(2),
        stride_om=hidden, stride_on=1,
    )
    saved["_combine_cache"] = cache
    return cache


def _push_block():
    """Return the vector transport chunk width for combine push and reduce."""
    return int(os.environ.get("MOE_COMBINE_PUSH_BN", "4096"))
