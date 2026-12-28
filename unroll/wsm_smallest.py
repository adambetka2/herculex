"""The wsm network in the least card memory, with group norms run group by group and layer norms in slabs."""

import torch
from torch.nn import functional as F

SLAB = 32
CL = torch.channels_last_3d


def _work_format(device):
    return (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else torch.float32
    )


def _slabs(n):
    return [slice(i, min(i + SLAB, n)) for i in range(0, n, SLAB)]


def _groups(norm, x):
    if not x.is_cuda and not x.is_contiguous():
        return [slice(0, norm.num_channels)]
    step = norm.num_channels // norm.num_groups
    return [slice(i, i + step) for i in range(0, norm.num_channels, step)]


def _group_norm(norm, x, g):
    groups = (g.stop - g.start) * norm.num_groups // norm.num_channels
    return F.group_norm(x[:, g], groups, norm.weight[g], norm.bias[g], norm.eps)


def _norm_silu(norm, x, kind=None, skip=None):
    out = None
    for g in _groups(norm, x):
        y = _group_norm(norm, x, g)
        if skip is not None:
            y = y + skip[:, g]
        if out is None:
            kind = kind or y.dtype
            out = x if x.dtype == kind else torch.empty_like(x, dtype=kind)
        out[:, g] = F.silu(y, inplace=True)
        del y
    return out


def _reduce(seq, x, kind):
    return _norm_silu(seq[1], seq[0](x), kind)


class _Parked:
    def __init__(self, on):
        self.on = on

    def out(self, x, on=False):
        return x.cpu() if (self.on or on) and x.is_cuda else x

    def back(self, x, device):
        return x.to(device) if x.device != device else x


def _block(b, held, kind, final, park):
    x = held.pop()
    device = x.device
    identity = isinstance(b.skip, torch.nn.Identity)
    y = b.first(x)
    keep = park.out(x)
    del x
    y = _norm_silu(b.norm_first, y, kind)
    y = b.second(y)
    if identity:
        skip = park.back(keep, device)
    else:
        y = park.out(y)
        x = park.back(keep, device)
        skip = b.skip(x)
        keep = park.out(x) if keep is not x else keep
        del x
        y = park.back(y, device)
    return _norm_silu(b.norm_second, y, final, skip), keep


def _layer_norm(mod, x):
    return mod.norm(x)


def _down_projection(net, x, kind, park):
    size = x.shape[2]
    stem = net.stem.convs[0]
    first, second = net.stages[0].blocks[0], net.stages[1].blocks[0]
    raw = stem.conv(x)
    shape = raw.shape

    def stem_out(raw, s):
        return F.relu(_layer_norm(stem, raw[:, :, s]), inplace=True)

    y = torch.empty(shape, dtype=kind, device=x.device, memory_format=CL)
    for s in _slabs(size):
        y[:, :, s] = stem_out(raw, s)
    y = first.conv1.conv(y)
    y = y if y.dtype == kind else y.to(kind)
    z = torch.empty(shape, dtype=kind, device=x.device, memory_format=CL)
    for s in _slabs(size):
        z[:, :, s] = F.relu(_layer_norm(first.conv1, y[:, :, s]), inplace=True)
    del y
    z = first.conv2.conv(z)
    full = torch.empty(shape, dtype=torch.float32, device=x.device, memory_format=CL)
    for s in _slabs(size):
        t = _layer_norm(first.conv2, z[:, :, s])
        t += stem_out(raw, s)
        full[:, :, s] = F.relu(t, inplace=True)
        del t
    del z, raw
    pooled = second.skip[0](full)
    full = full.to(kind)
    y = F.relu(second.conv2(second.conv1(full)) + second.skip[1](pooled), inplace=True)
    del pooled
    for b in net.stages[1].blocks[1:]:
        y = b(y)
    skips = [park.out(full), y]
    del full
    for stage in net.stages[2:]:
        y = stage(y)
        skips.append(y)
    return net.final_proj(y), skips[:-1]


def _backbone(net, x, kind, park):
    tok, skips = _down_projection(net.down_projection, x, kind, park)
    b, c, d, h, w = tok.shape
    seq = tok.flatten(2).transpose(1, 2)
    prefix = torch.cat((net.cls_token, net.reg_token), dim=1).expand(b, -1, -1).to(seq.dtype)
    seq = torch.cat((prefix, seq), dim=1)
    for blk in net.blocks:
        seq = blk(seq, (d, h, w))
        blk.rope_embed._cache.clear()
    return net.norm(seq[:, 5:]).transpose(1, 2).reshape(b, c, d, h, w), skips


def _features(model, ct):
    x = ct.float()
    if x.ndim == 4:
        x = x[:, None]
    kind = _work_format(x.device)
    park = _Parked(kind == torch.float32)
    x = (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True).clamp(min=1.0)
    if x.is_cuda:
        x = x.contiguous(memory_format=CL)
    tokens, skips = _backbone(model.atlas.backbone, x, kind, park)
    if x.is_cuda:
        tokens = tokens.contiguous(memory_format=CL)
        skips = [s.contiguous(memory_format=CL) for s in skips]
    tokens = model.token_refine(tokens)
    d = model.atlas.decoder
    y = d.bottom(d.tokens(tokens))
    y = d.block2(torch.cat((d.up2(y), d.skip2(skips.pop())), 1))
    y = d.block1(torch.cat((d.up1(y), d.skip1(skips.pop())), 1))

    size = x.shape[2:]
    order = CL if x.is_cuda else torch.contiguous_format
    n = d.up0.out_channels
    low = park.out(_reduce(d.skip0, park.back(skips.pop(), x.device), kind))
    y = d.up0(y)
    whole = torch.empty(
        (x.shape[0], 2 * n + 1, *size), dtype=kind, device=x.device, memory_format=order
    )
    whole[:, :n], whole[:, n : 2 * n], whole[:, 2 * n :] = y, low, x
    held = [whole]
    del whole, low, y
    y, keep = _block(d.block0, held, kind, None, park)
    del keep
    b = d.refine
    t = b.first(y)
    t = _norm_silu(b.norm_first, t, kind)
    t = b.second(t)
    feat = _norm_silu(b.norm_second, t, None, y)
    del t, y

    band = d.band(feat).float()
    t = d.normal[0](feat)
    t = _norm_silu(d.normal[1], t, kind)
    normal = F.normalize(d.normal[3](t).float(), dim=1, eps=1e-6)
    del t
    ctx = model.token_ctx(tokens)
    fused = torch.empty(
        (x.shape[0], n + ctx.shape[1], *size), dtype=kind, device=x.device, memory_format=order
    )
    fused[:, :n] = feat
    if park.on:
        feat = park.out(feat)
    fused[:, n:] = F.interpolate(ctx, size=size, mode="trilinear", align_corners=False)
    del ctx
    feat = park.out(feat, True)

    a, b, last = model.phase_head
    held = [fused]
    del fused
    y, fused = _block(a, held, kind, kind, park)
    held = [y]
    del y
    y, keep = _block(b, held, kind, kind, park)
    del keep
    phase = last(y).float()
    del y
    held = [park.back(fused, x.device)]
    del fused
    a, last = model.embed_head
    y, keep = _block(a, held, kind, kind, park)
    del keep
    y = last(y)
    y = y.float()
    embedding = F.normalize(y, dim=1, eps=1e-6)
    del y
    return {
        "tokens": tokens,
        "feat": feat,
        "band": band,
        "normal": normal,
        "embedding": embedding,
        "phase": phase,
    }


class _Late(dict):
    def __getitem__(self, k):
        v = super().__getitem__(k)
        if k == "feat" and v.device != self["band_p"].device:
            v = v.to(self["band_p"].device)
            self[k] = v
        return v


def use(model):
    affinity, profile = model._build_winding_affinity_tok, model._sample_normal_profile

    def cut(call, n, *rest):
        t = [
            call(*[r[i : i + n] if isinstance(r, torch.Tensor) else r for r in rest])
            for i in range(0, rest[0].shape[0], n)
        ]
        return t[0] if len(t) == 1 else torch.cat(t)

    def small_affinity(enc, *rest):
        enc.pop("late", None)
        if not enc["band_p"].is_cuda:
            return affinity(enc, *rest)
        kind = _work_format(enc["band_p"].device)
        if kind == torch.float32:
            return cut(lambda *r: affinity(enc, *r), 4, *rest)
        half = {k: enc[k].to(kind) for k in ("band_64", "normal_64", "emb_64")}
        return affinity({**enc, **half}, *rest)

    def small_profile(enc, *rest):
        if not enc["band_p"].is_cuda:
            return profile(enc, *rest)
        late = enc.setdefault("late", _Late(enc))
        return profile(late, *rest)

    model.winding.forward_with_features = lambda ct: _features(model.winding, ct)
    model._build_winding_affinity_tok, model._sample_normal_profile = small_affinity, small_profile
    norm = model.scene_fuse[1]

    def sheet_by_sheet(x):
        if not x.is_cuda:
            return F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)
        out = None
        for i in range(x.shape[0]):
            y = F.group_norm(x[i : i + 1], norm.num_groups, norm.weight, norm.bias, norm.eps)
            if out is None:
                out = torch.empty(x.shape, dtype=y.dtype, device=y.device)
            out[i : i + 1] = y
        return out

    norm.forward = sheet_by_sheet
    model.scene_fuse[2].inplace = True
    return model
