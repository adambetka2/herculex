"""The wsm network in less card memory, with the same calls in the same shapes and tensors released earlier."""

import torch
from torch.nn import functional as F

CL = torch.channels_last_3d


def _work_format(device):
    return (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else torch.float32
    )


def _for_conv(x, kind):
    return x.to(dtype=kind, memory_format=CL) if x.is_cuda else x.to(dtype=kind)


def _for_norm(x):
    return x.to(dtype=torch.float32, memory_format=torch.contiguous_format) if x.is_cuda else x


def _norm_silu(norm, box, skip=None):
    y = norm(box.pop())
    if skip is not None:
        y += skip()
    return F.silu(y, inplace=True)


def _block(b, box, kind):
    x = box.pop()
    y = _norm_silu(b.norm_first, [_for_norm(b.first(x))])
    y = _for_conv(y, kind)
    y = b.second(y)
    y = _for_norm(y)
    box.append(y)
    del y
    return _norm_silu(b.norm_second, box, lambda: b.skip(x)), x


def _backbone(net, x, kind):
    tok, skips = net.down_projection(x)
    skips = [_for_conv(skips[0], kind), *skips[1:]]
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
    x = (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True).clamp(min=1.0)
    if x.is_cuda:
        x = x.contiguous(memory_format=CL)
    tokens, skips = _backbone(model.atlas.backbone, x, kind)
    if x.is_cuda:
        tokens = tokens.contiguous(memory_format=CL)
        skips = [s.contiguous(memory_format=CL) for s in skips]
    tokens = model.token_refine(tokens)
    d = model.atlas.decoder
    y = d.bottom(d.tokens(tokens))
    y = d.block2(torch.cat((d.up2(y), d.skip2(skips.pop())), 1))
    y = d.block1(torch.cat((d.up1(y), d.skip1(skips.pop())), 1))

    size, n = x.shape[2:], d.up0.out_channels
    order = CL if x.is_cuda else torch.contiguous_format

    def joined(channels):
        shape = (x.shape[0], channels, *size)
        return torch.empty(shape, dtype=kind, device=x.device, memory_format=order)

    low = _norm_silu(d.skip0[1], [_for_norm(d.skip0[0](skips.pop()))]).to(kind)
    up = d.up0(y)
    del y
    box = [joined(2 * n + 1)]
    box[0][:, :n], box[0][:, n : 2 * n], box[0][:, 2 * n :] = up, low, x
    del up, low
    y, _ = _block(d.block0, box, kind)
    del _
    box = [y]
    del y
    feat, _ = _block(d.refine, box, kind)
    del _

    band = d.band(feat).float()
    normal = F.normalize(d.normal(feat).float(), dim=1, eps=1e-6)
    ctx = F.interpolate(model.token_ctx(tokens), size=size, mode="trilinear", align_corners=False)
    fused = joined(n + ctx.shape[1])
    fused[:, :n], fused[:, n:] = feat, ctx
    del ctx
    feat = feat.cpu() if x.is_cuda else feat

    def head(block, box):
        y, whole = _block(block, box, kind)
        return _for_conv(y, kind), whole

    box = [fused]
    del fused
    y, fused = head(model.phase_head[0], box)
    box = [y]
    del y
    y, _ = head(model.phase_head[1], box)
    del _
    phase = model.phase_head[2](y).float()
    box = [fused]
    del y, fused
    y, _ = head(model.embed_head[0], box)
    del _
    y = model.embed_head[1](y)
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


def use(model):
    affinity, profile = model._build_winding_affinity_tok, model._sample_normal_profile

    def small_affinity(enc, *rest):
        enc.pop("feat_here", None)
        half = {}
        if enc["band_p"].is_cuda:
            kind = _work_format(enc["band_p"].device)
            half = {k: enc[k].to(kind) for k in ("band_64", "normal_64", "emb_64")}
        return affinity({**enc, **half}, *rest)

    def small_profile(enc, *rest):
        if "feat_here" not in enc:
            enc["feat_here"] = enc["feat"].to(enc["band_p"].device)
        return profile({**enc, "feat": enc["feat_here"]}, *rest)

    model.winding.forward_with_features = lambda ct: _features(model.winding, ct)
    model._build_winding_affinity_tok, model._sample_normal_profile = small_affinity, small_profile
    model.scene_fuse[2].inplace = True
    return model
