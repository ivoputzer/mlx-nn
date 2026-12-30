import os
import sys
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


def main():
    out_path = sys.argv[1]
    mx.random.seed(12345)
    tensors = {}

    # 1. Linear
    lin_x = mx.random.normal((3, 16))
    lin = nn.Linear(16, 10, bias=True)
    lin_y = lin(lin_x)
    tensors["linear.x"] = lin_x
    tensors["linear.weight"] = lin.weight
    tensors["linear.bias"] = lin.bias
    tensors["linear.y"] = lin_y

    # 2. QuantizedLinear (4-bit affine, group_size=64)
    qlin_x = mx.random.normal((2, 64))
    base_lin = nn.Linear(64, 32, bias=True)
    qlin = nn.QuantizedLinear.from_linear(base_lin, group_size=64, bits=4)
    qlin_y = qlin(qlin_x)
    tensors["qlin.x"] = qlin_x
    tensors["qlin.weight"] = qlin.weight
    tensors["qlin.scales"] = qlin.scales
    tensors["qlin.biases"] = qlin.biases
    tensors["qlin.bias"] = qlin.bias
    tensors["qlin.y"] = qlin_y

    # 3. Conv1d & Conv2d
    c1_x = mx.random.normal((2, 12, 8))
    c1 = nn.Conv1d(8, 6, kernel_size=3, stride=2, padding=1, bias=True)
    c1_y = c1(c1_x)
    tensors["conv1d.x"] = c1_x
    tensors["conv1d.weight"] = c1.weight
    tensors["conv1d.bias"] = c1.bias
    tensors["conv1d.y"] = c1_y

    c2_x = mx.random.normal((2, 8, 8, 4))
    c2 = nn.Conv2d(4, 6, kernel_size=3, stride=2, padding=1, bias=True)
    c2_y = c2(c2_x)
    tensors["conv2d.x"] = c2_x
    tensors["conv2d.weight"] = c2.weight
    tensors["conv2d.bias"] = c2.bias
    tensors["conv2d.y"] = c2_y

    # 4. MaxPool1d / AvgPool1d / MaxPool2d / AvgPool2d
    p1_x = mx.random.normal((2, 9, 4))
    tensors["pool1d.x"] = p1_x
    tensors["maxpool1d.y"] = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)(p1_x)
    tensors["avgpool1d.y"] = nn.AvgPool1d(kernel_size=3, stride=2, padding=1)(p1_x)

    p2_x = mx.random.normal((2, 7, 7, 3))
    tensors["pool2d.x"] = p2_x
    tensors["maxpool2d.y"] = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)(p2_x)
    tensors["avgpool2d.y"] = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)(p2_x)

    # 5. RMSNorm, LayerNorm, GroupNorm (pytorch_compatible=True & False), InstanceNorm
    norm_x = mx.random.normal((2, 5, 6, 8))
    rms = nn.RMSNorm(8, eps=1e-5)
    rms.weight = mx.random.uniform(0.5, 1.5, (8,))
    ln = nn.LayerNorm(8, eps=1e-5, affine=True, bias=True)
    ln.weight = mx.random.uniform(0.5, 1.5, (8,))
    ln.bias = mx.random.normal((8,)) * 0.1
    gn_pt = nn.GroupNorm(4, 8, eps=1e-5, affine=True, pytorch_compatible=True)
    gn_pt.weight = mx.random.uniform(0.5, 1.5, (8,))
    gn_pt.bias = mx.random.normal((8,)) * 0.1
    gn_legacy = nn.GroupNorm(4, 8, eps=1e-5, affine=True, pytorch_compatible=False)
    gn_legacy.weight = gn_pt.weight
    gn_legacy.bias = gn_pt.bias
    inorm = nn.InstanceNorm(8, eps=1e-5, affine=True)
    inorm.weight = mx.random.uniform(0.5, 1.5, (8,))
    inorm.bias = mx.random.normal((8,)) * 0.1

    tensors["norm.x"] = norm_x
    tensors["rmsnorm.weight"] = rms.weight
    tensors["rmsnorm.y"] = rms(norm_x)
    tensors["layernorm.weight"] = ln.weight
    tensors["layernorm.bias"] = ln.bias
    tensors["layernorm.y"] = ln(norm_x)
    tensors["groupnorm.weight"] = gn_pt.weight
    tensors["groupnorm.bias"] = gn_pt.bias
    tensors["groupnorm_pt.y"] = gn_pt(norm_x)
    tensors["groupnorm_legacy.y"] = gn_legacy(norm_x)
    tensors["instancenorm.weight"] = inorm.weight
    tensors["instancenorm.bias"] = inorm.bias
    tensors["instancenorm.y"] = inorm(norm_x)

    # 6. MultiHeadAttention (causal)
    mha_x = mx.random.normal((2, 6, 32))
    mha = nn.MultiHeadAttention(32, 4, bias=True)
    causal_mask = nn.MultiHeadAttention.create_additive_causal_mask(6)
    mha_y = mha(mha_x, mha_x, mha_x, mask=causal_mask)
    tensors["mha.x"] = mha_x
    tensors["mha.qProj.weight"] = mha.query_proj.weight
    tensors["mha.qProj.bias"] = mha.query_proj.bias
    tensors["mha.kProj.weight"] = mha.key_proj.weight
    tensors["mha.kProj.bias"] = mha.key_proj.bias
    tensors["mha.vProj.weight"] = mha.value_proj.weight
    tensors["mha.vProj.bias"] = mha.value_proj.bias
    tensors["mha.outProj.weight"] = mha.out_proj.weight
    tensors["mha.outProj.bias"] = mha.out_proj.bias
    tensors["mha.y"] = mha_y

    # 7. SwiGLU
    swiglu_x = mx.random.normal((2, 5, 16))
    gate_proj = nn.Linear(16, 32, bias=False)
    up_proj = nn.Linear(16, 32, bias=False)
    down_proj = nn.Linear(32, 16, bias=False)
    swiglu_y = down_proj(nn.silu(gate_proj(swiglu_x)) * up_proj(swiglu_x))
    tensors["swiglu.x"] = swiglu_x
    tensors["swiglu.gateProj.weight"] = gate_proj.weight
    tensors["swiglu.upProj.weight"] = up_proj.weight
    tensors["swiglu.downProj.weight"] = down_proj.weight
    tensors["swiglu.y"] = swiglu_y

    # 8. crossEntropy (indices + label smoothing + soft probs)
    ce_logits = mx.random.normal((4, 7))
    ce_targets = mx.array([0, 3, 6, 1], dtype=mx.int32)
    ce_probs = mx.softmax(mx.random.normal((4, 7)), axis=-1)
    tensors["ce.logits"] = ce_logits
    tensors["ce.targets"] = ce_targets
    tensors["ce.probs"] = ce_probs
    tensors["ce.out_idx"] = nn.losses.cross_entropy(ce_logits, ce_targets, reduction="mean")
    tensors["ce.out_smooth"] = nn.losses.cross_entropy(
        ce_logits, ce_targets, label_smoothing=0.1, reduction="mean"
    )
    tensors["ce.out_probs"] = nn.losses.cross_entropy(ce_logits, ce_probs, reduction="mean")

    # 9. AdamW multi-step trajectory (bias_correction=True & False)
    opt_x = mx.random.normal((8, 12))
    opt_t = mx.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=mx.int32)
    tensors["adamw.x"] = opt_x
    tensors["adamw.t"] = opt_t

    for tag, bc in [("bc_true", True), ("bc_false", False)]:
        train_lin = nn.Linear(12, 4, bias=True)
        tensors[f"adamw.{tag}.init_w"] = mx.array(train_lin.weight)
        tensors[f"adamw.{tag}.init_b"] = mx.array(train_lin.bias)
        optimizer = optim.AdamW(
            learning_rate=1e-2,
            betas=[0.9, 0.999],
            eps=1e-8,
            weight_decay=0.02,
            bias_correction=bc,
        )
        loss_and_grad = nn.value_and_grad(
            train_lin,
            lambda x, y: nn.losses.cross_entropy(train_lin(x), y, reduction="mean"),
        )
        losses = []
        for _ in range(5):
            l_val, grads = loss_and_grad(opt_x, opt_t)
            optimizer.update(train_lin, grads)
            mx.eval(train_lin.parameters(), optimizer.state, l_val)
            losses.append(l_val)
        tensors[f"adamw.{tag}.losses"] = mx.stack(losses)
        tensors[f"adamw.{tag}.final_w"] = train_lin.weight
        tensors[f"adamw.{tag}.final_b"] = train_lin.bias

    mx.eval(tensors)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mx.save_safetensors(out_path, tensors)


if __name__ == "__main__":
    main()
