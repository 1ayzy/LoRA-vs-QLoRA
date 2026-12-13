"""Stories15M forward pass with LoRA on Q and V. Weights follow the Hugging Face layout."""
import json
from pathlib import Path

import autograd.numpy as anp
import numpy as np
from autograd.scipy.special import logsumexp
from safetensors.numpy import load_file, save_file


def initial_weights(cfg):
    rng = np.random.default_rng(cfg["init_seed"])
    rank, width = cfg["rank"], cfg["hidden_size"]
    bound = width ** -0.5
    weights = {}
    for layer in range(cfg["layers"]):
        for target in cfg["target_modules"]:
            key = f"base_model.model.model.layers.{layer}.self_attn.{target}"
            weights[key + ".lora_A.weight"] = rng.uniform(-bound, bound, (rank, width)).astype("float32")
            weights[key + ".lora_B.weight"] = np.zeros((width, rank), dtype="float32")
    return weights


def save_adapter(directory, params, cfg):
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in params.items()},
              str(directory / "adapter_model.safetensors"), metadata={"format": "pt"})
    peft = {"base_model_name_or_path": cfg["base_model"], "revision": cfg["base_revision"],
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "inference_mode": True,
            "r": cfg["rank"], "lora_alpha": cfg["alpha"], "lora_dropout": cfg["dropout"],
            "target_modules": cfg["target_modules"], "bias": "none", "fan_in_fan_out": False}
    (directory / "adapter_config.json").write_text(json.dumps(peft, indent=2) + "\n")


def linear(x, weight):
    return anp.reshape(anp.dot(anp.reshape(x, (-1, x.shape[-1])), weight.T),
                       (*x.shape[:-1], weight.shape[0]))


class StoriesModel:
    def __init__(self, base_file, cfg):
        self.base = load_file(str(base_file))
        self.cfg = cfg
        self.embedding = self.base["lm_head.weight"]  # tied embedding and output projection
        for array in self.base.values():
            array.flags.writeable = False
        head_dim = cfg["hidden_size"] // cfg["heads"]
        omega = cfg["rope_theta"] ** (-np.arange(0, head_dim, 2, dtype="float32") / head_dim)
        phase = np.outer(np.arange(cfg["max_position_embeddings"], dtype="float32"), omega)
        self.cos = np.cos(phase)
        self.sin = np.sin(phase)

    def norm(self, x, weight):
        return x * (1.0 / anp.sqrt(anp.mean(x * x, axis=-1, keepdims=True)
                                   + self.cfg["rms_norm_eps"])) * weight

    def rotate(self, x):
        half = x.shape[-1] // 2
        a, b = x[..., :half], x[..., half:]
        c, s = self.cos[:x.shape[-2]], self.sin[:x.shape[-2]]
        return anp.concatenate((a * c - b * s, b * c + a * s), axis=-1)

    def logits(self, params, ids):
        batch, length = ids.shape
        heads = self.cfg["heads"]
        width = self.cfg["hidden_size"]
        head_dim = width // heads
        x = self.embedding[ids]
        mask = np.triu(np.full((length, length), -1e9, dtype="float32"), k=1)
        scale = np.float32(self.cfg["alpha"] / self.cfg["rank"])

        for layer in range(self.cfg["layers"]):
            prefix = f"model.layers.{layer}."
            h = self.norm(x, self.base[prefix + "input_layernorm.weight"])
            def project(name):
                key = prefix + "self_attn." + name
                z = linear(h, self.base[key + ".weight"])
                if name in self.cfg["target_modules"]:
                    adapter = "base_model.model." + key
                    z = z + scale * linear(linear(h, params[adapter + ".lora_A.weight"]),
                                           params[adapter + ".lora_B.weight"])
                return anp.transpose(anp.reshape(z, (batch, length, heads, head_dim)), (0, 2, 1, 3))

            q, k, v = self.rotate(project("q_proj")), self.rotate(project("k_proj")), project("v_proj")
            scores = anp.matmul(q, anp.swapaxes(k, -1, -2)) * np.float32(head_dim ** -0.5) + mask
            probs = anp.exp(scores - logsumexp(scores, axis=-1, keepdims=True))
            ctx = anp.reshape(anp.transpose(anp.matmul(probs, v), (0, 2, 1, 3)), (batch, length, width))
            x = x + linear(ctx, self.base[prefix + "self_attn.o_proj.weight"])
            h = self.norm(x, self.base[prefix + "post_attention_layernorm.weight"])
            gate = linear(h, self.base[prefix + "mlp.gate_proj.weight"])
            up = linear(h, self.base[prefix + "mlp.up_proj.weight"])
            x = x + linear((gate / (1.0 + anp.exp(-gate))) * up, self.base[prefix + "mlp.down_proj.weight"])
        return linear(self.norm(x, self.base["model.norm.weight"]), self.embedding)

    def loss(self, params, blocks):
        logits = self.logits(params, blocks[:, :-1])
        logits = anp.reshape(logits, (-1, logits.shape[-1]))
        targets = blocks[:, 1:].reshape(-1)
        return anp.mean(logsumexp(logits, axis=-1) - logits[np.arange(targets.size), targets])
