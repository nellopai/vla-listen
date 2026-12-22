"""Step 6 (option 2): a multilingual "code" as SmolVLA's language input.

SmolVLA reads its instruction as up to 48 tokens of the SmolVLM2 vocabulary (VLAFlowMatching.embed_prefix,
LeRobot 0.7.0, modeling_smolvla.py ~line 660: token embeddings x sqrt(dim), placed after the image tokens and before
the state token). Here those token embeddings are replaced by K "code tokens":

    instruction text --frozen multilingual sentence encoder--> 384-d vector --trained adapter--> K x 960 tokens

The encoder (LaBSE, chosen on dev data among six multilingual encoders; screen_encoders.py) maps a sentence and its translations
to nearby vectors, so a policy trained on English sentences only should accept German and Italian as well. The
adapter and the whole policy are trained (as in step 4); the encoder stays frozen and is not saved in checkpoints.

How it is wired (no change to LeRobot itself), activated by the environment variable CODE_INPUT=1:
  - VLAFlowMatching.__init__ is wrapped to attach the adapter as `lang_code`, so it is trained, saved and loaded
    with the policy (checkpoint loading is non-strict: starting from lerobot/smolvla_libero the adapter starts
    from its initialisation; a code_* checkpoint restores it).
  - VLAFlowMatching.embed_prefix is wrapped: the original builds the prefix, then the 48 language positions (always
    48: the checkpoint pads language to max_length, and the prefix itself is not padded) are replaced by K code
    tokens followed by K..47 masked-out positions. The instruction text is recovered by decoding the language
    tokens, so the same code path serves training and the robot loop.
"""

import math
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import encoders  # noqa: E402

ENCODER = os.environ.get("CODE_ENCODER", "labse")  # chosen on dev data, see scripts/code_input/screen_encoders.py
K = int(os.environ.get("CODE_TOKENS", "4"))
# replace: code tokens instead of the words (step 6). hybrid: the words stay, the K code tokens take the last K of the
# 48 language positions (always padding for LIBERO instructions; checked per batch) (step 8, run names codehyb*).
MODE = os.environ.get("CODE_MODE", "replace")


_memo = {}


def encode(texts, device):
    """Frozen sentence encoder with its own pooling (encoders.py), L2-normalised. Embeddings are cached per
    sentence: the policy re-embeds its prefix every action chunk, and training repeats the same few hundred sentences."""
    new = sorted({t for t in texts if (t, device) not in _memo})
    if new:
        for t, e in zip(new, encoders.encode(ENCODER, new, device)):
            _memo[(t, device)] = e
    return torch.stack([_memo[(t, device)] for t in texts])


class LangCode(nn.Module):
    """384-d sentence vector -> K code tokens of the VLM width, scaled like SmolVLA's scaled token embeddings."""

    def __init__(self, enc_dim, width, k, out_std):
        super().__init__()
        self.k, self.width = k, width
        self.net = nn.Sequential(nn.Linear(enc_dim, width), nn.GELU(), nn.Linear(width, k * width))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.scale = nn.Parameter(torch.tensor(float(out_std)))

    def forward(self, e):
        return self.norm(self.net(e).view(-1, self.k, self.width)) * self.scale


def install():
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    if getattr(VLAFlowMatching, "_code_installed", False):
        return
    orig_init, orig_prefix = VLAFlowMatching.__init__, VLAFlowMatching.embed_prefix

    def __init__(self, config, *args, **kwargs):
        orig_init(self, config, *args, **kwargs)
        assert config.pad_language_to == "max_length" and config.prefix_length <= 0, \
            "code input assumes language padded to max_length and an unpadded prefix"
        w = self.vlm_with_expert.get_vlm_model().text_model.get_input_embeddings().weight
        out_std = (w.float().std() * math.sqrt(w.shape[1])).item()  # std of the scaled token embeddings
        self.lang_code = LangCode(encoders.dim(ENCODER), w.shape[1], K, out_std)
        print(f"[code-input] adapter attached: {ENCODER} -> {K} x {w.shape[1]} tokens, scale {out_std:.2f}", flush=True)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        embs, pad_masks, att_masks = orig_prefix(self, images, img_masks, lang_tokens, lang_masks, state=state)
        n_lang = lang_tokens.shape[1]
        assert n_lang >= K
        tok = self.vlm_with_expert.processor.tokenizer
        texts = [tok.decode(t[m.bool()], skip_special_tokens=True).strip() for t, m in zip(lang_tokens, lang_masks)]
        code = self.lang_code(encode(texts, embs.device).to(self.lang_code.scale.dtype)).to(embs.dtype)
        s = embs.shape[1] - 1 - n_lang  # language block sits right before the single state token
        b = embs.shape[0]
        if MODE == "hybrid":
            assert not lang_masks[:, n_lang - K:].any(), "hybrid: instruction reaches the code positions"
            embs = torch.cat([embs[:, :s + n_lang - K], code, embs[:, s + n_lang:]], dim=1)
            pad_masks = pad_masks.clone()
            pad_masks[:, s + n_lang - K:s + n_lang] = True
        else:
            embs = torch.cat([embs[:, :s], code, embs.new_zeros(b, n_lang - K, embs.shape[2]), embs[:, s + n_lang:]], dim=1)
            keep = torch.zeros(b, n_lang, dtype=pad_masks.dtype, device=pad_masks.device)
            keep[:, :K] = True
            pad_masks = torch.cat([pad_masks[:, :s], keep, pad_masks[:, s + n_lang:]], dim=1)
        if not getattr(self, "_code_logged", False):
            print(f"[code-input] mode {MODE}, first prefix: {b} x {embs.shape[1]} positions, language block {s}..{s + n_lang - 1}, "
                  f"e.g. {texts[0]!r}", flush=True)
            self._code_logged = True
        return embs, pad_masks, att_masks

    VLAFlowMatching.__init__ = __init__
    VLAFlowMatching.embed_prefix = embed_prefix
    VLAFlowMatching._code_installed = True


if os.environ.get("CODE_INPUT") == "1":
    install()
