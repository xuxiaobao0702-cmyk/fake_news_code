"""Full text evidence branches for Global_noCL, with retrained ablations."""
import torch
from torch import nn
from torch.nn import functional as F

import baseline
from fulltext_data import GROUPS


def zero_output(width):
    out = nn.Linear(width, 1)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return out


class SegmentEvidence(nn.Module):
    """Same parameterization in plain and main. Only the feature product differs."""
    def __init__(self, conditional, width=128):
        super().__init__()
        self.conditional = conditional
        self.segment = nn.Linear(512, width)
        self.text = nn.Linear(512, width)
        self.image = nn.Linear(512, width, bias=False)
        self.attend = nn.Linear(width, 1, bias=False)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.GELU(), zero_output(width))

    def forward(self, et, ev, segments, mask, photo):
        # Et and Ev already include the original bidirectional cross-attention.
        # An absent image disables only the additional image contribution.
        q = self.text(et) + self.image(ev) * photo[:, None]
        s = F.gelu(self.segment(segments * (512 ** 0.5)))
        if self.conditional:
            # Bounded channel-wise modulation, centered within the current post.
            # Equal global offsets cannot by themselves favor any segment.
            s = s + s * torch.tanh(q[:, None, :])
        energy = self.attend(s).squeeze(-1).masked_fill(~mask, -torch.inf)
        pooled = (energy.softmax(dim=1).unsqueeze(-1) * s).sum(dim=1)
        return self.readout(pooled + q)


class LexicalEvidence(nn.Module):
    """The external linear score is trained out-of-fold. Its gain is learned here."""
    def __init__(self):
        super().__init__()
        self.gain = nn.Sequential(nn.Linear(1024, 64), nn.LayerNorm(64),
                                  nn.GELU(), zero_output(64))

    def forward(self, et, ev, lex):
        return torch.tanh(self.gain(torch.cat([et, ev], dim=1))) * lex[:, None]


class ContextModel(baseline.StableCLIPModel):
    def add_branch(self, variant):
        if variant not in GROUPS:
            raise ValueError(variant)
        baseline.configure_variant(self, "global_nocl")
        # Build in the same order, then drop absent modules. Keep sampler and
        # dropout streams paired with the baseline, with zero initial correction.
        with torch.random.fork_rng(devices=[]):
            segment = SegmentEvidence(conditional=variant != "plain")
            lex = LexicalEvidence()
        device = next(self.parameters()).device
        if variant != "no_context":
            self.context_head = segment.to(device)
        if variant != "no_lex":
            self.lex_head = lex.to(device)

    def forward(self, text_input, image_input):
        text = dict(text_input)
        fields = ("segments", "mask", "photo", "lex")
        aux = {k: text.pop(k) for k in fields if k in text}
        logits, et, ev, _ = super().forward(text, image_input)
        # The normal training loss still updates the entire Global_noCL path.
        # Auxiliary heads cannot directly move its representation to fit a cue.
        t, v = et.detach() * (512 ** 0.5), ev.detach() * (512 ** 0.5)
        delta = torch.zeros_like(logits[:, :1])
        if hasattr(self, "context_head"):
            delta = delta + self.context_head(t, v, aux["segments"], aux["mask"], aux["photo"])
        if hasattr(self, "lex_head"):
            delta = delta + self.lex_head(t, v, aux["lex"])
        logits = logits + torch.cat((-0.5 * delta, 0.5 * delta), dim=1)
        return logits, et, ev, None
