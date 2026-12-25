import json

import torch

from src.struct_hope.models import HopeConfig, StructHOPE


def test_stream_cms_matches_independent_runs_and_backpropagates():
    torch.manual_seed(42)
    cfg = HopeConfig(vocab_size=32, d_model=16, n_heads=2, n_layers=1,
                     d_ff_cms=32, d_mem=8, dropout=0, mid_period_chunks=2,
                     low_period_chunks=3, per_stream_cms=True)
    model = StructHOPE(cfg)
    legacy = StructHOPE(HopeConfig(**{**cfg.to_dict(), "per_stream_cms": False}))
    legacy.load_state_dict(model.state_dict(), strict=True)
    state = None
    refs = [None, None]
    losses = []
    for ids in ([[7, 12], [4, 14]], [[12, 12], [15, 15]], [[6, 12], [12, 9]]):
        x = torch.tensor(ids)
        logits, loss, state, telemetry = model(x, targets=x, memory_states=state, return_telemetry=True)
        json.dumps(telemetry)
        losses.append(loss)
        for i in range(2):
            with torch.no_grad():
                ref, _, refs[i] = legacy(x[i:i+1], memory_states=refs[i])
            torch.testing.assert_close(logits[i], ref[0], atol=1e-5, rtol=1e-5)
            for key in ("s_mid", "s_low", "mid_age", "low_age"):
                expected = refs[i][0][key]
                if isinstance(expected, int):
                    assert state[0][key][i].item() == expected
                else:
                    torch.testing.assert_close(state[0][key][i], expected[0], atol=1e-5, rtol=1e-5)
    sum(losses).backward()
    assert torch.isfinite(model.tok_emb.weight.grad).all()
