from han2ids.grammar import valid_ids


def test_valid_sequences():
    assert valid_ids("⿰亻五")
    assert valid_ids("⿰𠤕⿱龴疋")
    assert valid_ids("⿳艹罒心")


def test_an_unencoded_component_fills_one_slot():
    assert valid_ids("⿹{22}一")
    assert valid_ids("⿱⿰{27}{27}一")
    assert not valid_ids("{22}")
    assert not valid_ids("⿹{22}")
    assert not valid_ids("⿹{22}一一")


def test_invalid_sequences():
    assert not valid_ids("")
    assert not valid_ids("⿰")
    assert not valid_ids("亻五")
    assert not valid_ids("⿰亻")


def test_batched_beam_and_ensemble_with_cached_encode():
    import torch
    from han2ids.grammar import generate, generate_beam, generate_beam_batch, generate_beam_ensemble

    itos = ["<pad>", "<bos>", "<eos>", "<unk>", "⿰", "木", "日"]

    class TinyModel(torch.nn.Module):
        def __init__(self, prefer_idx: int):
            super().__init__()
            self.prefer_idx = prefer_idx
            self.encode_calls = 0

        def encode(self, images):
            self.encode_calls += 1
            return images[:, :1]

        def decode(self, memory, tokens):
            b, t = tokens.shape
            logits = torch.full((b, t, len(itos)), -5.0, device=tokens.device)
            if t == 1:
                logits[:, -1, 4] = 5.0  # ⿰
            elif t == 2:
                logits[:, -1, self.prefer_idx] = 5.0
                logits[:, -1, 5 if self.prefer_idx == 6 else 6] = 2.0
            elif t == 3:
                logits[:, -1, 6] = 5.0  # 日
            else:
                logits[:, -1, 2] = 5.0  # EOS
            return logits

        def forward(self, images, tokens):
            return self.decode(self.encode(images), tokens)

    m1 = TinyModel(prefer_idx=5)
    m2 = TinyModel(prefer_idx=5)
    imgs = torch.zeros((2, 3))
    toks, conf = generate(m1, imgs, itos, max_len=6)
    assert m1.encode_calls == 1
    assert toks.shape[0] == 2 and (conf > 0.5).all()

    single = generate_beam(m1, imgs[:1], itos, k=3, max_len=6)
    batched = generate_beam_batch(m1, imgs, itos, k=3, max_len=6)
    assert single[0][0] == "⿰木日"
    assert batched[0][0][0] == single[0][0] and batched[1][0][0] == "⿰木日"

    ens = generate_beam_ensemble([(m1, imgs), (m2, imgs)], itos, k=3, max_len=6)
    assert ens[0][0][0] == "⿰木日" and ens[1][0][0] == "⿰木日"


def test_prefix_token_strips_control_and_blocks_leaf_emission():
    import torch
    from han2ids.grammar import generate, generate_beam_batch, generate_beam_ensemble

    itos = ["<pad>", "<bos>", "<eos>", "<unk>", "<babel>", "<zitools>", "⿰", "木", "#(丨一)", "日"]

    class DualModel(torch.nn.Module):
        max_len = 8

        def encode(self, images):
            return images[:, :1]

        def decode(self, memory, tokens):
            b, t = tokens.shape
            logits = torch.full((b, t, len(itos)), -5.0, device=tokens.device)
            # Tempt decoder with huge logits on <babel>/<zitools> to prove mask blocks them.
            logits[:, -1, 4] = 99.0
            logits[:, -1, 5] = 99.0
            is_zt = tokens[:, 1].eq(5) if t >= 2 else torch.zeros(b, dtype=torch.bool, device=tokens.device)
            if t == 2:
                logits[:, -1, 6] = 5.0  # ⿰
            elif t == 3:
                logits[is_zt, -1, 8] = 5.0  # #(丨一)
                logits[~is_zt, -1, 7] = 5.0  # 木
            elif t == 4:
                logits[:, -1, 9] = 5.0  # 日
            else:
                logits[:, -1, 2] = 5.0  # EOS
            return logits

        def forward(self, images, tokens):
            return self.decode(self.encode(images), tokens)

    m = DualModel()
    imgs = torch.zeros((2, 3))

    toks_b, _ = generate(m, imgs, itos, max_len=8, prefix_token=4)
    toks_z, _ = generate(m, imgs, itos, max_len=8, prefix_token=5)
    assert "".join(itos[i] for i in toks_b[0].tolist() if i > 3) == "⿰木日"
    assert "".join(itos[i] for i in toks_z[0].tolist() if i > 3) == "⿰#(丨一)日"

    beam_b = generate_beam_batch(m, imgs, itos, k=3, max_len=8, prefix_token=4)
    beam_z = generate_beam_batch(m, imgs, itos, k=3, max_len=8, prefix_token=5)
    assert beam_b[0][0][0] == "⿰木日"
    assert beam_z[0][0][0] == "⿰#(丨一)日"

    ens_z = generate_beam_ensemble([(m, imgs), (m, imgs)], itos, k=3, max_len=8, prefix_token=5)
    assert ens_z[0][0][0] == "⿰#(丨一)日"


def test_beam_prefers_finished_tree_over_incomplete_loop():
    import torch
    from han2ids.grammar import generate_beam_batch

    itos = ["<pad>", "<bos>", "<eos>", "<unk>", "⿰", "木", "日"]

    class LoopOrFinish(torch.nn.Module):
        max_len = 6

        def encode(self, images):
            return images[:, :1]

        def decode(self, memory, tokens):
            b, t = tokens.shape
            logits = torch.full((b, t, len(itos)), -10.0, device=tokens.device)
            if t == 1:
                logits[:, -1, 4] = 5.0  # ⿰
            elif t == 2:
                logits[:, -1, 4] = 5.0  # tempting infinite ⿰ loop
                logits[:, -1, 5] = 4.0  # 木 (completes tree)
            elif t == 3:
                logits[:, -1, 4] = 5.0
                logits[:, -1, 6] = 4.0  # 日
            else:
                logits[:, -1, 4] = 5.0
                logits[:, -1, 2] = 4.0  # EOS when stack is empty
            return logits

        def forward(self, images, tokens):
            return self.decode(self.encode(images), tokens)

    out = generate_beam_batch(LoopOrFinish(), torch.zeros((1, 3)), itos, k=4, max_len=5)[0]
    assert out[0][0] == "⿰木日"
