import torch

from han2ids.lora import attach_lora, load_adapter, save_adapter, set_adapter
from han2ids.model import GlyphIDS
from han2ids.router import DomainRouter


def test_lora_zero_init_preserves_exact_base_output(tmp_path):
    torch.manual_seed(0)
    model = GlyphIDS(vocab_size=32, encoder_name="vit_tiny_patch16_224", d_model=64, layers=2, heads=4, max_len=12)
    model.eval()
    img = torch.randn(2, 3, 224, 224)
    tok = torch.tensor([[1, 4, 5], [1, 6, 7]])
    with torch.no_grad():
        base_out = model(img, tok)

    attached = attach_lora(model, "historical", rank=4, alpha=4.0, scope="all")
    assert len(attached) > 0
    # Zero-initialized B guarantees identical output at initialization.
    with torch.no_grad():
        lora_init_out = model(img, tok)
    assert torch.allclose(base_out, lora_init_out, atol=1e-5)

    # Mutating adapter B changes output when active, but adapter-off restores exact base.
    for name, p in model.named_parameters():
        if "adapters_B.historical" in name:
            with torch.no_grad():
                p.fill_(0.1)
    with torch.no_grad():
        active_out = model(img, tok)
    assert not torch.allclose(base_out, active_out, atol=1e-4)

    set_adapter(model, None)
    with torch.no_grad():
        disabled_out = model(img, tok)
    assert torch.allclose(base_out, disabled_out, atol=1e-5)

    # Save & reload into a fresh model matches active_out (within fp16 save precision).
    adapter_path = tmp_path / "hist.pt"
    save_adapter(model, "historical", adapter_path)
    fresh = GlyphIDS(vocab_size=32, encoder_name="vit_tiny_patch16_224", d_model=64, layers=2, heads=4, max_len=12)
    fresh.load_state_dict({k.replace(".base.", "."): v for k, v in model.state_dict().items() if "adapters_" not in k})
    fresh.eval()
    load_adapter(fresh, adapter_path)
    set_adapter(fresh, "historical")
    with torch.no_grad():
        reloaded_out = fresh(img, tok)
    assert torch.allclose(active_out, reloaded_out, atol=1e-3)


def test_domain_router_save_and_predict(tmp_path):
    router = DomainRouter(d_model=64, hidden=32)
    mem = torch.randn(3, 10, 64)
    labels, conf = router.predict(mem)
    assert len(labels) == 3 and conf.shape == (3,)
    path = tmp_path / "router.pt"
    router.save(path)
    loaded = DomainRouter.load(path)
    labels2, conf2 = loaded.predict(mem)
    assert labels == labels2 and torch.allclose(conf, conf2)
