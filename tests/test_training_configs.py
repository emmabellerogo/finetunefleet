"""Pre-registered training configurations: DistilBERT sweep added, BERT-Mini sweep untouched.

No torch, no weights, no data: these tests only read training/configs.py and
training/common.py, so they run in CI.
"""
from __future__ import annotations

from training.common import FT_BASES
from training.configs import (CONFIG_ORDER, DISTILBERT_ORDER, DISTILBERT_SELECTION_RULE,
                              get_config, run_name)


def test_bertmini_sweep_is_unchanged():
    assert CONFIG_ORDER == ["baseline", "lr3e-4", "ep8", "clsweight"]
    assert [run_name(k) for k in CONFIG_ORDER] == [
        "ft_bertmini_baseline_s42", "ft_bertmini_lr3e-4_s42",
        "ft_bertmini_ep8_s42", "ft_bertmini_clsweight_s42"]
    assert get_config("lr3e-4")["learning_rate"] == 3e-4
    assert all(get_config(k)["base_key"] == "bert-mini" for k in CONFIG_ORDER)


def test_distilbert_is_the_brief_model():
    repo, rev = FT_BASES["distilbert"]
    assert repo == "distilbert/distilbert-base-uncased"
    assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)
    assert all(get_config(k)["base_key"] == "distilbert" for k in DISTILBERT_ORDER)


def test_distilbert_preregistration_exact_values():
    table = {k: (get_config(k)["learning_rate"], get_config(k)["per_device_train_batch_size"],
                 get_config(k)["num_train_epochs"]) for k in DISTILBERT_ORDER}
    assert table == {
        "lr5e-5_bs32_ep3": (5e-5, 32, 3),
        "lr2e-5_bs32_ep3": (2e-5, 32, 3),
        "lr5e-5_bs16_ep4": (5e-5, 16, 4),
    }
    for k in DISTILBERT_ORDER:
        c = get_config(k)
        assert (c["seed"], c["max_length"], c["class_weighting"]) == (42, 128, "none")


def test_distilbert_sweep_varies_lr_batch_size_and_epochs():
    cfgs = [get_config(k) for k in DISTILBERT_ORDER]
    for field in ("learning_rate", "per_device_train_batch_size", "num_train_epochs"):
        assert len({c[field] for c in cfgs}) >= 2, field


def test_distilbert_run_names_do_not_collide():
    names = [run_name(k) for k in DISTILBERT_ORDER]
    assert names == ["ft_distilbert_lr5e-5_bs32_ep3_s42", "ft_distilbert_lr2e-5_bs32_ep3_s42",
                     "ft_distilbert_lr5e-5_bs16_ep4_s42"]
    assert not set(names) & {run_name(k) for k in CONFIG_ORDER}


def test_selection_rule_is_validation_only_and_discloses_test_use():
    rule = DISTILBERT_SELECTION_RULE
    assert "VALIDATION" in rule and "Test is never used for any choice" in rule
    assert "second, disclosed use" in rule
