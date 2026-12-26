import copy
from pathlib import Path

import pytest
import yaml

from dr_compress import config

CFG = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def test_real_config_loads_and_counts_28_models():
    c = config.load(CFG)
    assert config.n_models(c) == 28                       # T=S=2, P=4, L=2 -> 2+2+4+4+16
    assert len(config.pairings(c)) == 4
    assert c["_provisional"] == [], "since 25 Dec 2026 every value is settled; a PROVISIONAL marker must not come back unnoticed"
    assert c["design"]["train_steps"] == 50000 and c["design"]["teacher_steps"] == {"bert": 50000, "roberta": 50000}
    config.require_final(c)                               # a final run may start


def test_final_run_refused_while_provisional_items_remain(tmp_path):
    text = CFG.read_text(encoding="utf-8").replace("train_steps: 50000 ", "train_steps: 50000 # PROVISIONAL ", 1)
    p = tmp_path / "e.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.require_final(config.load(p))


@pytest.mark.parametrize("mutate,msg", [
    (lambda c: c["models"]["students"].pop(), "two teachers and two students"),
    (lambda c: c["design"].update(train_steps=99999), "even"),
    (lambda c: c["pruning"].update(recovery_steps_fraction=0.3), "N/2"),
    (lambda c: c["configurations"].pop("C5"), "exactly"),
    (lambda c: c["configurations"]["C2"].update(prune=True), "must not prune"),
    (lambda c: c["configurations"]["C4"].update(phase1="contrastive"), "distils first"),
    (lambda c: c["pruning"]["levels"][0].update(keep_layers=[0, 1, 2, 3, 4, 5]), "strictly smaller"),
    (lambda c: c["pruning"]["levels"][0].update(keep_layers=[0, 3]), "differ in depth"),
    (lambda c: c["deployment"].update(memory_budget_gib=32), "16 GiB"),
    (lambda c: c["deployment"].update(installed_ram_gib_laptop=8), "below the budget"),
    (lambda c: c["evaluation"].update(tie_rule="other"), "conventions"),
])
def test_validation_rejects_broken_designs(mutate, msg):
    c = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    c = copy.deepcopy(c)
    mutate(c)
    with pytest.raises(config.ConfigError, match=msg):
        config.validate(c)
