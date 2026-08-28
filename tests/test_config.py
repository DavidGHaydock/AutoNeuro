from autoNeuro.core.config import Config


def test_new_fields_present():
    c = Config()
    assert c.search_strategy == "gp_ucb"
    assert c.strategy_kwargs["fix_amplitude"] is True
    assert c.metric_kwargs["region_order"] == "cminusf"
    assert c.task_space_type == "discrete"
    assert c.stopping_rule == "none"
    assert c.volume_source == "offline"
    assert c.task_source == "generated"
