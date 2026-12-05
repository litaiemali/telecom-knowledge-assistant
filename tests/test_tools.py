import pytest

from backend.app.agents.calculator import format_budget, optical_budget


def test_guide_example_is_5_7_db():
    # 10 km at 0.35 dB/km, 4 connectors at 0.5 dB, 2 splices at 0.1 dB
    result = optical_budget(
        fibre_km=10, attenuation_db_per_km=0.35,
        connectors=4, connector_loss_db=0.5,
        splices=2, splice_loss_db=0.1,
    )
    assert result["fibre_loss_db"] == 3.5
    assert result["connector_loss_db"] == 2.0
    assert result["splice_loss_db"] == 0.2
    assert result["total_loss_db"] == 5.7


def test_splitter_and_margin_are_added():
    result = optical_budget(fibre_km=20, attenuation_db_per_km=0.35, splitter_loss_db=17.5, margin_db=3)
    assert result["total_loss_db"] == 27.5


def test_zero_length_link_has_only_connector_loss():
    assert optical_budget(0, 0.35, connectors=2)["total_loss_db"] == 1.0


@pytest.mark.parametrize("field", ["fibre_km", "attenuation_db_per_km", "connector_loss_db"])
def test_negative_values_are_rejected(field):
    args = {"fibre_km": 1, "attenuation_db_per_km": 0.35, "connector_loss_db": 0.5}
    args[field] = -1
    with pytest.raises(ValueError):
        optical_budget(**args)


def test_fractional_connector_count_is_rejected():
    with pytest.raises(ValueError):
        optical_budget(1, 0.35, connectors=1.5)


def test_explanation_shows_every_term_and_the_caveat():
    text = format_budget(optical_budget(10, 0.35, connectors=4, splices=2))
    assert "Total loss:      5.7 dB" in text
    assert "not a link acceptance test" in text