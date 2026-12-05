def optical_budget(
    fibre_km: float,
    attenuation_db_per_km: float,
    connectors: int = 0,
    connector_loss_db: float = 0.5,
    splices: int = 0,
    splice_loss_db: float = 0.1,
    splitter_loss_db: float = 0.0,
    margin_db: float = 0.0,
) -> dict:
    """
    Estimate the optical link loss (dB) for the supplied assumptions:
    fibre loss + connector loss + splice loss + splitter loss + safety margin.
    """
    values = {
        "fibre_km": fibre_km,
        "attenuation_db_per_km": attenuation_db_per_km,
        "connectors": connectors,
        "connector_loss_db": connector_loss_db,
        "splices": splices,
        "splice_loss_db": splice_loss_db,
        "splitter_loss_db": splitter_loss_db,
        "margin_db": margin_db,
    }
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} must not be negative (got {value})")
    if int(connectors) != connectors or int(splices) != splices:
        raise ValueError("connectors and splices must be whole numbers")

    fibre_loss = fibre_km * attenuation_db_per_km
    connector_loss = connectors * connector_loss_db
    splice_total = splices * splice_loss_db
    total = fibre_loss + connector_loss + splice_total + splitter_loss_db + margin_db

    return {
        "fibre_loss_db": round(fibre_loss, 3),
        "connector_loss_db": round(connector_loss, 3),
        "splice_loss_db": round(splice_total, 3),
        "splitter_loss_db": round(splitter_loss_db, 3),
        "margin_db": round(margin_db, 3),
        "total_loss_db": round(total, 3),
        "note": (
            "Loss estimate for the supplied assumptions only. "
            "It is not a link acceptance test (measure with a power meter or OTDR)."
        ),
    }


def format_budget(result: dict) -> str:
    """Readable explanation of the calculation, with every term shown."""
    lines = [
        f"Fibre loss:      {result['fibre_loss_db']} dB",
        f"Connector loss:  {result['connector_loss_db']} dB",
        f"Splice loss:     {result['splice_loss_db']} dB",
    ]
    if result["splitter_loss_db"]:
        lines.append(f"Splitter loss:   {result['splitter_loss_db']} dB")
    if result["margin_db"]:
        lines.append(f"Safety margin:   {result['margin_db']} dB")
    lines.append(f"Total loss:      {result['total_loss_db']} dB")
    lines.append("")
    lines.append(result["note"])
    return "\n".join(lines)