"""Shared live-update configuration. The switch does not grant data rights."""
import os


def live_update_blocker():
    if os.getenv("MARKETLENS_KRAKEN_ENABLED") != "1":
        return (
            "Live updates unavailable. Kraken is disabled (MARKETLENS_KRAKEN_ENABLED). "
            "Saved data remains available offline. See README for provider permissions and activation."
        )
    return None
