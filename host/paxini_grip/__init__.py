"""paxini_grip — bread QA with Paxini GEN3 tactile fingertips + a press rig.

Modules
-------
config      constants (sensor model, default protocol parameters)
taxels      52-taxel geometry of the DP-S2015-Elite fingertip
sensor      Paxini reader (wraps paxini-sdk) + mock reader
rig         press-rig controller over serial + mock rig + fake firmware
bread_model physics-ish simulator behind the mock sensor
session     orchestrates rig + sensors, syncs force to depth, logs
sync        merge rig position stream with sensor frames
logging_io  CSV/Parquet writer with sample metadata
protocols   the six bread tests (firmness, TPA, relaxation, uniformity, crust, poke)
features    feature extraction for each test
ml          scikit-learn baseline: freshness class + 1-5 firmness grade
cli         `paxini-grip` command line
"""

__version__ = "0.1.0"
