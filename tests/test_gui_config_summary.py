import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from scan_plan.gui import ConfigDialog
from tests.test_gui_machine_coords import qapp  # noqa: F401

CFG = {"volume_path": "", "binning": 2, "raw_dims": [600, 560, 400], "raw_dtype": "float32",
       "prescan_pixel_size_xy": 180, "prescan_z_step": 360, "scan_pixel_size": 20}


def test_summary_shows_file_voxel_unbinned_size_and_field_of_view(qapp):
    text = ConfigDialog(dict(CFG), None).lbl_volume_summary.text()
    assert "360 × 360 × 720 nm" in text                 # file voxel = pixel size × binning
    assert "1200 × 1120 × 800 px" in text               # unbinned volume
    assert "216 × 201.6 × 288 µm" in text               # field of view


def test_summary_follows_the_fields(qapp):
    dlg = ConfigDialog(dict(CFG), None)
    dlg.spin_binning.setValue(1)
    dlg.spin_prescan_xy.setValue(360.0)
    text = dlg.lbl_volume_summary.text()
    assert "360 × 360 × 360 nm" in text
    assert "600 × 560 × 400 px" in text
    assert "216 × 201.6 × 144 µm" in text
