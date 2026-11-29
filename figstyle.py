"""Shared figure style: Times, as in the IJCAI text, at the size of the text.

Figures are drawn at their printed width (one column = 3.3 in) so that 9 pt here is 9 pt on the page.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

COLUMN = 3.3  # inches, IJCAI column width

# Cool palette (C0, C1, C2, C3): navy, teal, indigo, sky blue.
# Lightness differs, so the lines stay distinguishable in grayscale and with the markers.
COOL = ["#1d3557", "#2a9d8f", "#6c5ce7", "#48cae4"]

plt.rcParams.update({
    "axes.prop_cycle": cycler(color=COOL),
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",          # Times-like math, matching the text
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.markersize": 4,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,                  # embed TrueType fonts (no Type 3)
    "ps.fonttype": 42,
})
