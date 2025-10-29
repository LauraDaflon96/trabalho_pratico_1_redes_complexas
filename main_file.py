import logging

import numpy as np
from matplotlib import pyplot as plt
from pandas.core.interchange.dataframe_protocol import DataFrame

from graph_class import GraphAnalysis
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

files = [("out.moreno_bison_bison", "bison_dominance", True, True),
         ("out.moreno_cattle_cattle", "dairy_cattle_dominance", True, True),
         ("out.moreno_mac_mac", "japanese_macaques_dominance", True, True)]
characterizations = []
degrees = []

for file in files:
    g = GraphAnalysis(folder=f"graphs/{file[0]}", weighted=file[2], directed=file[3], name=file[1])
    characterizations.append(g.characterization)
    degrees.append(g.degree)

dfs_characterizations: [DataFrame] = []
for index in range(len(characterizations)):
    print(characterizations[index])
    dfs_characterizations.append(pd.DataFrame(characterizations[index], index=[index]))

df = pd.concat(dfs_characterizations, ignore_index=True)
df.to_csv("characterizations.csv", index=False)

def compute_ccdf(values):
    values = np.array(values)
    sorted_vals = np.sort(values)
    ccdf = 1.0 - np.arange(1, len(values) + 1) / len(values)
    return sorted_vals, ccdf

x1, y1 = compute_ccdf(degrees[0])
x2, y2 = compute_ccdf(degrees[1])
x3, y3 = compute_ccdf(degrees[2])

# --- Plot all together ---
plt.figure(figsize=(7, 5))
plt.loglog(x1, y1, 'b', label="Bison Dominance", alpha=0.7)
plt.loglog(x2, y2, 'c', label="Dairy Cattle Dominance", alpha=0.7)
plt.loglog(x3, y3, 'k', label="Japanese Macaques Dominance", alpha=0.7)

plt.xlabel("Degree (k)")
plt.ylabel("CCDF")
plt.title("Comparison of Animal Dominance Networks (Degree CCDF)")
plt.legend()
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig("ccdf_comparison.png", dpi=300)
