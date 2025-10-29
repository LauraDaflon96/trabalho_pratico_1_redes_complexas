import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from igraph import Graph

class GraphAnalysis:
    def __init__(self, folder: str, weighted: bool, directed: bool, name: str = "Network 1"):
        self.degree = None
        logging.log(logging.INFO, msg=f"Creating Analysis for Network {name} in folder {folder}")
        self.folder = folder
        self.name = name
        logging.log(logging.INFO, msg=f"For {name} is weighted {weighted} and is directed {directed}")
        self.graph = Graph.Read_Ncol(folder, weights=weighted, directed=directed)

        if len(self.graph.components()) > 1:
            self.graph = self.graph.components().giant()

        self.characterization = {"Name": self.name}
        os.makedirs(f"stats_{self.name}", exist_ok=True)
        self.create_characterization()
        logging.log(logging.INFO, msg=f"Characterization Generated for Network {name}")
        self.create_stats_betweenness()
        self.create_stats_closeness()
        self.create_stats_degree()
        self.create_stats_components()

    def create_stats_betweenness(self):
        betweenness = self.graph.betweenness()
        stats = self.get_stats(betweenness)
        df = pd.DataFrame(stats, index=[0])
        df.to_csv(f"stats_{self.name}/{self.name}_betweenness_statistics.csv", index=False)
        self.plot_ccdf(betweenness, "betweenness")
        logging.log(logging.INFO, msg=f"Betweeness Analysis for Network {self.name} created in folder stats_{self.name}")

    def create_stats_closeness(self):
        closeness = self.graph.closeness()
        stats = self.get_stats(closeness)
        df = pd.DataFrame(stats, index=[0])
        df.to_csv(f"stats_{self.name}/{self.name}_closeness_statistics.csv", index=False)
        self.plot_ccdf(closeness, "closeness")
        logging.log(logging.INFO, msg=f"Closeness Analysis for Network {self.name} created in folder stats_{self.name}")

    def create_stats_degree(self):
        self.degree = self.graph.degree()
        stats = self.get_stats(self.degree)
        df = pd.DataFrame(stats, index=[0])
        df.to_csv(f"stats_{self.name}/{self.name}_degree_statistics.csv", index=False)
        self.plot_ccdf(self.degree, "degree")
        logging.log(logging.INFO, msg=f"Degree Analysis for Network {self.name} created in folder stats_{self.name}")

    def create_stats_components(self):
        components = self.graph.components()[0]
        stats = self.get_stats(components)
        df = pd.DataFrame(stats, index=[0])
        df.to_csv(f"stats_{self.name}/{self.name}_components_statistics.csv", index=False)
        self.plot_ccdf(components, "components")
        logging.log(logging.INFO, msg=f"Components Analysis for Network {self.name} created in folder stats_{self.name}")

    def plot_ccdf(self, values, metric_name):
        values = np.array(values)
        sorted_vals = np.sort(values)
        ccdf = 1.0 - np.arange(1, len(values) + 1) / len(values)

        plt.figure()
        plt.loglog(sorted_vals, ccdf, marker="o", linestyle="none")
        plt.xlabel(metric_name)
        plt.ylabel("CCDF")
        plt.title(f"CCDF of {metric_name} - {self.name}")
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)

        os.makedirs(f"stats_{self.name}/ccdf_plots", exist_ok=True)
        filename = f"stats_{self.name}/ccdf_plots/{self.name}_{metric_name.replace(' ', '_')}.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()

    @staticmethod
    def get_stats(values: list) -> dict:
        return {"Min": np.min(values),
                "Max": np.max(values),
                "Mean": np.mean(values),
                "Median": np.median(values),
                "Std": np.std(values)}

    def create_characterization(self):
        self.characterization["Vertices"] = self.graph.vcount()
        self.characterization["Diameter"] = self.graph.diameter()
        self.characterization["Edges"] = self.graph.ecount()
        self.characterization["Is connected"] = self.graph.is_connected()
        self.characterization["Average path length"] = self.graph.average_path_length()
        # self.characterization["Components"] = self.graph.components()
        self.characterization["Global Clustering coefficient"] = self.graph.transitivity_undirected()
