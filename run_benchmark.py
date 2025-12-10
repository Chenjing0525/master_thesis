import argparse
from pathlib import Path
import os
import numpy as np
import subdomain as sd


def run_benchmark(
    input_path,
    binsize=8,
    radius=8,
    n_clusters=10,
    neighborhood="square",
    clustering="kmeans",
    sigma=4,
    gpu=False,
    seed=0,
):
    # Added by ChatGPT during AI-assisted code inspection for better user feedback.
    """   
    Run SubDomain analysis for one parameter combination.

    Parameters
    ----------
    input_path : str or Path
        Path to .npy input file (2D grid of integer labels)
    binsize, radius, n_clusters, neighborhood, clustering, sigma, gpu, seed : various
        Parameters for SubDomain.identify_domains()

    Returns
    -------
    sd.SubDomain
        The SubDomain object after domain identification.
    """
    os.environ["MPLBACKEND"] = "pdf"  #Niklas wrote
    arr = np.load(input_path, allow_pickle=False)

    domaindetection = sd.SubDomain(arr)
    domaindetection.identify_domains(
        binsize=binsize,
        radius=radius,
        n_clusters=n_clusters,
        neighborhood_type=neighborhood,
        clustering_method=clustering,
        sigma=sigma,
        gpu=gpu,
        random_state=seed,
    )
    print(f"✅ Finished: {Path(input_path).name}") # Added by ChatGPT during AI-assisted code inspection for better user feedback.
    return domaindetection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--binsize", type=int, default=8)
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--n_clusters", type=int, default=10)
    parser.add_argument("--clustering", type=str, choices=["kmeans", "gmm", "leiden"], default="kmeans")
    parser.add_argument("--neighborhood", type=str, choices=["square", "circle", "gaussian"], default="square")
    parser.add_argument("--sigma", type=float, default=4)

    args = parser.parse_args()
    run_benchmark(
        input_path=args.input,
        binsize=args.binsize,
        radius=args.radius,
        n_clusters=args.n_clusters,
        neighborhood=args.neighborhood,
        clustering=args.clustering,
        sigma=args.sigma,
        gpu=args.gpu,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
