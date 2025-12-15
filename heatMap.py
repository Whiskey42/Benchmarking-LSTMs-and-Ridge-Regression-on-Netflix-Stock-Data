import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

def createHeatMap(filename : str, rmse_matrix : str, 
                  xTicks : list, yTicks : list, 
                  xlabel : str, ylabel : str):
    """
    Create heatmap from the inputes RMSE values 
    """
    mpl.rcParams.update({
        "font.family": "serif",    # match LaTeX document
        "font.size": 10,           # document font size
        "axes.labelsize": 10,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    COLUMNWIDTH_PT = 246.0           # LaTeX \columnwidth
    INCHES_PER_PT = 1/72.27
    FIG_WIDTH = COLUMNWIDTH_PT * INCHES_PER_PT
    FIG_HEIGHT = FIG_WIDTH * 0.6      # adjust aspect ratio
    STANDARD_LINEWIDTH = 1.5

    fig, axes = plt.subplots(1, 1, figsize=(FIG_WIDTH, 1.3*FIG_HEIGHT))

    axes.imshow(rmse_matrix)

    # Fix ticks and labels
    im0 = axes.imshow(rmse_matrix, aspect='auto', cmap='viridis', origin='lower')
    axes.set_xticks(np.arange(len(xTicks)))
    axes.set_xticklabels(xTicks)
    axes.set_yticks(np.arange(len(yTicks)))
    axes.set_yticklabels(yTicks)
    axes.set_ylabel(xlabel)
    axes.set_xlabel(ylabel)


    # Add values inside each cell
    for i in range(rmse_matrix.shape[0]):
        for j in range(rmse_matrix.shape[1]):
            axes.text(j, i, f"{rmse_matrix[i, j]:.3f}",
                      ha='center', va='center',
                      color='black' if rmse_matrix[i, j] >0.95 else 'white',
                      fontsize=8)

    # Colorbar
    cbar0 = fig.colorbar(im0, ax=axes, fraction=0.046, pad=0.04)
    ticks = np.linspace(rmse_matrix.min(), rmse_matrix.max(), num=4)
    cbar0.set_ticks(ticks)
    cbar0.set_ticklabels([f"{t:.3f}" for t in ticks]) 

    # Plot and save
    plt.tight_layout()
    fig.savefig(filename+".pdf", dpi=300, bbox_inches='tight', format='pdf')
    plt.show()
    plt.close(fig)