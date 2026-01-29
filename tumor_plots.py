import matplotlib.pyplot as plt

def plot(Ts, Vs, color=None, label=None):
    """Plot een enkele simulatielijn."""
    plt.plot(Ts, Vs, color=color, label=label)

def plot_vergelijking(Ts_logkill, Vs_logkill, Ts_comp, Vs_tot_comp, V_max_top=2000):
    """Plot een vergelijking tussen model met 1 compartiment, alles volgens log-kill en model met
     2 compartimenten S en R. (S gevoelig voor chemo volgens log-kill, R ongevoelig voor chemo)"""
    plt.figure(figsize=(10, 6))
    plt.plot(Ts_logkill, Vs_logkill, color="violet", linewidth=2, label="Log-kill(1 compartiment) model")
    plt.plot(Ts_comp, Vs_tot_comp, color="red", linestyle='--', linewidth=2, label="2 compartimenten model")
    plt.ylim(bottom=1e-6, top=V_max_top)

def plot_compartimenten(Ts, Ss, Rs, Vs_tot, label_prefix=""):
    """
    Plot de S cellen (gevoelig), R cellen (resistent) en het totaalvolume.
    """
    # Plot Totaal Volume (S + R)
    plt.plot(Ts, Vs_tot, color='yellow', linewidth=2,
             label=f"{label_prefix} Totaal Volume (S+R)")

    # Plot Gevoelige cellen (S)
    plt.plot(Ts, Ss, linestyle='--', color='blue', alpha=0.6,
             label=f"{label_prefix} Gevoelig (S)")

    # Plot Resistente cellen (R)
    plt.plot(Ts, Rs, linestyle='--', color='red', alpha=0.6,
             label=f"{label_prefix} Resistent (R)")

def show_plot(titel="Tumor Groei Simulatie", log_scale=True, y_min=1e-4, y_max=None):
    """
    Show de plot met een log-schaal op de y as.
    """
    plt.axvline(0.0, color='k', linestyle='--', alpha=0.2)
    plt.xlabel("Tijd (dagen)")
    plt.ylabel("Volume (log)")

    if log_scale:
        plt.yscale('log')
        plt.ylim(bottom=y_min, top=y_max)

    plt.title(titel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def show_plot2(titel="Tumor Groei Simulatie"):
    """
    Show de plot met een lineaire schaal op de y-as.
    """
    plt.axvline(0.0, color='k', linestyle='--', alpha=0.2)
    plt.xlabel("Tijd (dagen)")
    plt.ylabel("Volume")
    plt.title(titel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

