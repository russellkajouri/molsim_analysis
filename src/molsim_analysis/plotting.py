"""Configure optional Matplotlib styling for analysis figures."""


def fig_setup(
        scale: float = 0.5,
        style: str = "seaborn-v0_8-bright",
        usetex: bool = True,
) -> None:
    """Apply global Matplotlib styling with scaled fonts and line widths.

    Parameters
    ----------
    scale : float, optional
        Positive multiplier for the base font size, line widths, and tick
        lengths and widths. Defaults to 0.5. Does not scale figure size.
    style : str, optional
        Matplotlib style name or path to a style file. Defaults to
        "seaborn-v0_8-bright". Explicit settings in this function override
        the corresponding settings from the style.
    usetex : bool, optional
        Whether to render text using an external LaTeX installation.
        Defaults to True. Set to False to use Matplotlib's text renderer
        and Computer Modern mathtext without requiring LaTeX.

    Returns
    -------
    None
        Updates Matplotlib's global rcParams; does not create a figure.

    Raises
    ------
    ImportError
        If Matplotlib is not installed. Install the package's plot extra
        to enable plotting support.
    OSError
        If the requested style cannot be found or loaded.
    ValueError
        If a resulting setting is rejected by Matplotlib.

    Notes
    -----
    Matplotlib is imported only when this function is called. Settings
    persist for subsequent plotting in the current Python process.
    With usetex=True, LaTeX and any backend-dependent external tools must
    be available when figures are rendered or saved; missing tools may
    cause an error at that stage rather than during this function call.

    Examples
    --------
    >>> from my_analysis.plotting import fig_setup
    >>> fig_setup(scale=0.8, usetex=False)
    """
    import matplotlib.pyplot as plt

    plt.style.use(style)
    plt.rcParams.update({
        'font.size': 18 * scale,
        'lines.linewidth': 2 * scale,
        'axes.linewidth':  1 * scale,
        'xtick.major.size':  6 * scale,
        'ytick.major.size':  6 * scale,
        'xtick.minor.size':  3 * scale,
        'ytick.minor.size':  3 * scale,
        'xtick.major.width': 1 * scale,
        'ytick.major.width': 1 * scale,
        'xtick.minor.width': 1 * scale,
        'ytick.minor.width': 1 * scale,
        'text.usetex': usetex,
        'mathtext.fontset': 'cm'
        # Your existing settings go here.
    })
