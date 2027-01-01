import pandas as pd


def _read_gwt(path, encoding="utf-8"):
    """
    Read GWT weights to Graph object

    Parameters
    ----------
    path : str
        path to GWT file
    encoding : str, default "utf-8"
        encoding of the GWT file

    Returns
    -------
    tuple
        focal, neighbor, weight arrays
    """
    adjacency = pd.read_csv(
        path, sep=r"\s+", skiprows=1, header=None, encoding=encoding
    )
    return adjacency[0].values, adjacency[1].values, adjacency[2].values


def _to_gwt(graph_obj, path, encoding="utf-8"):
    """
    Write GWT weights to Graph object

    Parameters
    ----------
    graph_obj : Graph
        Graph object
    path : str
        path to GAL file
    encoding : str, default "utf-8"
        encoding of the GWT file
    """
    adj = graph_obj._adjacency.reset_index()
    adj["focal"] = adj["focal"].astype(str).str.replace(" ", "_")
    adj["neighbor"] = adj["neighbor"].astype(str).str.replace(" ", "_")
    with open(path, "w", encoding=encoding) as file:
        file.write(f"0 {graph_obj.n} Unknown Unknown\n")
    adj.to_csv(
        path,
        sep=" ",
        header=False,
        index=False,
        mode="a",
        float_format="%.7f",
        encoding=encoding,
    )
