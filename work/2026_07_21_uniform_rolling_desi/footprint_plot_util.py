import numpy as np
import ultraplot as uplt
from astropy import units
from astropy.coordinates import SkyCoord


def _get_ecliptic(bval):
    """inspired by google's AI with bugs removed and simplified"""
    l = np.linspace(0, 360, 500)
    b = bval + np.zeros_like(l)

    ecl_coords = SkyCoord(lon=l * units.deg, lat=b * units.deg, frame="geocentricmeanecliptic")
    icrs_coords = ecl_coords.transform_to("icrs")

    ra = icrs_coords.ra.degree
    dec = icrs_coords.dec.degree

    sort_idx = np.argsort(ra)
    ra = ra[sort_idx]
    dec = dec[sort_idx]
    return ra, dec


def _plot_desi_run1(ax, **kwargs):
    # desi run 1 area with visits remaining
    ax.plot(
        [295 - 360, 90],
        [-16, -16],
        **kwargs,
    )
    ax.plot(
        [294 - 360, 93.5],
        [-30, -30],
        **kwargs,
    )

    ax.plot(
        [90, 93.5],
        [-16, -30],
        **kwargs,
    )
    ax.plot(
        [294 - 360, 295 - 360],
        [-30, -16],
        **kwargs,
    )

    ax.plot(
        [132, 240],
        [-8, -8],
        **kwargs,
    )
    ax.plot(
        [145, 236],
        [-22, -22],
        **kwargs,
    )

    ax.plot(
        [132, 145],
        [-8, -22],
        **kwargs,
    )
    ax.plot(
        [240, 236],
        [-8, -22],
        **kwargs,
    )


def plot_map_at_mjd(
    ax, footprint, mjd, desi,
    band="i", npix=800, cmap=None,
    vmin=1, vmax=11, index_to_plot=None,
    level_factor=2, discrete=False,
    tick_level_factor=2,
    plot_ecliptic=False,
    plot_desi_run_1=False,
    plot_desi_run_2=False,
):
    import skyproj.hpx_utils

    imap = footprint(mjd, norm=False)[band]
    if index_to_plot is not None:
        all_index = np.arange(imap.shape[0])
        non_index_to_plot = np.setdiff1d(all_index, index_to_plot)
        imap[non_index_to_plot] = np.nan

    stdval = np.nanstd(imap)

    msk = imap == 0
    imap[msk] = -1

    lon, lat, xymap = skyproj.hpx_utils.hpxmap_to_xy(
        imap,
        [0, 360],
        [-90, 90],
        xsize=npix,
    )
    vmax = int(np.ceil(vmax))

    m = ax.pcolormesh(
        lon, lat, xymap,
        cmap=cmap,
        discrete=discrete,
        vmin=vmin, vmax=vmax,
        levels=np.linspace(vmin, vmax, vmax * level_factor + 1) - 0.5 / level_factor if discrete else None,
    )

    if plot_ecliptic:
        # era, edec = _get_ecliptic(0.0)
        # ax.plot(era, edec, color="red", linestyle="dashed")
        era, edec = _get_ecliptic(10.0)
        ax.plot(era, edec, color="red", linestyle="dashed")
        era, edec = _get_ecliptic(-10.0)
        ax.plot(era, edec, color="red", linestyle="dashed")

    if plot_desi_run_1:
        _plot_desi_run1(ax, color="red", linestyle="solid")

    # desi run 2 stripes
    if plot_desi_run_2:
        cmap = uplt.Colormap('colorblind', samples=5)

        cleg = {}
        for i in range(len(desi["names"])):
            cind = int(desi["yrs"][i]) - 1
            ramin, ramax = desi["ramins"][i], desi["ramaxs"][i]
            if ramin > ramax:
                ramin = ramin - 360.0
                # ramin, ramax = ramax, ramin
            cleg[cind] = ax.plot(
                [ramin, ramax],
                [desi["decmins"][i], desi["decmins"][i]],
                color=cmap(cind % 5),
                label=f"DESI Y{cind+1}/CY{cind+1 + 27}",  # need Y1 DESI by 2028
            )
            ax.plot(
                [ramin, ramax],
                [desi["decmaxs"][i], desi["decmaxs"][i]],
                color=cmap(cind % 5),
                linestyle="dashed",
            )
            ax.plot(
                [ramin, ramin],
                [desi["decmins"][i], desi["decmaxs"][i]],
                color=cmap(cind % 5),
            )
            ax.plot(
                [ramax, ramax],
                [desi["decmins"][i], desi["decmaxs"][i]],
                color=cmap(cind % 5),
            )
        ax.legend([cleg[i] for i in range(5)], loc="t", ncols=5, frameon=False)

    ax.invert_xaxis()
    ax.colorbar(
        m,
        ticks=np.linspace(vmin + 1 if vmin == -1 else vmin, vmax, vmax * tick_level_factor + 1),
        minorticks=[],
        title="requested visits / avg. visits per year",
        width=0.15,
        pad=1.0,
        space=1,
    )

    return stdval
