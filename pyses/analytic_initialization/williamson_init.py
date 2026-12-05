from .._config import get_backend as _get_backend
from ..dynamical_cores.initialization import init_model_shallow_water
_be = _get_backend()
jnp = _be.np


def init_williamson_steady_state_config(model_config):
  """
  Build the parameter struct for Williamson shallow-water test case 2 (steady geostrophic flow).

  Parameters
  ----------
  model_config : dict[str, Any]
      Physics configuration containing ``radius_earth``, ``angular_freq_earth``,
      ``gravity``, and ``alpha`` (the flow angle in radians).

  Returns
  -------
  config : dict[str, Any]
      Test case configuration to be passed to the other ``eval_williamson_tc2_*``
      functions in this module.

  Notes
  -----
  The test case is described in Williamson et al. (1992),
  *J. Comput. Phys.*, 102, 211–224, Test Case 2.
  """
  config = {}
  config["u0"] = 2.0 * jnp.pi * model_config["radius_earth"] / (12.0 * 24.0 * 60.0 * 60.0)
  config["h0"] = 2.94e4 / model_config["gravity"] 
  config["alpha"] = model_config["alpha"]
  config["gravity"] = model_config["gravity"]
  config["radius_earth"] = model_config["radius_earth"]
  config["angular_freq_earth"] = model_config["angular_freq_earth"]
  return config


def eval_williamson_tc2_u(lat,
                          lon,
                          v_grid,
                          config):
  """
  Evaluate the analytic wind field for Williamson test case 2.

  Parameters
  ----------
  lat : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Latitude (radians).
  lon : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Longitude (radians).
  config : dict[str, Any]
      Test case configuration from ``init_williamson_steady_config``.

  Returns
  -------
  wind : Array[tuple[elem_idx, gll_idx, gll_idx, 2], Float]
      Horizontal wind ``(u, v)`` in m s^-1.
  """
  wind = jnp.stack((config["u0"] * (jnp.cos(lat) * jnp.cos(config["alpha"]) +
                                    jnp.cos(lon) * jnp.sin(lat) * jnp.sin(config["alpha"])),
                    -config["u0"] * (jnp.sin(lon) * jnp.sin(config["alpha"]))), axis=-1)
  return wind[:, :, :, jnp.newaxis, :] * jnp.ones_like(v_grid["hybrid_a_m"])[jnp.newaxis, jnp.newaxis, jnp.newaxis, :, jnp.newaxis]


def eval_williamson_tc2_h(lat,
                          lon,
                          config):
  """
  Evaluate the analytic geopotential height for Williamson test case 2.

  Parameters
  ----------
  lat : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Latitude (radians).
  lon : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Longitude (radians).
  config : dict[str, Any]
      Test case configuration from ``init_williamson_steady_config``.

  Returns
  -------
  h : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Free-surface height (m).
  """
  h = jnp.zeros_like(lat)
  h += config["h0"]
  second_factor = (-jnp.cos(lon) * jnp.cos(lat) * jnp.sin(config["alpha"]) +
                   jnp.sin(lat) * jnp.cos(config["alpha"]))**2
  h -= (config["radius_earth"] * config["angular_freq_earth"] *
        config["u0"] + config["u0"]**2 / 2.0) / config["gravity"] * second_factor
  return h


def eval_williamson_tc2_hs(lat,
                           lon,
                           config):
  """
  Evaluate the surface topography for Williamson test case 2 (identically zero).

  Parameters
  ----------
  lat : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Latitude (radians).
  lon : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Longitude (radians).
  config : dict[str, Any]
      Test case configuration from ``init_williamson_steady_config``.

  Returns
  -------
  hs : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Surface topography (m). All zeros for this test case.
  """
  return jnp.zeros_like(lat)

def init_williamson_steady_state_state(h_grid,
                                       v_grid,
                                       model_config,
                                       test_config,
                                       dims,
                                       model):
  """
  Initialise model state for the 
  wave test case.

  Wraps ``init_analytic_state`` with the analytic surface state,
  pressure/temperature profile, and wind functions from the
  moist baroclinic wave analytic initialisation module.

  Parameters
  ----------
  h_grid : `SpectralElementGrid`
      Horizontal spectral element grid struct.
  v_grid : `dict`
      Vertical grid struct containing hybrid coordinate coefficients.
  model_config : `dict`
      Model physics configuration dict.
  test_config : `dict`
      Test-case parameters passed to the analytic initialisation
      functions (e.g. rotation rate, lapse rate).
  dims : frozendict[str, int]
      Grid dimension metadata.
  model : model_info.models
      Dynamical core identifier (from ``model_info.models``).

  Returns
  -------
  model_state : model state struct
      Fully initialised model state struct for the geostrophic flow tc
  """
  assert len(v_grid["hybrid_a_i"]) == 2, "Test case does not support multi-layer SW yet."

  def z_surf_total_height_func(lat,
                               lon):
    return (eval_williamson_tc2_hs(lat, lon, test_config),
            eval_williamson_tc2_h(lat, lon, test_config))

  def u_func(lat, lon, v_grid):
    return eval_williamson_tc2_u(lat, lon, v_grid, test_config)[:, :, :, :, 0]

  def v_func(lat, lon, v_grid):
    return eval_williamson_tc2_u(lat, lon, v_grid, test_config)[:, :, :, :, 1]

  model_state = init_model_shallow_water(z_surf_total_height_func,
                                         u_func,
                                         v_func,
                                         h_grid,
                                         v_grid,
                                         model_config,
                                         dims,
                                         model)

  return model_state



def init_williamson_tc5_config(model_config):
  """
  Build the parameter struct for Williamson shallow-water test case 5 (zonal flow over an isolated mountain).

  Parameters
  ----------
  model_config : dict[str, Any]
      Physics configuration containing ``radius_earth``, ``angular_freq_earth``
      and ``gravity``.

  Returns
  -------
  config : dict[str, Any]
      Test case configuration for :func:`init_williamson_tc5_state`. The
      flow is the test case 2 balance with ``u0 = 20`` m/s, ``h0 = 5960`` m
      and ``alpha = 0``; the mountain is a cone of height 2000 m and radius
      ``pi / 9`` centred at ``(lon, lat) = (3 pi / 2, pi / 6)``.

  Notes
  -----
  Williamson et al. (1992), *J. Comput. Phys.*, 102, 211–224, Test Case 5.
  """
  config = init_williamson_steady_state_config({**model_config, "alpha": 0.0})
  config["u0"] = 20.0
  config["h0"] = 5960.0
  config["mountain_height"] = 2000.0
  config["mountain_radius"] = jnp.pi / 9.0
  config["mountain_lon"] = 3.0 * jnp.pi / 2.0
  config["mountain_lat"] = jnp.pi / 6.0
  return config


def eval_williamson_tc5_hs(lat,
                           lon,
                           config):
  """
  Evaluate the conical mountain of Williamson test case 5.

  Parameters
  ----------
  lat : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Latitude (radians).
  lon : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Longitude (radians).
  config : dict[str, Any]
      Test case configuration from :func:`init_williamson_tc5_config`.

  Returns
  -------
  hs : Array[tuple[elem_idx, gll_idx, gll_idx], Float]
      Surface height (m): ``hs0 (1 - r / R)`` with
      ``r = min(R, sqrt(dlon^2 + dlat^2))``.
  """
  dlon = jnp.mod(lon - config["mountain_lon"] + jnp.pi, 2.0 * jnp.pi) - jnp.pi
  dist = jnp.sqrt(dlon**2 + (lat - config["mountain_lat"])**2)
  radius = config["mountain_radius"]
  return config["mountain_height"] * (1.0 - jnp.minimum(dist, radius) / radius)


def init_williamson_tc5_state(h_grid,
                              v_grid,
                              model_config,
                              test_config,
                              dims,
                              model):
  """
  Initialise a single-layer shallow-water state for Williamson test case 5.

  Parameters
  ----------
  h_grid : `SpectralElementGrid`
      Horizontal spectral element grid struct.
  v_grid : `dict`
      Vertical grid struct; must have a single layer.
  model_config : `dict`
      Model physics configuration dict.
  test_config : `dict`
      From :func:`init_williamson_tc5_config`.
  dims : frozendict[str, int]
      Grid dimension metadata.
  model : model_info.models
      Dynamical core identifier.

  Returns
  -------
  model_state : model state struct
      Fluid depth ``h - hs`` over the mountain, with the test case 2 wind.
  """
  assert len(v_grid["hybrid_a_i"]) == 2, "Test case does not support multi-layer SW yet."

  def z_surf_total_height_func(lat,
                               lon):
    hs = eval_williamson_tc5_hs(lat, lon, test_config)
    # the second entry is the layer depth: phi = g depth + phi_surf
    return hs, eval_williamson_tc2_h(lat, lon, test_config) - hs

  def u_func(lat, lon, v_grid):
    return eval_williamson_tc2_u(lat, lon, v_grid, test_config)[:, :, :, :, 0]

  def v_func(lat, lon, v_grid):
    return eval_williamson_tc2_u(lat, lon, v_grid, test_config)[:, :, :, :, 1]

  return init_model_shallow_water(z_surf_total_height_func,
                                  u_func,
                                  v_func,
                                  h_grid,
                                  v_grid,
                                  model_config,
                                  dims,
                                  model)
