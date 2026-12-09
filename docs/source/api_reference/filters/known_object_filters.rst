Module: known_object_filters
============================

Retrieve reported observations from the Minor Planet Center
-----------------------------------------------------------

Install the optional ``kbmod[mpc]`` extra to retrieve observations by official object number or
unpacked designation. Pass the returned table and the UTC MJD times of your image stack to the
matcher.

.. code-block:: python

   from kbmod.filters.known_object_filters import KnownObjsMatcher, fetch_mpc_observations

   observations = fetch_mpc_observations("2026 ED138")
   matcher = KnownObjsMatcher(observations, image_times_mjd_utc, "mpc")
   matcher.match(results, wcs)

The table retains the MPC observatory code. Select observations from the appropriate observing
site and time range for your stack. The MPC records describe reported positions at their own
observing epochs. Use ephemerides when you need predicted positions at other times.

.. automodule:: kbmod.filters.known_object_filters
   :members:
