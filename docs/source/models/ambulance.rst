Ambulance Dispatch Model
========================


Model: Ambulance Dispatch (AMBULANCE)
--------------------------------------

Description
^^^^^^^^^^^

We consider an ambulance dispatch system on a square service region.
Fixed bases and variable bases are located on the plane. Calls arrive
stochastically and are served by the **nearest available** ambulance.
If no ambulance is available at arrival, the call **waits in a FIFO queue**
until one ambulance becomes free.

For each call, the **response time** is
:math:`R = W + D`, where

- :math:`W` is the **waiting time** in queue (zero if served immediately),
- :math:`D` is the **travel time** from the dispatched base to the call
  location (Manhattan distance divided by speed).

Service of a call includes an outbound travel leg :math:`D`, on-scene time,
and a return leg :math:`D` **back to base**. Each ambulance returns to its
assigned base before serving another call.

Sources of Randomness
^^^^^^^^^^^^^^^^^^^^^

1. **Call arrivals** follow a Poisson process (exponential interarrival times).
2. **Call locations** :math:`(X, Y)` are drawn from Beta distributions on each axis
   and scaled to the service square.
3. **On-scene service time** is exponential with a given mean.

Independent random streams are used for arrivals, scene times, and the two spatial axes.

Model Factors
^^^^^^^^^^^^^

* ``fixed_base_count``: Number of fixed bases (do not move).
    * Default: 3
* ``variable_base_count``: Number of variable bases (whose locations are optimized).
    * Default: 2
* ``fixed_locs``: Flattened coordinates of fixed bases ``[x0, y0, x1, y1, ...]``.
    * Default: [15, 15, 5, 15, 5, 5]
* ``variable_locs``: Flattened coordinates of variable bases ``[x0, y0, x1, y1, ...]``.
    * Default: [6, 6, 6, 6]
* ``call_loc_beta_x``: Beta shape parameters for the X-axis (``alpha_x, beta_x``).
    * Default: (2.0, 1.0)
* ``call_loc_beta_y``: Beta shape parameters for the Y-axis (``alpha_y, beta_y``).
    * Default: (2.0, 1.0)

Model Parameters
^^^^^^^^^^^^^^^^

The following parameters are fixed in the current simulation implementation.

* **Square width:** 20 distance units. The service region is
  :math:`[0, 20] \times [0, 20]`. Call coordinates are sampled independently
  from the specified Beta distributions and multiplied by 20.
* **Ambulance speed:** 1 distance unit per minute. One-way travel time is
  the Manhattan distance from the base to the call divided by this speed.
* **Mean on-scene time:** 10 minutes, with exponentially distributed scene times.
* **Simulation horizon:** 1,440 minutes (one day).

With one ambulance per base, let :math:`N` be the total number of bases.
The arrival rate is :math:`\lambda = 0.6N / (2 \times 10 + 10) = N/50`
calls per minute, using 10-minute one-way travel estimates and a nominal
utilization of 0.6. Exponential interarrival times therefore have mean
:math:`50/N` minutes (10 minutes for the default five ambulances).

Responses
^^^^^^^^^

* ``avg_response_time``: Sample mean of :math:`R = W + D` over served calls.

References
^^^^^^^^^^

This model setup is based on the ambulance base location problem described
in *Biased Gradient Estimators in Simulation Optimization*  
(Eckman, D. J. and Henderson, S. G., Proceedings of the 2020 Winter Simulation Conference).  

Optimization Problem: Minimize Average Response Time (AMBULANCE-1)
------------------------------------------------------------------

Decision Variables
^^^^^^^^^^^^^^^^^^

* ``variable_locs``

Objectives
^^^^^^^^^^

Minimize :math:`E[R]`, the expected response time averaged over calls,
with :math:`R = W + D` as defined above. An IPA estimator of the gradient
with respect to ``variable_locs`` is implemented in code using a carry term
that propagates the effect of waiting across consecutive calls handled by
the same ambulance.

Constraints
^^^^^^^^^^^

* Each variable base must lie inside the service region:
  :math:`0 \le x, y \le 20`.

Problem Factors
^^^^^^^^^^^^^^^

* ``budget``: Max number of replications a solver may take.
    * Default: 1000

Fixed Model Factors
^^^^^^^^^^^^^^^^^^^

None

Starting Solution
^^^^^^^^^^^^^^^^^

* ``initial_solution``: Place each variable base at coordinates ``(6, 6)``.

Random Solutions
^^^^^^^^^^^^^^^^

Sample each coordinate independently from Uniform(0, 20).

Optimal Solution
^^^^^^^^^^^^^^^^

Unknown

Optimal Objective Function Value
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unknown
