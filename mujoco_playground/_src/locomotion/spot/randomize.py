# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Utilities for randomization."""
import jax
from mujoco import mjx

FLOOR_GEOM_ID = 0
TORSO_BODY_ID = 1 #16


def domain_randomize(model: mjx.Model, rng: jax.Array):
  @jax.vmap
  def rand_dynamics(rng):
    # Floor friction: =U(0.4, 1.2).
    # Spot has no <pair> contact elements (only <exclude>), so pair_friction is
    # empty. Use geom_friction on the floor geom directly, same as Go1.
    rng, key = jax.random.split(rng)
    geom_friction = model.geom_friction.at[FLOOR_GEOM_ID, 0].set(
        jax.random.uniform(key, minval=0.4, maxval=1.2)
    )

    # Scale static friction: *U(0.9, 1.1).
    rng, key = jax.random.split(rng)
    frictionloss = model.dof_frictionloss[6:] * jax.random.uniform(
        key, shape=(12,), minval=0.5, maxval=2.0
    )
    dof_frictionloss = model.dof_frictionloss.at[6:].set(frictionloss)

    # Scale armature: *U(1.0, 1.05).
    rng, key = jax.random.split(rng)
    armature = model.dof_armature[6:] * jax.random.uniform(
        key, shape=(12,), minval=1.0, maxval=1.05
    )
    dof_armature = model.dof_armature.at[6:].set(armature)

    # Scale all link masses: *U(0.9, 1.1).
    rng, key = jax.random.split(rng)
    dmass = jax.random.uniform(
        key, shape=(model.nbody,), minval=0.8, maxval=1.1
    )
    body_mass = model.body_mass.at[:].set(model.body_mass * dmass)

    # Add mass to torso: +U(-1.0, 1.0).
    rng, key = jax.random.split(rng)
    dmass = jax.random.uniform(key, minval=-2.0, maxval=2.0)
    body_mass = body_mass.at[TORSO_BODY_ID].set(
        body_mass[TORSO_BODY_ID] + dmass
    )

    # Jitter qpos0: +U(-0.05, 0.05).
    rng, key = jax.random.split(rng)
    qpos0 = model.qpos0
    qpos0 = qpos0.at[7:].set(
        qpos0[7:]
        + jax.random.uniform(key, shape=(12,), minval=-0.05, maxval=0.05)
    )

    #Kp scaling (+- 20%)
    rng, key = jax.random.split(rng)
    dkp = jax.random.uniform(key, shape=(12,), minval=0.8, maxval=1.2)
    actuator_gainprm = model.actuator_gainprm.at[:, 0].set(
        model.actuator_gainprm[:, 0] * dkp
    )

    #Kd scaling (+- 20%)
    rng, key = jax.random.split(rng)
    dkd = jax.random.uniform(key, shape=(12,), minval=0.8, maxval=1.2)
    dof_damping = model.dof_damping.at[6:].set(
        model.dof_damping[6:] * dkd
    )

    # Physics-DR: contact stiffness (solref timeconst) only.
    # Floor contact stiffness (solref timeconst): default×U(0.5, 2.0).
    rng, key = jax.random.split(rng)
    geom_solref = model.geom_solref.at[FLOOR_GEOM_ID, 0].set(
        model.geom_solref[FLOOR_GEOM_ID, 0]
        * jax.random.uniform(key, minval=0.5, maxval=2.0)
    )

    return (
        geom_friction,
        dof_frictionloss,
        dof_armature,
        body_mass,
        qpos0,
        actuator_gainprm,
        dof_damping,
        geom_solref,
    )

  (
      geom_friction,
      frictionloss,
      armature,
      body_mass,
      qpos0,
      actuator_gainprm,
      dof_damping,
      geom_solref,
  ) = rand_dynamics(rng)

  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "geom_friction": 0,
      "dof_frictionloss": 0,
      "dof_armature": 0,
      "body_mass": 0,
      "qpos0": 0,
      "actuator_gainprm": 0,
      "dof_damping": 0,
      "geom_solref": 0,
  })

  model = model.tree_replace({
      "geom_friction": geom_friction,
      "dof_frictionloss": frictionloss,
      "dof_armature": armature,
      "body_mass": body_mass,
      "qpos0": qpos0,
      "actuator_gainprm": actuator_gainprm,
      "dof_damping": dof_damping,
      "geom_solref": geom_solref,
  })

  return model, in_axes
